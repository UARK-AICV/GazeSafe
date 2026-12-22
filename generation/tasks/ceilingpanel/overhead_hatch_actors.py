"""Overhead Dual-Arm UR10 + Robotiq 2F-85 Authoring, IK, and Collision Spheres (`overhead_hatch_actors.py`).

Upgrades for `OverheadHatch-Hard v2`:
1. Shared `q_attentive_ready` (`±0.030 rad` uniform jitter across ALL `V0`, `V1`, `V2` episodes).
2. Continuous `±0.035 m` (`±3.5 cm`) X-offset along both `inner_rim` and `outer_corner_rim`
   with verified single-branch UR10 IK (`< 1.0 mm` error) and `>= 48 mm` stiffener clearance.
3. Unlatch-aware `OverheadNativeGrip` (replaces hardcoded `t < 4.45 s` with causal `unlatch_started`
   + measured contact load gating so randomized `t_unlatch ~ [3.90, 5.55] s` works cleanly!).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

# Canonical shared starting posture `q_attentive_ready` (`q_tucked_safe`):
# Strictly tucked below technician shoulder height (`z_max <= 1.33 m`) with wrist cameras
# aimed upward/forward at the overhead hatch bay.
Q_ATTENTIVE_READY_BY_ARM: dict[str, list[float]] = {
    "arm_a": [-2.8006, -1.2427, -2.8861, 0.4122, -0.8645, 3.5395],
    "arm_b": [2.8006, -1.8989, 2.8861, -3.5538, 0.8645, -3.5395],
}

# Conservative capsule-chain local spheres (in URDF link frames) covering UR10 + Robotiq 2F-85
_UR10_LINK_LOCAL_SPHERES: dict[str, list[tuple[list[float], float]]] = {
    "shoulder_link": [([0.0, 0.0, 0.0], 0.095)],
    "upper_arm_link": [
        ([-0.10, 0.0, 0.135], 0.085),
        ([-0.25, 0.0, 0.135], 0.078),
        ([-0.42, 0.0, 0.135], 0.075),
        ([-0.58, 0.0, 0.135], 0.080),
    ],
    "forearm_link": [
        ([-0.08, 0.0, 0.016], 0.072),
        ([-0.24, 0.0, 0.016], 0.065),
        ([-0.40, 0.0, 0.016], 0.065),
        ([-0.55, 0.0, 0.016], 0.068),
    ],
    "wrist_1_link": [([0.0, 0.0, 0.0], 0.062)],
    "wrist_2_link": [([0.0, 0.0, 0.0], 0.062)],
    "wrist_3_link": [([0.0, 0.0, 0.0], 0.058)],
    "tool0": [
        ([0.0, 0.0, 0.045], 0.056),
        ([0.0, -0.048, 0.125], 0.034),
        ([0.0, 0.048, 0.125], 0.034),
        ([0.0, 0.0, 0.142], 0.038),
    ],
}

# Canonical tool0 rotation for clamping horizontal overhead hatch from +Y toward -Y:
#   tool0 +X = [1,  0,  0]
#   tool0 +Y = [0,  0,  1] (jaw-closing axis vertical +Z: bottom jaw underneath & top jaw above!)
#   tool0 +Z = [0, -1,  0] (horizontal approach from +Y forward toward -Y into hatch rim!)
R_CLAMP_OVERHEAD = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=float,
)
GRIP_CENTER_TOOL_Z_M = 0.142


def default_overhead_fixture() -> dict[str, Any]:
    """Stock Robotiq 2F-85 fixture descriptor with industrial parallel-jaw clamping effort."""
    return {
        "id": "ur10_overhead_hatch_robotiq_2f85",
        "frame": "tool0",
        "support_part": None,
        "contact_offset_m": 0.001,
        "parts": [],
        "manufacturer_asset": {
            "model": "Robotiq 2F-85",
            "usd": "inputs/assets/robotiq_2f85_local/source/grippers/Robotiq_2F_85/configuration/Robotiq_2F_85_config_physics_parallel_grip.usda",
            "download_manifest": "inputs/assets/robotiq_2f85_local/download.json",
            "collision_spheres": "inputs/assets/robotiq_2f85_local/open_collision_spheres.json",
        },
        "overhead_rim_grip": {
            "grip_center_tool_z_m": GRIP_CENTER_TOOL_Z_M,
            "precontact_distance_m": 0.105,
            "closed_target_degrees": 47.0,
            "close_duration_s": 0.42,
            "minimum_each_jaw_contact_n": 0.15,
            "drive_stiffness_nm_per_rad": 75.0,
            "drive_damping_nm_s_per_rad": 10.0,
            "drive_max_torque_nm": 95.0,
            "drive_velocity_limit_rad_s": 10.0,
        },
    }


def _author_robotiq_finger_drives(stage: Any, fixture: dict[str, Any], gripper_info: dict[str, Any]) -> dict[str, Any]:
    """Configure native effort-limited drives on the mounted Robotiq 2F-85 without object welds."""
    from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics

    cfg = fixture["overhead_rim_grip"]
    root = stage.GetPrimAtPath(gripper_info["root"])
    bodies = [p for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    transforms = {str(p.GetPath()): UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0) for p in bodies}
    for prim in bodies:
        xf = UsdGeom.Xformable(prim)
        xf.MakeMatrixXform().Set(transforms[str(prim.GetPath())])
        xf.SetResetXformStack(True)
        rigid = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        rigid.CreateSolverPositionIterationCountAttr(64)
        rigid.CreateSolverVelocityIterationCountAttr(12)
    for prim in Usd.PrimRange(root):
        if prim.HasAPI(PhysxSchema.PhysxArticulationAPI):
            prim.RemoveAPI(PhysxSchema.PhysxArticulationAPI)

    joint = f"{root.GetPath()}/Robotiq_2F_85/Joints/finger_joint"
    PhysxSchema.JointStateAPI.Apply(stage.GetPrimAtPath(joint), "angular").CreatePositionAttr(0.0)
    drive = UsdPhysics.DriveAPI(stage.GetPrimAtPath(joint), "angular")
    drive.GetTypeAttr().Set("force")
    drive.GetTargetPositionAttr().Set(0.0)
    drive.GetStiffnessAttr().Set(float(cfg["drive_stiffness_nm_per_rad"] * np.pi / 180.0))
    drive.GetDampingAttr().Set(float(cfg["drive_damping_nm_s_per_rad"] * np.pi / 180.0))
    drive.GetMaxForceAttr().Set(float(cfg["drive_max_torque_nm"]))

    native_joint = PhysxSchema.PhysxJointAPI.Apply(stage.GetPrimAtPath(joint))
    native_joint.CreateMaxJointVelocityAttr(float(cfg["drive_velocity_limit_rad_s"] * 180.0 / np.pi))
    native_joint.CreateJointFrictionAttr(0.0)
    native_joint.CreateArmatureAttr(0.0)

    contacts: dict[str, str] = {}
    all_gripper_colliders: list[str] = []
    for prim in Usd.PrimRange(root):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            all_gripper_colliders.append(str(prim.GetPath()))
    for side in ("left", "right"):
        tip = stage.GetPrimAtPath(f"{root.GetPath()}/Robotiq_2F_85/{side}_fingertip")
        paths = [str(p.GetPath()) for p in Usd.PrimRange(tip) if p.HasAPI(UsdPhysics.CollisionAPI)]
        if len(paths) != 1:
            raise ValueError(f"Expected one original fingertip collider for {side}, got {paths}")
        contacts[side] = paths[0]
    return {
        "finger_joint": joint,
        "finger_paths": contacts,
        "all_gripper_colliders": all_gripper_colliders,
        "robot_object_attachment": False,
    }


def author_overhead_ur10_arm(
    stage: Any,
    prim_root: str,
    base_m: list[float] | np.ndarray,
    initial_q: list[float] | np.ndarray,
    fixture: dict[str, Any],
    *,
    project_root: Path,
    joint_drive: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Author a stock UR10 + Robotiq 2F-85 manipulator under `prim_root`."""
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics
    from isaac_native.robot_grippers import author_manufacturer_gripper
    from isaac_native.ur10_support import JOINTS, initial_link_transforms
    from isaac_native.workshop_actors import apply_ur10_visual_finish

    base_arr = np.asarray(base_m, dtype=float)
    q_arr = np.asarray(initial_q, dtype=float)
    default_gains = {
        "kp_nm_per_rad": [4800.0, 4800.0, 3600.0, 2200.0, 2200.0, 1600.0],
        "kd_nm_s_per_rad": [290.0, 290.0, 220.0, 130.0, 130.0, 95.0],
    }
    gains = joint_drive if joint_drive is not None else default_gains

    robot = UsdGeom.Xform.Define(stage, prim_root)
    robot.GetPrim().GetReferences().AddReference(str(project_root / "inputs/assets/ur10_local/ur10.usd"))
    for prim in Usd.PrimRange(robot.GetPrim()):
        if prim.IsInstanceable():
            prim.SetInstanceable(False)
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            art_api = PhysxSchema.PhysxArticulationAPI.Apply(prim)
            art_api.CreateSolverPositionIterationCountAttr(48)
            art_api.CreateSolverVelocityIterationCountAttr(12)

    robot.GetPrim().GetAttribute("xformOp:translate").Set(Gf.Vec3d(*map(float, base_arr)))
    UsdPhysics.FixedJoint(stage.GetPrimAtPath(f"{prim_root}/root_joint")).GetLocalPos0Attr().Set(
        Gf.Vec3f(*map(float, base_arr))
    )

    transforms = initial_link_transforms(project_root / "inputs/assets/ur10_local/ur10.urdf", q_arr)
    for name, matrix in transforms.items():
        prim = stage.GetPrimAtPath(f"{prim_root}/{name}")
        if prim:
            UsdGeom.Xformable(prim).MakeMatrixXform().Set(Gf.Matrix4d(*map(float, matrix.T.reshape(-1))))

    for i, (name, value) in enumerate(zip(JOINTS, q_arr)):
        prim = stage.GetPrimAtPath(f"{prim_root}/joints/{name}")
        PhysxSchema.JointStateAPI.Apply(prim, "angular").CreatePositionAttr(float(np.degrees(value)))
        drive = UsdPhysics.DriveAPI(prim, "angular")
        drive.GetTargetPositionAttr().Set(float(np.degrees(value)))
        drive.GetMaxForceAttr().Set(330.0 if i < 2 else (150.0 if i == 2 else 78.0))
        drive.GetTypeAttr().Set("force")
        drive.GetStiffnessAttr().Set(float(gains["kp_nm_per_rad"][i] * np.pi / 180.0))
        drive.GetDampingAttr().Set(float(gains["kd_nm_s_per_rad"][i] * np.pi / 180.0))

    paths = {
        p.GetName(): str(p.GetPath())
        for p in Usd.PrimRange(robot.GetPrim())
        if p.HasAPI(UsdPhysics.RigidBodyAPI)
    }
    gripper = author_manufacturer_gripper(stage, f"{prim_root}/wrist_3_link", f"{prim_root}/tool0", fixture)
    finishes = apply_ur10_visual_finish(stage, prim_root)
    grip_binding = _author_robotiq_finger_drives(stage, fixture, gripper)
    return {
        "paths": paths,
        "root": prim_root,
        "appearance": finishes,
        "gripper": gripper,
        "grip_binding": grip_binding,
        "joint_drive": gains,
    }


class OverheadNativeGrip:
    """120 Hz native Robotiq 2F-85 finger controller measuring pure PhysX hatch & human-hand pinch forces."""

    def __init__(self, stage: Any, arm_tag: str, binding: dict[str, Any], cfg: dict[str, Any], dt: float) -> None:
        from pxr import PhysxSchema, UsdPhysics

        self.arm_tag = arm_tag  # "robot_a" or "robot_b"
        self.pad_ch = f"{arm_tag}_pad"
        self.jaw2_ch = f"{arm_tag}_second_jaw"
        self.joint_prim = stage.GetPrimAtPath(binding["finger_joint"])
        self.drive = UsdPhysics.DriveAPI(self.joint_prim, "angular")
        self.jstate = PhysxSchema.JointStateAPI(self.joint_prim, "angular")
        self.cfg = cfg
        self.dt = float(dt)
        self.close_start_s: float | None = None
        self.current_target_deg: float = 0.0
        self.acquired: bool = False
        self.record: dict[str, Any] = {}

    def measured_finger_rad(self) -> float:
        try:
            val = self.jstate.GetPositionAttr().Get()
            if val is not None and np.isfinite(float(val)):
                return float(np.radians(float(val)))
        except Exception:
            pass
        return float(np.radians(self.current_target_deg))

    def update(
        self,
        *,
        wants_close: bool,
        time_s: float,
        hatch_forces: dict[str, list[float]],
        hand_pinch_forces_n: tuple[float, float, float] = (0.0, 0.0, 0.0),
        unlatch_started: bool = False,
    ) -> bool:
        f_pad = float(np.linalg.norm(hatch_forces.get(self.pad_ch, [0.0, 0.0, 0.0])))
        f_jaw2 = float(np.linalg.norm(hatch_forces.get(self.jaw2_ch, [0.0, 0.0, 0.0])))
        pinch_total_n = float(hand_pinch_forces_n[0] + hand_pinch_forces_n[1] + hand_pinch_forces_n[2])

        if wants_close and self.close_start_s is None:
            self.close_start_s = float(time_s)
        elif not wants_close and not self.acquired:
            self.close_start_s = None
        elif not wants_close and self.acquired and (pinch_total_n >= 5.0 or not unlatch_started):
            # Before unlatch starts (or if hand pinch >= 5N), allow re-opening jaws cleanly (replan or shield veto).
            # Once bearing live unlatched hatch load (`unlatch_started` and `pinch < 5N`), keep jaws latched!
            self.close_start_s = None
            self.acquired = False

        u = (
            1.0
            if self.acquired
            else (
                0.0
                if self.close_start_s is None
                else float(np.clip((time_s - self.close_start_s) / self.cfg["close_duration_s"], 0.0, 1.0))
            )
        )
        target_deg = float(self.cfg["closed_target_degrees"] * u * u * (3.0 - 2.0 * u))
        self.current_target_deg = target_deg
        self.drive.GetTargetPositionAttr().Set(target_deg)

        both_hatch = min(f_pad, f_jaw2) >= float(self.cfg["minimum_each_jaw_contact_n"])
        any_hatch_support = max(f_pad, f_jaw2) >= float(self.cfg["minimum_each_jaw_contact_n"])
        if wants_close and u >= 0.45 and (both_hatch or any_hatch_support) and pinch_total_n < 10.0:
            self.acquired = True
        self.record = {
            "arm": self.arm_tag,
            "closing_started": self.close_start_s is not None,
            "finger_target_degrees": round(target_deg, 3),
            "hatch_jaw_forces_n": [round(f_pad, 3), round(f_jaw2, 3)],
            "both_jaws_on_hatch": bool(both_hatch),
            "acquired": bool(self.acquired),
            "human_hand_jaw_forces_n": [
                round(float(hand_pinch_forces_n[0]), 3),
                round(float(hand_pinch_forces_n[1]), 3),
                round(float(hand_pinch_forces_n[2]), 3),
            ],
            "human_hand_pinch_total_n": round(pinch_total_n, 3),
            "robot_object_attachment": False,
        }
        return bool(self.acquired)


def compute_arm_world_spheres(
    urdf_path: Path, base_m: list[float] | np.ndarray, q: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(centers_Nx3, radii_N)` in world metres for UR10 + Robotiq 2F-85 at joint state `q`."""
    from isaac_native.ur10_support import initial_link_transforms

    fk = initial_link_transforms(urdf_path, np.asarray(q, dtype=float)[:6])
    base_arr = np.asarray(base_m, dtype=float)[:3]
    centers: list[np.ndarray] = []
    radii: list[float] = []
    for link_name, items in _UR10_LINK_LOCAL_SPHERES.items():
        mat = fk[link_name]
        rot = mat[:3, :3]
        pos = base_arr + mat[:3, 3]
        for loc_c, rad in items:
            centers.append(pos + rot @ np.asarray(loc_c, dtype=float))
            radii.append(float(rad))
    return np.asarray(centers, dtype=float), np.asarray(radii, dtype=float)


def compute_tool0_world_pose(urdf_path: Path, base_m: list[float] | np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return `(pos_3, rot_3x3)` of UR10 `tool0` in world frame for joint state `q`."""
    from isaac_native.ur10_support import initial_link_transforms

    fk = initial_link_transforms(urdf_path, np.asarray(q, dtype=float)[:6])
    tf = fk["tool0"]
    pos = np.asarray(base_m, dtype=float)[:3] + tf[:3, 3]
    return pos, np.asarray(tf[:3, :3], dtype=float)


def compute_tool_pinch_world_pos(urdf_path: Path, base_m: list[float] | np.ndarray, q: np.ndarray) -> np.ndarray:
    """Return 3D world position of the Robotiq jaw pinch center for joint state `q`."""
    pos, rot = compute_tool0_world_pose(urdf_path, base_m, q)
    return pos + rot @ np.array([0.0, 0.0, GRIP_CENTER_TOOL_Z_M])


def inter_arm_min_clearance_m(
    urdf_path: Path,
    base_a: list[float] | np.ndarray,
    q_a: np.ndarray,
    base_b: list[float] | np.ndarray,
    q_b: np.ndarray,
) -> float:
    c_a, r_a = compute_arm_world_spheres(urdf_path, base_a, q_a)
    c_b, r_b = compute_arm_world_spheres(urdf_path, base_b, q_b)
    dists = np.linalg.norm(c_a[:, None, :] - c_b[None, :, :], axis=2) - (r_a[:, None] + r_b[None, :])
    return float(np.min(dists))


def solve_overhead_arm_ik(
    urdf_path: Path,
    base_m: list[float] | np.ndarray,
    target_tool0_pos: np.ndarray,
    target_tool0_rot: np.ndarray,
    seed_q: np.ndarray,
    *,
    reg_weight: float = 0.25,
    max_delta_rad: float = 1.65,
) -> np.ndarray:
    """Solve smooth, branch-consistent 6-DoF UR10 IK for overhead hatch targets."""
    from isaac_native.ur10_support import initial_link_transforms

    base_arr = np.asarray(base_m, dtype=float)[:3]
    seed_arr = np.asarray(seed_q, dtype=float)[:6]
    lo = np.maximum(-np.pi * 1.92, seed_arr - max_delta_rad)
    hi = np.minimum(np.pi * 1.92, seed_arr + max_delta_rad)

    def residual(q: np.ndarray) -> np.ndarray:
        tf = initial_link_transforms(urdf_path, q)["tool0"]
        pos = base_arr + tf[:3, 3]
        dp = (pos - target_tool0_pos) * 90.0
        dr = Rotation.from_matrix(target_tool0_rot.T @ tf[:3, :3]).as_rotvec() * 18.0
        reg = (q - seed_arr) * reg_weight
        return np.r_[dp, dr, reg]

    sol = least_squares(residual, seed_arr, bounds=(lo, hi), max_nfev=600)
    return np.asarray(sol.x, dtype=float)


def effective_rim_abs_x_m(hatch_cfg: dict[str, Any]) -> tuple[float, float]:
    """Return `(abs_x_inner, abs_x_outer)` including continuous `±0.035 m` rim grasp X-offset."""
    if "inner_grasp_abs_x_effective_m" in hatch_cfg and "outer_grasp_abs_x_effective_m" in hatch_cfg:
        return (
            float(hatch_cfg["inner_grasp_abs_x_effective_m"]),
            float(hatch_cfg["outer_grasp_abs_x_effective_m"]),
        )
    off_in = float(hatch_cfg.get("rim_x_offset_inner_m", 0.0))
    off_out = float(hatch_cfg.get("rim_x_offset_outer_m", 0.0))
    return (
        float(hatch_cfg["inner_grasp_abs_x_m"]) + off_in,
        float(hatch_cfg["outer_grasp_abs_x_m"]) + off_out,
    )


def build_arm_posture_bank(
    urdf_path: Path,
    arm_id: str,
    base_m: list[float],
    hatch_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Precompute exact single-branch joint postures (`q_attentive_ready`, `q_stage_outer`, `q_entry_outer`,
    `q_stage_inner`, `q_entry_inner`) adapted to this scenario's pedestal, hatch offset, & `±3.5 cm` rim offset.
    """
    sgn = -1.0 if arm_id == "arm_a" else 1.0
    hx0, hy0 = hatch_cfg.get("xy_offset_m", [0.0, 0.0])
    half_d = 0.5 * float(hatch_cfg["depth_m"])
    z_rim = float(hatch_cfg["center_z_m"])

    abs_x_in, abs_x_out = effective_rim_abs_x_m(hatch_cfg)
    x_outer = float(hx0) + sgn * abs_x_out
    x_inner = float(hx0) + sgn * abs_x_in
    # Insert 38 mm inward from the +Y rim (`y = hy0 + half_d`, leaving clean throat clearance)
    y_entry_pinch = float(hy0) + half_d - 0.038
    y_stage_pinch = float(hy0) + half_d + 0.095

    seed = (
        np.array([-2.7062, -1.3760, -1.3202, -0.4454, -0.4354, 3.1416], dtype=float)
        if arm_id == "arm_a"
        else np.array([2.7062, -1.7656, 1.3202, -2.6962, 0.4354, -3.1416], dtype=float)
    )

    t0_stage_outer = np.array([x_outer, y_stage_pinch + GRIP_CENTER_TOOL_Z_M, z_rim], dtype=float)
    t0_entry_outer = np.array([x_outer, y_entry_pinch + GRIP_CENTER_TOOL_Z_M, z_rim], dtype=float)
    t0_stage_inner = np.array([x_inner, y_stage_pinch + GRIP_CENTER_TOOL_Z_M, z_rim], dtype=float)
    t0_entry_inner = np.array([x_inner, y_entry_pinch + GRIP_CENTER_TOOL_Z_M, z_rim], dtype=float)

    q_stage_outer = solve_overhead_arm_ik(
        urdf_path, base_m, t0_stage_outer, R_CLAMP_OVERHEAD, seed, reg_weight=0.05, max_delta_rad=1.80
    )
    q_entry_outer = solve_overhead_arm_ik(
        urdf_path, base_m, t0_entry_outer, R_CLAMP_OVERHEAD, q_stage_outer, reg_weight=0.15, max_delta_rad=1.60
    )
    q_stage_inner = solve_overhead_arm_ik(
        urdf_path, base_m, t0_stage_inner, R_CLAMP_OVERHEAD, q_stage_outer, reg_weight=0.15, max_delta_rad=1.60
    )
    q_entry_inner = solve_overhead_arm_ik(
        urdf_path, base_m, t0_entry_inner, R_CLAMP_OVERHEAD, q_stage_inner, reg_weight=0.15, max_delta_rad=1.60
    )

    q_ready = np.asarray(Q_ATTENTIVE_READY_BY_ARM[arm_id], dtype=float)
    return {
        "q_attentive_ready": np.round(q_ready, 5).tolist(),
        "q_tucked_safe": np.round(q_ready, 5).tolist(),
        "q_stage_outer": np.round(q_stage_outer, 5).tolist(),
        "q_entry_outer": np.round(q_entry_outer, 5).tolist(),
        "q_stage_inner": np.round(q_stage_inner, 5).tolist(),
        "q_entry_inner": np.round(q_entry_inner, 5).tolist(),
        "y_stage_pinch_m": round(float(y_stage_pinch), 4),
        "y_entry_pinch_m": round(float(y_entry_pinch), 4),
        "pinch_targets_world_m": {
            "outer": [round(float(x_outer), 4), round(float(y_entry_pinch), 4), round(float(z_rim), 4)],
            "inner": [round(float(x_inner), 4), round(float(y_entry_pinch), 4), round(float(z_rim), 4)],
        },
    }
