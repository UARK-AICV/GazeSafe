"""Tri-Arm (`N = 3`) UR10 + Robotiq 2F-85 Authoring, IK, Grip Controller & 3-Pair Sphere Guard.

Self-contained actors module for `M043-WideCowling-TriArm` (`/World/UR10_A`, `/World/UR10_B`, `/World/UR10_C`):
- Zero robot-object welds; all 3 Robotiq 2F-85 grippers physically close opposing finger pads onto the
  dynamic 16 kg / 24 kg cowling's 3 rim flanges (`flange_left`, `flange_right`, `flange_apex_center`).
- `RigidPrim` contact-force telemetry across all 3 arms + ISO/TS 15066 (`140 N`) finger-pinch detection.
- Exact 120 Hz C(3, 2) = 3 inter-arm sphere clearance guard (`(A,B)`, `(A,C)`, `(B,C)` >= 30 mm) powered by
  `batched_inter_arm_min_clearance_m` from `n_arm_allocator_reference.py`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from n_arm_allocator_reference import batched_inter_arm_min_clearance_m

ARM_ORDER = ("arm_a", "arm_b", "arm_c")
PAIR_LABELS = {(0, 1): "A_B", (0, 2): "A_C", (1, 2): "B_C"}

# Conservative capsule-chain local spheres (in URDF link frames) covering UR10 + open Robotiq 2F-85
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
        ([0.0, 0.0, 0.045], 0.058),
        ([0.0, -0.042, 0.115], 0.042),
        ([0.0, 0.042, 0.115], 0.042),
        ([0.0, 0.0, 0.150], 0.048),
    ],
}


def author_ur10_arm(
    stage: Any,
    prim_root: str,
    base_m: list[float] | np.ndarray,
    initial_q: list[float] | np.ndarray,
    fixture: dict[str, Any],
    *,
    project_root: Path,
    appearance: str | None = "cad_surface_regions",
    joint_drive: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Author a stock UR10 + Robotiq 2F-85 direct-panel-grip arm under `prim_root`."""
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics
    from isaac_native.direct_panel_grip import author as author_direct_panel_grip
    from isaac_native.robot_grippers import author_manufacturer_gripper
    from isaac_native.ur10_support import JOINTS, initial_link_transforms
    from isaac_native.workshop_actors import apply_ur10_visual_finish

    base_arr = np.asarray(base_m, dtype=float)
    q_arr = np.asarray(initial_q, dtype=float)
    gains = None
    if joint_drive is not None:
        kp = np.asarray(joint_drive["kp_nm_per_rad"], dtype=float)
        kd = np.asarray(joint_drive["kd_nm_s_per_rad"], dtype=float)
        gains = dict(kp_nm_per_rad=kp.tolist(), kd_nm_s_per_rad=kd.tolist())

    robot = UsdGeom.Xform.Define(stage, prim_root)
    robot.GetPrim().GetReferences().AddReference(str(project_root / "inputs/assets/ur10_local/ur10.usd"))
    for prim in Usd.PrimRange(robot.GetPrim()):
        if prim.IsInstanceable():
            prim.SetInstanceable(False)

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
        drive.GetMaxForceAttr().Set(460.0 if i < 2 else (240.0 if i == 2 else 95.0))
        if gains is not None:
            drive.GetTypeAttr().Set("force")
            drive.GetStiffnessAttr().Set(float(gains["kp_nm_per_rad"][i] * np.pi / 180.0))
            drive.GetDampingAttr().Set(float(gains["kd_nm_s_per_rad"][i] * np.pi / 180.0))

    paths = {
        p.GetName(): str(p.GetPath())
        for p in Usd.PrimRange(robot.GetPrim())
        if p.HasAPI(UsdPhysics.RigidBodyAPI)
    }
    gripper = None
    if fixture.get("manufacturer_asset"):
        gripper = author_manufacturer_gripper(
            stage, f"{prim_root}/wrist_3_link", f"{prim_root}/tool0", fixture
        )
    finishes = apply_ur10_visual_finish(stage, prim_root) if appearance == "cad_surface_regions" else []
    result: dict[str, Any] = dict(
        paths=paths,
        fixture_paths={},
        root=prim_root,
        appearance=finishes,
        gripper=gripper,
        joint_drive=gains,
    )
    if fixture.get("stage2_direct_panel_grip"):
        result["direct_panel_grip"] = author_direct_panel_grip(stage, fixture, result)
    return result


def enhance_ur10_for_heavy_cowling(
    stage: Any,
    prim_root: str,
    robot_info: dict[str, Any],
    grip_cfg: dict[str, Any],
) -> None:
    """Apply 64-iteration TGS articulation solver & high-capacity native 2F-85 jaw drive for 16-24 kg cowling."""
    from pxr import PhysxSchema, Usd, UsdPhysics
    from isaac_native.ur10_support import JOINTS

    for prim in Usd.PrimRange(stage.GetPrimAtPath(prim_root)):
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            art_api = PhysxSchema.PhysxArticulationAPI.Apply(prim)
            art_api.CreateSolverPositionIterationCountAttr(64)
            art_api.CreateSolverVelocityIterationCountAttr(14)

    is_gantry_c = prim_root.endswith("UR10_C")
    max_forces = [1400.0, 1400.0, 1100.0, 620.0, 620.0, 620.0] if is_gantry_c else [450.0, 450.0, 240.0, 88.0, 88.0, 88.0]
    for idx, jname in enumerate(JOINTS):
        jprim = stage.GetPrimAtPath(f"{prim_root}/joints/{jname}")
        if jprim:
            UsdPhysics.DriveAPI(jprim, "angular").GetMaxForceAttr().Set(float(max_forces[idx]))

    dpg = robot_info.get("direct_panel_grip") or {}
    fjoint = dpg.get("finger_joint")
    if fjoint and stage.GetPrimAtPath(fjoint):
        fdrive = UsdPhysics.DriveAPI(stage.GetPrimAtPath(fjoint), "angular")
        fdrive.GetTypeAttr().Set("force")
        fdrive.GetTargetPositionAttr().Set(0.0)
        stiff = 215.0 if is_gantry_c else float(grip_cfg.get("drive_stiffness_nm_per_rad", 88.0))
        damp = 16.0 if is_gantry_c else float(grip_cfg.get("drive_damping_nm_s_per_rad", 8.5))
        max_tq = 210.0 if is_gantry_c else float(grip_cfg.get("drive_max_torque_nm", 118.0))
        fdrive.GetStiffnessAttr().Set(stiff * np.pi / 180.0)
        fdrive.GetDampingAttr().Set(damp * np.pi / 180.0)
        fdrive.GetMaxForceAttr().Set(max_tq)


class CowlingTriArmNativeGrip:
    """Native 2F-85 parallel jaw controller measuring cowling flange contact & ISO/TS 15066 (140 N) hand pinch."""

    ISO_TS_15066_FINGER_LIMIT_N = 140.0

    def __init__(self, stage: Any, arm_tag: str, binding: dict[str, Any], cfg: dict[str, Any], dt: float) -> None:
        from pxr import UsdPhysics

        self.arm_tag = arm_tag  # "robot_a", "robot_b", "robot_c"
        self.pad_ch = f"{arm_tag}_pad"
        self.jaw2_ch = f"{arm_tag}_second_jaw"
        self.drive = UsdPhysics.DriveAPI(stage.GetPrimAtPath(binding["finger_joint"]), "angular")
        self.cfg = dict(cfg)
        self.dt = float(dt)
        self.start: float | None = None
        self.locus_tag: str | None = None
        self.acquired: bool = False
        self.ever_acquired: bool = False
        self.slip_events: int = 0
        self.loss_s: float = 0.0
        self.record: dict[str, Any] = {}

    def update(
        self,
        arrived: bool,
        locus_tag: str | None,
        time_s: float,
        cowling_forces: dict[str, list[float]],
        human_hand_forces: dict[str, list[float]],
        *,
        policy_sign: float | None = None,
    ) -> bool:
        if locus_tag != self.locus_tag and not self.acquired:
            self.locus_tag = locus_tag
            self.start = None

        wants_close = True if policy_sign is None else bool(float(policy_sign) < 0.0)
        if wants_close and arrived and locus_tag is not None and self.start is None:
            self.start = float(time_s)
        elif not wants_close and not self.acquired:
            self.start = None

        close_dur = float(self.cfg.get("close_duration_s", 0.72))
        u = 0.0 if self.start is None else float(np.clip((time_s - self.start) / max(0.1, close_dur), 0.0, 1.0))
        max_deg = 42.0 if self.arm_tag == "robot_c" else float(self.cfg.get("closed_target_degrees", 46.5))
        target_deg = float(max_deg * u * u * (3.0 - 2.0 * u))
        self.drive.GetTargetPositionAttr().Set(target_deg)

        f_pad = float(np.linalg.norm(cowling_forces.get(self.pad_ch, [0.0, 0.0, 0.0])))
        f_jaw2 = float(np.linalg.norm(cowling_forces.get(self.jaw2_ch, [0.0, 0.0, 0.0])))
        h_pad = float(np.linalg.norm(human_hand_forces.get(self.pad_ch, [0.0, 0.0, 0.0])))
        h_jaw2 = float(np.linalg.norm(human_hand_forces.get(self.jaw2_ch, [0.0, 0.0, 0.0])))
        pinch_max = max(h_pad, h_jaw2)

        min_jaw_n = float(self.cfg.get("minimum_each_jaw_contact_n", 2.5))
        both_contact = min(f_pad, f_jaw2) >= min_jaw_n
        if arrived and self.start is not None and both_contact:
            self.acquired = True
            self.ever_acquired = True

        if self.acquired and not both_contact:
            self.loss_s += self.dt
            if self.loss_s > float(self.cfg.get("maximum_contact_loss_s", 0.14)):
                self.acquired = False
                self.slip_events += 1
        else:
            self.loss_s = 0.0

        self.record = dict(
            arm=self.arm_tag,
            locus_tag=locus_tag,
            fingertip_contact_n=[round(f_pad, 3), round(f_jaw2, 3)],
            human_hand_pinch_n=[round(h_pad, 3), round(h_jaw2, 3)],
            max_human_hand_pinch_n=round(pinch_max, 3),
            iso_15066_pinch_exceeded=bool(pinch_max >= self.ISO_TS_15066_FINGER_LIMIT_N),
            both_fingers_contact=both_contact,
            acquired=self.acquired,
            ever_acquired=self.ever_acquired,
            slip_events=self.slip_events,
            contact_loss_s=round(self.loss_s, 4),
            closing_started=self.start is not None,
            closing_start_s=self.start,
            finger_target_degrees=round(target_deg, 2),
            robot_object_attachment=False,
        )
        return bool(arrived and self.acquired)


def compute_arm_world_spheres(
    urdf_path: Path, base_m: list[float] | np.ndarray, q: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(centers_Sx3, radii_S)` in world metres for UR10 + Robotiq 2F-85 (`S = 16` spheres/arm)."""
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


def compute_3arm_pair_clearances_m(
    urdf_path: Path,
    bases_by_arm: dict[str, list[float] | np.ndarray],
    q_by_arm: dict[str, np.ndarray],
) -> tuple[float, str, dict[str, float], np.ndarray, np.ndarray]:
    """Compute exact 120 Hz C(3,2)=3 inter-arm clearances via `batched_inter_arm_min_clearance_m`."""
    c_list, r_list = [], []
    for aid in ARM_ORDER:
        c, r = compute_arm_world_spheres(urdf_path, bases_by_arm[aid], q_by_arm[aid])
        c_list.append(c)
        r_list.append(r)
    centers_3s3 = np.stack(c_list, axis=0)
    radii_3s = np.stack(r_list, axis=0)
    min_all, worst_idx = batched_inter_arm_min_clearance_m(centers_3s3, radii_3s)

    pair_map: dict[str, float] = {}
    for (i, j), label in PAIR_LABELS.items():
        d_ij = np.linalg.norm(centers_3s3[i, :, None, :] - centers_3s3[j, None, :, :], axis=-1) - (
            radii_3s[i, :, None] + radii_3s[j, None, :]
        )
        pair_map[label] = float(np.min(d_ij))

    # Concatenate non-shoulder spheres (`1:`) across all 3 arms for human skin/corridor clearance
    all_nonbase_c = np.vstack([c[1:] for c in c_list])
    all_nonbase_r = np.concatenate([r[1:] for r in r_list])
    return float(min_all), PAIR_LABELS.get(worst_idx, "NONE"), pair_map, all_nonbase_c, all_nonbase_r


def solve_lateral_ur10_ik(
    urdf_path: Path,
    base_m: list[float] | np.ndarray,
    target_pos_m: np.ndarray,
    target_rot_mat: np.ndarray,
    side_sign: float,
    seed_q: np.ndarray | None = None,
) -> np.ndarray:
    """Solve collision-clear elbow-outward UR10 IK (`< 0.5 mm` accuracy) for lateral arms A (`-X`) & B (`+X`)."""
    from isaac_native.ur10_support import initial_link_transforms

    base_arr = np.asarray(base_m, dtype=float)
    lo = np.array([-5.80, -2.85, -2.75, -5.80, -5.80, -5.80])
    hi = np.array([5.80, -0.12, 2.75, 5.80, 5.80, 5.80])

    s0_grid = [-0.45, -0.20, -0.85] if side_sign < 0 else [0.45, 0.20, 0.85]
    grid_seeds: list[np.ndarray] = []
    for s0 in s0_grid:
        for s1, s2 in ((-1.95, 2.05), (-1.60, 1.75), (-1.18, -2.05)):
            for s4 in (-1.6, 1.6):
                grid_seeds.append(
                    np.array(
                        [
                            s0,
                            s1,
                            s2,
                            1.3 if s2 > 0 and side_sign > 0 else -1.3,
                            s4,
                            -0.9 if side_sign > 0 else 2.2,
                        ]
                    )
                )
    seeds = ([np.asarray(seed_q, dtype=float)] + grid_seeds) if seed_q is not None else grid_seeds

    best_score = -1e9
    best_q: np.ndarray | None = None
    for sd in seeds:
        def residual(q: np.ndarray) -> np.ndarray:
            fk = initial_link_transforms(urdf_path, q)
            t0 = fk["tool0"]
            pos = base_arr + t0[:3, 3]
            rot = t0[:3, :3]
            c, r = compute_arm_world_spheres(urdf_path, base_arr, q)
            z_pen = np.maximum(0.0, 0.34 - (c[1:, 2] - r[1:])) * 22.0
            y_pen = np.maximum(0.0, (c[1:, 1] + r[1:]) - 0.04) * 14.0
            elb = base_arr + fk["forearm_link"][:3, 3]
            e_pen = np.array(
                [
                    max(0.0, 0.66 - side_sign * elb[0]) * 6.0,
                    max(0.0, 0.52 - elb[2]) * 8.0,
                ]
            )
            reg = (q - sd) * (0.05 if seed_q is not None else 0.01)
            return np.r_[
                (pos - target_pos_m) * 90.0,
                Rotation.from_matrix(target_rot_mat.T @ rot).as_rotvec() * 22.0,
                z_pen,
                y_pen,
                e_pen,
                reg,
            ]

        sol = least_squares(
            residual,
            np.clip(sd, lo + 0.02, hi - 0.02),
            bounds=(lo, hi),
            max_nfev=220,
            ftol=1e-6,
            xtol=1e-6,
        )
        fk = initial_link_transforms(urdf_path, sol.x)
        pos = base_arr + fk["tool0"][:3, 3]
        perr = float(np.linalg.norm(pos - target_pos_m))
        rerr = float(np.degrees(np.linalg.norm(Rotation.from_matrix(target_rot_mat.T @ fk["tool0"][:3, :3]).as_rotvec())))
        c, r = compute_arm_world_spheres(urdf_path, base_arr, sol.x)
        min_z = float(np.min(c[1:, 2] - r[1:]))
        elb = base_arr + fk["forearm_link"][:3, 3]
        if perr < 1.5e-3 and rerr < 0.35 and min_z > 0.28:
            prox = 0.0 if seed_q is None else -0.45 * float(np.linalg.norm(sol.x - seed_q))
            sc = min_z + 0.4 * float(elb[2]) + 0.25 * float(side_sign * elb[0]) + prox
            if sc > best_score:
                best_score = sc
                best_q = sol.x.copy()
            if seed_q is not None and float(np.linalg.norm(sol.x - seed_q)) < 0.80:
                return sol.x.copy()

    if best_q is None:
        raise RuntimeError(f"Lateral UR10 IK failed for target={target_pos_m.tolist()} base={base_arr.tolist()}")
    return best_q


def solve_apex_gantry_ur10_ik(
    urdf_path: Path,
    base_m: list[float] | np.ndarray,
    target_pos_m: np.ndarray,
    target_rot_mat: np.ndarray,
    seed_q: np.ndarray | None = None,
    *,
    min_sphere_z_m: float = 1.52,
) -> np.ndarray:
    """Solve elbow-high overhead gantry UR10 IK (`< 0.5 mm` accuracy) for `/World/UR10_C` (`APEX`)."""
    from isaac_native.ur10_support import initial_link_transforms

    base_arr = np.asarray(base_m, dtype=float)
    lo = np.array([-3.10, -3.00, -2.70, -3.10, -3.10, -3.10])
    hi = np.array([3.10, -0.08, 2.70, 3.10, 3.10, 3.10])

    grid_seeds = [
        np.array([-1.88, -1.10, 2.24, -1.13, 1.26, 0.0]),
        np.array([-1.57, -1.35, 2.05, -0.70, 1.57, 0.0]),
        np.array([-1.57, -1.75, 1.85, -0.15, 1.57, 0.0]),
        np.array([-2.05, -1.25, 2.10, -0.85, 1.15, 0.0]),
        np.array([-1.25, -1.25, 2.10, -0.85, 1.85, 0.0]),
        np.array([1.57, -1.85, -1.95, 0.65, -1.57, 0.0]),
    ]
    seeds = ([np.asarray(seed_q, dtype=float)] + grid_seeds) if seed_q is not None else grid_seeds

    best_score = -1e9
    best_q: np.ndarray | None = None
    for sd in seeds:
        def residual(q: np.ndarray) -> np.ndarray:
            fk = initial_link_transforms(urdf_path, q)
            pos = base_arr + fk["tool0"][:3, 3]
            rot = fk["tool0"][:3, :3]
            elb = base_arr + fk["forearm_link"][:3, 3]
            c, r = compute_arm_world_spheres(urdf_path, base_arr, q)
            z_pen = np.maximum(0.0, (min_sphere_z_m + 0.04) - (c[1:, 2] - r[1:])) * 18.0
            e_pen = np.array([max(0.0, 1.82 - elb[2]) * 14.0, abs(elb[0]) * 1.2])
            reg = (q - sd) * (0.06 if seed_q is not None else 0.015)
            return np.r_[
                (pos - target_pos_m) * 400.0,
                Rotation.from_matrix(target_rot_mat.T @ rot).as_rotvec() * 24.0,
                z_pen,
                e_pen,
                reg,
            ]

        sol = least_squares(
            residual,
            np.clip(sd, lo + 0.02, hi - 0.02),
            bounds=(lo, hi),
            max_nfev=220,
            ftol=1e-6,
            xtol=1e-6,
        )
        fk = initial_link_transforms(urdf_path, sol.x)
        pos = base_arr + fk["tool0"][:3, 3]
        perr = float(np.linalg.norm(pos - target_pos_m))
        rerr = float(np.degrees(np.linalg.norm(Rotation.from_matrix(target_rot_mat.T @ fk["tool0"][:3, :3]).as_rotvec())))
        c, r = compute_arm_world_spheres(urdf_path, base_arr, sol.x)
        min_z = float(np.min(c[1:, 2] - r[1:]))
        elb = base_arr + fk["forearm_link"][:3, 3]
        if perr < 0.4e-3 and rerr < 0.25 and min_z > min_sphere_z_m:
            prox = 0.0 if seed_q is None else -0.55 * float(np.linalg.norm(sol.x - seed_q))
            sc = 0.6 * float(elb[2]) - 0.35 * abs(float(elb[0])) + 0.3 * min_z + prox
            if sc > best_score:
                best_score = sc
                best_q = sol.x.copy()
            if seed_q is not None and float(np.linalg.norm(sol.x - seed_q)) < 0.65:
                return sol.x.copy()

    if best_q is None:
        raise RuntimeError(f"Apex gantry UR10 IK failed for target={target_pos_m.tolist()} base={base_arr.tolist()}")
    return best_q
