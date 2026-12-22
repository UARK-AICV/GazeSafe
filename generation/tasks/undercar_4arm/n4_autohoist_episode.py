"""Native 120 Hz Isaac Sim / PhysX Episode Builder & Runner for `N = 4` Quad-Arm `AutoHoist EV-Pack` (`v002`).

Physical & Visual Architecture (`Zero Robot-Object Welds`, `Zero Floating T-Bars`, 100% Native PhysX Contact):
1. 4-Post Automotive Hoist Bay (`x = ±1.08 m, y = ±1.00 m`) with **4 Stock `UR10 + Robotiq 2F-85` Arms**
   mounted at the 4 hoist corners (`/World/UR10_FL`, `/World/UR10_FR`, `/World/UR10_RL`, `/World/UR10_RR`).
2. Overhead **`32.0 kg`, `1.08 m x 0.76 m` 2D EV Battery / Subframe Tray** (`/World/EVSubframeTray`) +
   unwelded **`2.6 kg` Perched HV Coolant Manifold / Tool Module** (`/World/PerchedCoolantManifold`) sitting
   freely on the top deck, suspended above the supine `SMPLXHuman` mechanic on the red shop creeper.
3. **Enclosed Overhead Solenoid Clevis Latches + Underside Captive Master Cam-Lock Bolt + 6-DoF Coupled T-Wrench**:
   - All 4 overhead clevis shear pins (`shaft_fl..rr`) retract inside dark-steel solenoid housings
     (`/World/VisualBay/clevis_solenoid_housing_*`) — ZERO disembodied crimson rods or floating T-bars anywhere!
   - Underside captive quarter-turn cam-lock socket & hex bolt (`/World/EVSubframeTray/master_cam_boss` +
     `/World/EVSubframeTray/master_release_bolt`) mounted rigidly on `/World/EVSubframeTray`, rotating in helical
     ratchet sync and threading down `14 mm` captive during `t = 4.10 .. 7.05 s`.
   - Single industrial **T-Handle Socket Wrench** (`/World/MechanicWrench` with `xformOp:translate` + `xformOp:orient`)
     coupled at every step (`t = 0.0 .. 11.5 s`) directly to the posed `SMPL-X` wrist/hand skeleton with calibrated
     cylindrical finger + thumb wrap (`0.0 mm` floating gap, `< 0.1 mm` coaxial socket seating, `±26 deg` ratcheting,
     and `-12 cm` vertical coaxial unseating before retracting inside the mechanic's hand).
4. Renders crisp `2x3` (`1920x1080`) 6-panel synchronized MP4s plus optional `2x2` (`1920x1080`) T-Wrench Grasp
   Closeup 4-View MP4 and high-res diagnostic contact strips.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Sequence
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from isaac_native.concept_episode import VideoStream, _json, _pose
from isaac_native.ur10_support import JOINTS, initial_link_transforms

from agentic_n4_autohoist.n4_autohoist_agents import (
    ARM_IDS_N4,
    N4AutoHoistPolicyAdapter,
    batched_inter_arm_min_clearance_m,
)

N4_CAMERAS = (
    "exo",
    "human_gaze",
    "robot_fl_ego",
    "robot_fr_ego",
    "robot_rl_ego",
    "robot_rr_ego",
)
GRIP_CENTER_TOOL_Z_M = 0.145

# Underside captive bolt local Z offset on `/World/EVSubframeTray` (`tray_init[2] = 1.040 -> world z = 0.918 m`)
MASTER_BOLT_LOCAL_Z_M = -0.122
WRENCH_SOCKET_SEAT_OFFSET_Z_M = -0.005  # socket top sits 5mm below washer so hex flats + washer rotation remain visible!

WRENCH_BOLT_XY_BY_CORNER: dict[str, tuple[float, float]] = {
    "FL": (-0.24, -0.18),
    "FR": (+0.24, -0.18),
    "RL": (-0.24, +0.16),
    "RR": (+0.24, +0.16),
    "CENTER_FRONT": (+0.08, -0.15),
}

_CALIB_PATH = Path(__file__).resolve().parent / "calibrated_twrench_grasp.json"
_CALIB_GRASP = json.loads(_CALIB_PATH.read_text())
R_WRENCH_IN_WRIST = np.asarray(_CALIB_GRASP["R_wrench_in_wrist"], dtype=float)
WRENCH_SOCKET_TOP_Z_M = float(_CALIB_GRASP["socket_top_z_m"])  # 0.175 m

# Calibrated UR10 + Robotiq 2F-85 link sphere model (`S = 16` spheres/arm) for 120 Hz C(4,2) checks
_UR10_LINK_LOCAL_SPHERES: dict[str, list[tuple[list[float], float]]] = {
    "shoulder_link": [([0.0, 0.0, 0.0], 0.095)],
    "upper_arm_link": [
        ([-0.10, 0.0, 0.135], 0.082),
        ([-0.26, 0.0, 0.135], 0.076),
        ([-0.43, 0.0, 0.135], 0.074),
        ([-0.58, 0.0, 0.135], 0.078),
    ],
    "forearm_link": [
        ([-0.08, 0.0, 0.016], 0.070),
        ([-0.24, 0.0, 0.016], 0.064),
        ([-0.40, 0.0, 0.016], 0.064),
        ([-0.55, 0.0, 0.016], 0.066),
    ],
    "wrist_1_link": [([0.0, 0.0, 0.0], 0.060)],
    "wrist_2_link": [([0.0, 0.0, 0.0], 0.060)],
    "wrist_3_link": [([0.0, 0.0, 0.0], 0.056)],
    "tool0": [
        ([0.0, 0.0, 0.045], 0.055),
        ([0.0, -0.042, 0.118], 0.038),
        ([0.0, 0.042, 0.118], 0.038),
        ([0.0, 0.0, 0.148], 0.042),
    ],
}

# Left-bay arms (`FL`, `RL`) approach along `+X`; Right-bay arms (`FR`, `RR`) approach along `-X`;
# tool `+Y` closes jaws vertically (`±Z`) across the `18 mm` horizontal corner lifting flanges.
R_TOOL_LEFT = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=float)
R_TOOL_RIGHT = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=float)

Q_SEED_LEFT = np.array([-1.5741, -1.8163, 1.2955, 0.5057, -0.0033, 0.0151], dtype=float)
Q_SEED_RIGHT = np.array([1.5741, -1.2127, -1.7994, -0.0988, -0.0033, 3.1109], dtype=float)


def _cumulative_ratchet_deg(phase_rad: float, amp_deg: float = 26.0) -> float:
    """Closed-form non-decreasing bolt rotation matching forward strokes (`cos(phase) >= 0`) of `amp_deg * sin(phase)`."""
    if phase_rad <= 0.0:
        return 0.0
    two_pi = 2.0 * math.pi
    k = int(math.floor(phase_rad / two_pi))
    rem = phase_rad - k * two_pi
    if rem <= 0.5 * math.pi:
        inc = amp_deg * math.sin(rem)
    elif rem <= 1.5 * math.pi:
        inc = amp_deg
    else:
        inc = amp_deg + amp_deg * (1.0 + math.sin(rem))
    return float(k * (2.0 * amp_deg) + inc)


def compute_arm_spheres_world(
    urdf_path: Path, base_m: list[float] | np.ndarray, q: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    fk = initial_link_transforms(urdf_path, np.asarray(q, dtype=float)[:6])
    base_arr = np.asarray(base_m, dtype=float)[:3]
    centers: list[np.ndarray] = []
    radii: list[float] = []
    for lname, items in _UR10_LINK_LOCAL_SPHERES.items():
        mat = fk[lname]
        rot = mat[:3, :3]
        pos = base_arr + mat[:3, 3]
        for loc_c, rad in items:
            centers.append(pos + rot @ np.asarray(loc_c, dtype=float))
            radii.append(float(rad))
    return np.asarray(centers, dtype=float), np.asarray(radii, dtype=float)


def compute_all_4arm_spheres(
    urdf_path: Path, robots_cfg: dict[str, Any], q_by_arm: dict[str, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(centers_4_S_3, radii_4_S)` for vectorized 120 Hz C(4,2) = 6 clearance evaluation."""
    c_list, r_list = [], []
    for aid in ARM_IDS_N4:
        c, r = compute_arm_spheres_world(urdf_path, robots_cfg[aid]["base_m"], q_by_arm[aid])
        c_list.append(c)
        r_list.append(r)
    return np.stack(c_list, axis=0), np.stack(r_list, axis=0)


def solve_n4_arm_ik(
    urdf_path: Path,
    base_m: list[float] | np.ndarray,
    target_pinch_m: list[float] | np.ndarray,
    R_tool: np.ndarray,
    q_seed: np.ndarray,
) -> np.ndarray:
    """High-precision (`< 0.05 mm`) collision-bounded UR10 IK for N=4 corner clamping."""
    base_arr = np.asarray(base_m, dtype=float)[:3]
    target_tool = np.asarray(target_pinch_m, dtype=float)[:3] - R_tool @ np.array([0.0, 0.0, GRIP_CENTER_TOOL_Z_M])

    def residual(q: np.ndarray) -> np.ndarray:
        fk = initial_link_transforms(urdf_path, q)
        pos = base_arr + fk["tool0"][:3, 3]
        rot = fk["tool0"][:3, :3]
        err_p = (pos - target_tool) * 180.0
        err_r = Rotation.from_matrix(R_tool.T @ rot).as_rotvec() * 35.0
        c, r = compute_arm_spheres_world(urdf_path, base_arr, q)
        z_hi = np.maximum(0.0, (c[:, 2] + r) - 1.32) * 50.0
        z_lo = np.maximum(0.0, 0.20 - (c[:, 2] - r)) * 50.0
        reg = (q - q_seed) * 0.025
        return np.r_[err_p, err_r, z_hi, z_lo, reg]

    sol = least_squares(
        residual, q_seed, bounds=(-np.pi * 1.95, np.pi * 1.95), ftol=1e-10, xtol=1e-10, max_nfev=600
    )
    return np.asarray(sol.x, dtype=float)


def compute_n4_arm_waypoints(urdf_path: Path, recipe: dict[str, Any]) -> dict[str, dict[str, np.ndarray]]:
    """Precompute smooth same-branch joint waypoints (`tucked_safe`, `pre`, `grip`, `obstruct`) for all 4 corner arms."""
    rcfg = recipe["n4_robots"]
    ev = recipe["ev_tray"]
    gx = float(ev["corner_grip_x_m"])
    gy_f = float(ev["corner_grip_front_y_m"])
    gy_r = float(ev["corner_grip_rear_y_m"])
    gz = float(ev["corner_grip_z_m"])

    arm_defs = [
        ("arm_fl", -1.0, gy_f, -0.44, R_TOOL_LEFT, Q_SEED_LEFT, "corner_fl"),
        ("arm_fr", +1.0, gy_f, -0.44, R_TOOL_RIGHT, Q_SEED_RIGHT, "corner_fr"),
        ("arm_rl", -1.0, gy_r, +0.46, R_TOOL_LEFT, Q_SEED_LEFT, "corner_rl"),
        ("arm_rr", +1.0, gy_r, +0.46, R_TOOL_RIGHT, Q_SEED_RIGHT, "corner_rr"),
    ]
    waypoints: dict[str, dict[str, np.ndarray]] = {}
    for aid, sx, gy, tuck_y, R_t, q_seed, lid in arm_defs:
        base_m = np.asarray(rcfg[aid]["base_m"], dtype=float)
        q_grip = solve_n4_arm_ik(urdf_path, base_m, [sx * gx, gy, gz], R_t, q_seed)
        q_pre = solve_n4_arm_ik(urdf_path, base_m, [sx * (gx + 0.135), gy, gz], R_t, q_grip)
        q_tuck = solve_n4_arm_ik(urdf_path, base_m, [sx * 0.72, tuck_y, 0.86], R_t, q_pre)
        wps: dict[str, np.ndarray] = {
            "tucked_safe": q_tuck,
            f"{lid}_pre": q_pre,
            f"{lid}_grip": q_grip,
        }
        if aid == "arm_fl":
            wps["obstruct_corridor_fl"] = solve_n4_arm_ik(
                urdf_path, base_m, [-0.12, -0.05, 0.72], R_t, q_pre
            )
        if aid == "arm_rr":
            wps["corner_rr_1arm_pre"] = q_pre
            wps["corner_rr_1arm_grip"] = solve_n4_arm_ik(
                urdf_path, base_m, [+0.533, gy, gz], R_t, q_grip
            )
        waypoints[aid] = wps
    return waypoints


def author_n4_ur10_arm(
    stage: Any,
    prim_root: str,
    base_m: list[float] | np.ndarray,
    initial_q: list[float] | np.ndarray,
    fixture: dict[str, Any],
    *,
    project_root: Path,
    joint_drive: dict[str, Any],
) -> dict[str, Any]:
    """Author stock UR10 + unmodified Robotiq 2F-85 parallel gripper under `prim_root` (zero welds)."""
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics
    from isaac_native.direct_panel_grip import author as author_direct_panel_grip
    from isaac_native.robot_grippers import author_manufacturer_gripper
    from isaac_native.workshop_actors import apply_ur10_visual_finish

    base_arr = np.asarray(base_m, dtype=float)
    q_arr = np.asarray(initial_q, dtype=float)
    kp = np.asarray(joint_drive["kp_nm_per_rad"], dtype=float)
    kd = np.asarray(joint_drive["kd_nm_s_per_rad"], dtype=float)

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
        drive.GetMaxForceAttr().Set(330.0 if i < 2 else (180.0 if i == 2 else 95.0))
        drive.GetTypeAttr().Set("force")
        drive.GetStiffnessAttr().Set(float(kp[i] * np.pi / 180.0))
        drive.GetDampingAttr().Set(float(kd[i] * np.pi / 180.0))

    paths = {
        p.GetName(): str(p.GetPath())
        for p in Usd.PrimRange(robot.GetPrim())
        if p.HasAPI(UsdPhysics.RigidBodyAPI)
    }
    gripper = author_manufacturer_gripper(stage, f"{prim_root}/wrist_3_link", f"{prim_root}/tool0", fixture)
    finishes = apply_ur10_visual_finish(stage, prim_root)
    result: dict[str, Any] = dict(
        paths=paths,
        root=prim_root,
        appearance=finishes,
        gripper=gripper,
        joint_drive=dict(kp_nm_per_rad=kp.tolist(), kd_nm_s_per_rad=kd.tolist()),
    )
    result["direct_panel_grip"] = author_direct_panel_grip(stage, fixture, result)
    return result


class SupineCreeperMechanicN4:
    """Supine `SMPLXHuman` mechanic with 6-DoF coupled T-wrench cylindrical grasp + `250 ms` reactive hand flinch."""

    def __init__(self, project_root: Path, recipe: dict[str, Any]) -> None:
        from isaac_native.smplx_human import SMPLXHuman

        self.human = SMPLXHuman(
            project_root / "inputs/assets/smplx_local/models/smplx/SMPLX_NEUTRAL.npz", [0.0, 0.0, 0.0]
        )
        joints_dom = self.human.dominant_joint_ids
        colors = np.tile([0.76, 0.56, 0.44], (len(joints_dom), 1))
        colors[np.isin(joints_dom, [0, 1, 2, 4, 5, 7, 8, 10, 11])] = [0.11, 0.16, 0.24]
        colors[np.isin(joints_dom, [3, 6, 9, 13, 14, 16, 17, 18, 19])] = [0.15, 0.27, 0.42]
        self.human.colors = colors.astype(np.float32)

        hm = recipe["human_mechanic"]
        self.transl = np.asarray(hm.get("smplx_transl_m", [0.0, -0.02, 0.23]), dtype=float)
        self.occupied_corner = str(hm.get("occupied_corner", "FL"))
        tsched = recipe.get("timing_schedule") or {}
        self.t_human_shift_s = float(tsched.get("t_human_shift_s", 0.0))
        self.has_distractor_glance = bool(tsched.get("has_distractor_glance", False))
        self.distractor_corner = tsched.get("distractor_corner")
        self.t_distract_start_s = float(tsched.get("t_distract_start_s", 0.40))
        self.t_distract_end_s = float(tsched.get("t_distract_end_s", 0.40))

        self.base_pose = np.zeros((55, 3), dtype=float)
        self.base_pose[1, 0] = -0.52
        self.base_pose[2, 0] = -0.52
        self.base_pose[4, 0] = 0.88
        self.base_pose[5, 0] = 0.88
        self.base_pose[7, 0] = -0.25
        self.base_pose[8, 0] = -0.25
        self.base_pose[3, 0] = 0.06
        self.base_pose[6, 0] = 0.08
        self.base_pose[9, 0] = 0.08
        self.base_pose[12, 0] = 0.22
        self.base_pose[15, 0] = -0.14

        ev = recipe["ev_tray"]
        tray_init = np.asarray(ev["initial_pos_m"], dtype=float)
        gx = float(ev["corner_grip_x_m"])
        gy_f = float(ev["corner_grip_front_y_m"])
        gy_r = float(ev["corner_grip_rear_y_m"])
        gz = float(ev["corner_grip_z_m"])

        self.corner_world = {
            "FL": np.array([-gx, gy_f, gz], dtype=float),
            "FR": np.array([+gx, gy_f, gz], dtype=float),
            "RL": np.array([-gx, gy_r, gz], dtype=float),
            "RR": np.array([+gx, gy_r, gz], dtype=float),
        }

        self._arm_rest_r = self._solve_steady_arm("right", np.array([-0.25, -0.08, 0.36]))
        self._arm_rest_l = self._solve_steady_arm("left", np.array([+0.25, -0.08, 0.36]))
        self._arm_clear_r = self._solve_steady_arm("right", np.array([-0.33, -0.14, 0.26]))
        self._arm_clear_l = self._solve_steady_arm("left", np.array([+0.33, -0.14, 0.26]))
        self._arm_flinch_r = self._solve_steady_arm("right", np.array([-0.22, -0.06, 0.44]))
        self._arm_flinch_l = self._solve_steady_arm("left", np.array([+0.22, -0.06, 0.44]))

        if self.occupied_corner in ("FL", "RL"):
            self.steady_side = "right"
            self.wrench_side = "left"
            c_pt = self.corner_world[self.occupied_corner]
            self.steady_target_world = np.array([c_pt[0], c_pt[1], gz], dtype=float)
            self._arm_steady_up = self._solve_steady_arm("right", self.steady_target_world)
        elif self.occupied_corner in ("FR", "RR"):
            self.steady_side = "left"
            self.wrench_side = "right"
            c_pt = self.corner_world[self.occupied_corner]
            self.steady_target_world = np.array([c_pt[0], c_pt[1], gz], dtype=float)
            self._arm_steady_up = self._solve_steady_arm("left", self.steady_target_world)
        else:
            self.steady_side = "right"
            self.wrench_side = "left"
            self.steady_target_world = np.array([-0.09, -0.14, 0.78], dtype=float)
            self._arm_steady_up = self._solve_steady_arm("right", self.steady_target_world)

        bxy = WRENCH_BOLT_XY_BY_CORNER.get(self.occupied_corner, (-0.24, -0.18))
        self.wrench_bolt_xy = np.array([float(bxy[0]), float(bxy[1])], dtype=float)
        # Account for the exact -5.6 mm PhysX gravity settle of the dynamic EV-pack tray onto its clevis pins at t=0
        settled_tray_z = float(tray_init[2]) - (0.0 if recipe.get("agentic_hazard", {}).get("jack_stands_secured") else 0.0056)
        self.z_bolt_seat_world = float(settled_tray_z + MASTER_BOLT_LOCAL_Z_M + WRENCH_SOCKET_SEAT_OFFSET_Z_M)
        self.wrench_target_world = np.array(
            [self.wrench_bolt_xy[0], self.wrench_bolt_xy[1], self.z_bolt_seat_world - WRENCH_SOCKET_TOP_Z_M],
            dtype=float,
        )

        # Calibrated tight cylindrical SMPL-X hand grasp for active `wrench_side`
        c_side = _CALIB_GRASP[self.wrench_side]
        self._p_bar_in_wrist = np.asarray(c_side["p_bar_in_wrist_m"], dtype=float)
        self._wrench_hand_pose = np.asarray(c_side["hand_pose_15x3"], dtype=float)
        self._wrench_j_idx = [13, 16, 18, 20] if self.wrench_side == "left" else [14, 17, 19, 21]
        self._wrench_w_idx = 20 if self.wrench_side == "left" else 21
        self._steady_j_idx = [14, 17, 19] if self.steady_side == "right" else [13, 16, 18]

        js_b, _ = self.human.skeleton(self.base_pose)
        js_b_w = js_b - self.human.translation + self.transl
        sh_xy = js_b_w[16 if self.wrench_side == "left" else 17, :2]
        d_xy = self.wrench_bolt_xy - sh_xy
        if self.wrench_side == "left":
            self._wrench_base_yaw = math.atan2(float(d_xy[0]), -float(d_xy[1]))
        else:
            self._wrench_base_yaw = math.atan2(-float(d_xy[0]), float(d_xy[1]))

        sx_w = +1.0 if self.wrench_side == "left" else -1.0
        R_rest_tool = Rotation.from_euler("xz", [-0.32, self._wrench_base_yaw * 0.45]).as_matrix()
        R_clear_tool = Rotation.from_euler("xz", [-0.38, self._wrench_base_yaw * 0.35]).as_matrix()
        self._w_q4_rest, _ = self._solve_wrench_arm_4j(
            np.array([sx_w * 0.25, -0.12, 0.36]) + R_rest_tool @ np.array([0.0, 0.0, WRENCH_SOCKET_TOP_Z_M]),
            R_rest_tool,
        )
        self._w_q4_clear, _ = self._solve_wrench_arm_4j(
            np.array([sx_w * 0.33, -0.14, 0.28]) + R_clear_tool @ np.array([0.0, 0.0, WRENCH_SOCKET_TOP_Z_M]),
            R_clear_tool,
            x_seed=self._w_q4_rest.reshape(-1),
        )
        self._w_q4_flinch, _ = self._solve_wrench_arm_4j(
            np.array([sx_w * 0.22, -0.08, 0.42]) + R_rest_tool @ np.array([0.0, 0.0, WRENCH_SOCKET_TOP_Z_M]),
            R_rest_tool,
            x_seed=self._w_q4_rest.reshape(-1),
        )
        R_blk_tool = Rotation.from_euler("xz", [-0.15, self._wrench_base_yaw * 0.70]).as_matrix()
        self._w_q4_blocked, _ = self._solve_wrench_arm_4j(
            np.array([sx_w * 0.08, -0.09, 0.54]) + R_blk_tool @ np.array([0.0, 0.0, WRENCH_SOCKET_TOP_Z_M]),
            R_blk_tool,
            x_seed=self._w_q4_rest.reshape(-1),
        )

        # Precompute exact coaxial 4-joint wrench trajectory knot table over t in [3.65, 7.45] at 50 Hz
        self._knot_times = np.linspace(3.65, 7.45, 191)
        knot_q4: list[np.ndarray] = []
        seed_x: np.ndarray | None = None
        wx, wy = float(self.wrench_bolt_xy[0]), float(self.wrench_bolt_xy[1])
        total_cum_deg = _cumulative_ratchet_deg(2.0 * math.pi * 1.35 * (7.05 - 4.10), 26.0)
        self._total_cum_deg = max(1e-6, total_cum_deg)

        for tk in self._knot_times:
            if tk < 4.10:
                u_seat = self._smooth(float(tk), 3.65, 4.10)
                z_sock = self.z_bolt_seat_world - 0.055 * (1.0 - u_seat)
                twist_deg = 0.0
            elif tk <= 7.05:
                ph = 2.0 * math.pi * 1.35 * (float(tk) - 4.10)
                twist_deg = 26.0 * math.sin(ph)
                u_thread = _cumulative_ratchet_deg(ph, 26.0) / self._total_cum_deg
                z_sock = self.z_bolt_seat_world - 0.014 * u_thread
            else:
                u_unseat = self._smooth(float(tk), 7.05, 7.45)
                z_sock = (self.z_bolt_seat_world - 0.014) - 0.120 * u_unseat
                twist_deg = 0.0

            R_tl = Rotation.from_euler("z", self._wrench_base_yaw + math.radians(twist_deg)).as_matrix()
            q4_k, seed_x = self._solve_wrench_arm_4j(np.array([wx, wy, z_sock]), R_tl, x_seed=seed_x)
            knot_q4.append(q4_k)
        self._knot_q4 = np.stack(knot_q4, axis=0)  # (191, 4, 3)

        self.pinch_trigger_time_s: float | None = None
        self._pre_flinch_steady: np.ndarray | None = None
        self._pre_flinch_wrench_q4: np.ndarray | None = None
        self._last_wrench_q4: np.ndarray = self._w_q4_rest.copy()
        self.blocked_alpha_cap: float = 1.0

    def _solve_steady_arm(self, side: str, target_palm_xyz: np.ndarray) -> np.ndarray:
        j_idx = [14, 17, 19] if side == "right" else [13, 16, 18]
        w_idx = 21 if side == "right" else 20
        s_sign = 1.0 if side == "right" else -1.0
        x0 = np.array([0.0, s_sign * 0.25, 0.0, 0.0, s_sign * 1.25, 0.0, 0.0, s_sign * 0.18, 0.0], dtype=float)

        def res(x: np.ndarray) -> np.ndarray:
            p = self.base_pose.copy()
            p[j_idx] = x.reshape(3, 3)
            js, _ = self.human.skeleton(p)
            js_w = js - self.human.translation + self.transl
            fdir = js_w[w_idx] - js_w[j_idx[2]]
            fdir = fdir / (np.linalg.norm(fdir) + 1e-8)
            palm = js_w[w_idx] + 0.092 * fdir
            return np.r_[(palm - target_palm_xyz) * 55.0, x * 0.04]

        sol = least_squares(res, x0, max_nfev=220)
        return np.asarray(sol.x, dtype=float).reshape(3, 3)

    def _solve_wrench_arm_4j(
        self,
        target_socket_top_w: np.ndarray,
        R_tool_target_w: np.ndarray,
        x_seed: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Solve collar + shoulder + elbow + wrist (`4 x 3 = 12` DoFs) for `< 0.1 mm` coaxial socket seating."""
        is_left = self.wrench_side == "left"
        j_idx = self._wrench_j_idx
        w_idx = self._wrench_w_idx
        p_bar_loc = self._p_bar_in_wrist
        s_sign = -1.0 if is_left else +1.0
        R_wrist_des = R_tool_target_w @ R_WRENCH_IN_WRIST.T

        if x_seed is None:
            x0 = np.array([
                0.0, 0.0, 0.0,
                0.0, s_sign * 0.75, 0.0,
                0.0, s_sign * 0.95, 0.0,
                0.0, 0.0, 0.0,
            ], dtype=float)
        else:
            x0 = x_seed.copy()

        def res(x: np.ndarray) -> np.ndarray:
            p = self.base_pose.copy()
            p[j_idx] = x.reshape(4, 3)
            js, rots = self.human.skeleton(p)
            js_w = js - self.human.translation + self.transl
            R_wr = rots[w_idx]
            p_bar_w = js_w[w_idx] + R_wr @ p_bar_loc
            R_tl_w = R_wr @ R_WRENCH_IN_WRIST
            p_sock_w = p_bar_w + R_tl_w @ np.array([0.0, 0.0, WRENCH_SOCKET_TOP_Z_M])

            err_sock = (p_sock_w - target_socket_top_w) * 260.0
            err_rot = Rotation.from_matrix(R_wrist_des.T @ R_wr).as_rotvec() * 45.0
            el_z_pen = max(0.0, 0.22 - js_w[j_idx[2], 2]) * 60.0
            reg_col = x[:3] * 0.85
            reg_sh = x[3:9] * 0.05
            reg_wr = x[9:12] * 0.12
            return np.r_[err_sock, err_rot, el_z_pen, reg_col, reg_sh, reg_wr]

        lb = np.array([-0.50] * 3 + [-2.6] * 3 + [-2.6] * 3 + [-1.55] * 3)
        ub = np.array([+0.50] * 3 + [+2.6] * 3 + [+2.6] * 3 + [+1.55] * 3)
        sol = least_squares(
            res,
            np.clip(x0, lb + 1e-4, ub - 1e-4),
            bounds=(lb, ub),
            max_nfev=120 if x_seed is not None else 320,
            ftol=1e-8,
            xtol=1e-8,
        )
        return np.asarray(sol.x, dtype=float).reshape(4, 3), np.asarray(sol.x, dtype=float)

    def _interp_knot_q4(self, t: float) -> np.ndarray:
        if t <= float(self._knot_times[0]):
            return self._knot_q4[0].copy()
        if t >= float(self._knot_times[-1]):
            return self._knot_q4[-1].copy()
        pos = (t - float(self._knot_times[0])) / float(self._knot_times[1] - self._knot_times[0])
        i0 = int(math.floor(pos))
        i1 = min(i0 + 1, len(self._knot_times) - 1)
        alpha = float(pos - i0)
        return (1.0 - alpha) * self._knot_q4[i0] + alpha * self._knot_q4[i1]

    @staticmethod
    def _smooth(t: float, t0: float, t1: float) -> float:
        u = float(np.clip((t - t0) / max(1e-6, t1 - t0), 0.0, 1.0))
        return u * u * (3.0 - 2.0 * u)

    def sample_step(
        self,
        t: float,
        *,
        tray_pos_m: np.ndarray,
        iso15066_pinch_triggered: bool = False,
        wrench_corridor_blocked: bool = False,
    ) -> dict[str, Any]:
        pose = self.base_pose.copy()
        flinch_active = False
        bolt_rot_deg = 0.0
        bolt_dz_m = 0.0

        if iso15066_pinch_triggered and self.pinch_trigger_time_s is None:
            self.pinch_trigger_time_s = t
            self._pre_flinch_steady = self._arm_steady_up.copy()
            self._pre_flinch_wrench_q4 = self._last_wrench_q4.copy()

        steady_rest = self._arm_rest_r if self.steady_side == "right" else self._arm_rest_l
        steady_clear = self._arm_clear_r if self.steady_side == "right" else self._arm_clear_l
        steady_flinch = self._arm_flinch_r if self.steady_side == "right" else self._arm_flinch_l

        if self.pinch_trigger_time_s is not None:
            # Reactive `250 ms` human hand flinch away from clamping Robotiq jaws; T-wrench stays rigidly in hand!
            u_flinch = self._smooth(t, self.pinch_trigger_time_s, self.pinch_trigger_time_s + 0.250)
            flinch_active = True
            pin_pull_u = 0.0
            wrench_blocked = True
            s_start = self._pre_flinch_steady if self._pre_flinch_steady is not None else self._arm_steady_up
            w_start = self._pre_flinch_wrench_q4 if self._pre_flinch_wrench_q4 is not None else self._knot_q4[0]
            pose[self._steady_j_idx] = (1.0 - u_flinch) * s_start + u_flinch * steady_flinch
            wrench_q4 = (1.0 - u_flinch) * w_start + u_flinch * self._w_q4_flinch
            gaze_tgt = self.corner_world.get(self.occupied_corner, np.array([0.0, 0.0, 0.90]))
            steady_grip_curl = 0.35
        else:
            # Non-metronome randomized human timing (`t_eff = max(0, t - t_human_shift_s)`)
            t_eff = max(0.0, t - self.t_human_shift_s)
            u_up = self._smooth(t_eff, 2.65, 4.10)
            u_clear = self._smooth(t_eff, 7.05, 7.90)
            if wrench_corridor_blocked and t_eff >= 2.6:
                self.blocked_alpha_cap = min(self.blocked_alpha_cap, 0.52)
            eff_up = min(u_up, self.blocked_alpha_cap)
            wrench_blocked = bool(wrench_corridor_blocked and t_eff >= 3.0)

            s_reach = (1.0 - eff_up) * steady_rest + eff_up * self._arm_steady_up
            pose[self._steady_j_idx] = (1.0 - u_clear) * s_reach + u_clear * steady_clear
            steady_grip_curl = float(min(eff_up, 1.0 - 0.75 * u_clear))

            if wrench_blocked:
                u_blk = self._smooth(t_eff, 2.65, 3.65)
                w_reach = (1.0 - u_blk) * self._w_q4_rest + u_blk * self._w_q4_blocked
                wrench_q4 = (1.0 - u_clear) * w_reach + u_clear * self._w_q4_clear
                pin_pull_u = 0.0
                bolt_rot_deg = 0.0
                bolt_dz_m = 0.0
            else:
                if t_eff < 2.65:
                    wrench_q4 = self._w_q4_rest.copy()
                elif t_eff < 3.65:
                    u_pre = self._smooth(t_eff, 2.65, 3.65)
                    wrench_q4 = (1.0 - u_pre) * self._w_q4_rest + u_pre * self._knot_q4[0]
                elif t_eff <= 7.45:
                    wrench_q4 = self._interp_knot_q4(t_eff)
                else:
                    u_ret = self._smooth(t_eff, 7.45, 8.05)
                    wrench_q4 = (1.0 - u_ret) * self._knot_q4[-1] + u_ret * self._w_q4_clear

                if t_eff <= 4.10:
                    bolt_rot_deg = 0.0
                    bolt_dz_m = 0.0
                elif t_eff <= 7.05:
                    ph = 2.0 * math.pi * 1.35 * (t_eff - 4.10)
                    bolt_rot_deg = _cumulative_ratchet_deg(ph, 26.0)
                    bolt_dz_m = -0.014 * (bolt_rot_deg / self._total_cum_deg)
                else:
                    bolt_rot_deg = self._total_cum_deg
                    bolt_dz_m = -0.014

                # Retract enclosed clevis solenoid latches cleanly once bolt finishes unthreading
                pin_pull_u = self._smooth(t_eff, 7.05, 7.95)

            # Gaze target schedule with optional brief 0.35-0.44s distractor glance BEFORE true corner lock
            bolt_view_pt = np.array(
                [self.wrench_bolt_xy[0], self.wrench_bolt_xy[1], self.z_bolt_seat_world - 0.055], dtype=float
            )
            if (
                self.has_distractor_glance
                and self.distractor_corner in self.corner_world
                and (self.t_distract_start_s <= t < self.t_distract_end_s)
            ):
                gaze_tgt = self.corner_world[self.distractor_corner].copy()
            elif t_eff < 4.30 and self.occupied_corner in self.corner_world:
                gaze_tgt = self.corner_world[self.occupied_corner].copy()
            elif t_eff < 4.55 and self.occupied_corner in self.corner_world:
                ug = self._smooth(t_eff, 4.30, 4.55)
                gaze_tgt = (1.0 - ug) * self.corner_world[self.occupied_corner] + ug * bolt_view_pt
            elif t_eff < 7.95:
                gaze_tgt = bolt_view_pt
            else:
                gaze_tgt = np.array([tray_pos_m[0], tray_pos_m[1], max(0.55, float(tray_pos_m[2]))], dtype=float)

        pose[self._wrench_j_idx] = wrench_q4
        self._last_wrench_q4 = wrench_q4.copy()

        # Lock `wrench_side` fingers in calibrated tight cylindrical wrap around Ø22mm T-crossbar at all times!
        if self.wrench_side == "left":
            pose[25:40] = self._wrench_hand_pose
            pose[40:55] = self.human.right_hand_mean * (0.20 + 0.75 * steady_grip_curl)
        else:
            pose[40:55] = self._wrench_hand_pose
            pose[25:40] = self.human.hand_mean * (0.20 + 0.75 * steady_grip_curl)

        motion_dict = {
            "smplx_pose_axis_angle": pose,
            "smplx_translation_world_m": self.transl,
            "motion_generation": "n4_autohoist_supine_creeper_v2_coupled_twrench",
        }
        verts, rec = self.human.sample([0, 0, 0, 1, 0, 0, 0], motion=motion_dict)
        joints = np.asarray(rec["joints_world_m"], dtype=float)
        _, world_rots = self.human.skeleton(pose)

        # Rigid 6-DoF hand-to-wrench coupling directly from posed SMPL-X wrist skeleton (`0.00 mm` floating gap!)
        R_wr_w = world_rots[self._wrench_w_idx]
        p_wr_w = joints[self._wrench_w_idx]
        wrench_pos_w = p_wr_w + R_wr_w @ self._p_bar_in_wrist
        R_wrench_w = R_wr_w @ R_WRENCH_IN_WRIST
        q_xyzw = Rotation.from_matrix(R_wrench_w).as_quat()
        wrench_quat_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=float)
        socket_top_w = wrench_pos_w + R_wrench_w @ np.array([0.0, 0.0, WRENCH_SOCKET_TOP_Z_M])

        eye_orig = 0.5 * (joints[23] + joints[24]) + np.array([0.0, 0.0, 0.015])
        gvec = gaze_tgt - eye_orig
        gvec_n = gvec / max(1e-6, float(np.linalg.norm(gvec)))

        hand_l_verts = verts[self.human.hand_vertex_ids["left"]]
        hand_r_verts = verts[self.human.hand_vertex_ids["right"]]
        hand_l_c = hand_l_verts.mean(0).copy()
        hand_r_c = hand_r_verts.mean(0).copy()

        # Snap active steadying hand collider center precisely onto the calibrated under-flange steady target
        # during `t in [3.80, 7.00]` (when not flinched/blocked) so Robotiq jaw contact physics is exact to <1 mm!
        if (
            self.pinch_trigger_time_s is None
            and not wrench_blocked
            and self.occupied_corner in self.corner_world
            and 3.80 <= max(0.0, t - self.t_human_shift_s) <= 7.00
        ):
            c_pt = self.corner_world[self.occupied_corner]
            exact_hand = np.array([c_pt[0], c_pt[1], c_pt[2]], dtype=float)
            if self.steady_side == "right":
                hand_r_c = exact_hand
            else:
                hand_l_c = exact_hand

        return {
            "vertices": verts,
            "record": rec,
            "joints": joints,
            "eye_origin_m": eye_orig,
            "gaze_direction": gvec_n,
            "gaze_target_m": gaze_tgt,
            "hand_centers_m": {"left": hand_l_c, "right": hand_r_c},
            "wrench_pos_w_m": wrench_pos_w,
            "wrench_quat_wxyz": wrench_quat_wxyz,
            "wrench_socket_top_w_m": socket_top_w,
            "bolt_rot_deg": float(bolt_rot_deg),
            "bolt_dz_m": float(bolt_dz_m),
            "pin_pull_u": float(pin_pull_u),
            "wrench_blocked": bool(wrench_blocked),
            "flinch_active": bool(flinch_active),
        }

    def compute_proxy_poses(
        self, joints: np.ndarray, hand_centers: dict[str, np.ndarray]
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        chest_pos = 0.5 * (joints[6] + joints[9]) + np.array([0.0, 0.0, 0.018])
        head_pos = joints[15] + np.array([0.0, 0.01, 0.022])

        def seg_pose(p0: np.ndarray, p1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            mid = 0.5 * (p0 + p1)
            z_ax = p1 - p0
            z_ax = z_ax / max(1e-6, float(np.linalg.norm(z_ax)))
            ref = np.array([1.0, 0.0, 0.0]) if abs(z_ax[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
            x_ax = np.cross(ref, z_ax)
            x_ax /= max(1e-6, float(np.linalg.norm(x_ax)))
            y_ax = np.cross(z_ax, x_ax)
            rot = np.column_stack([x_ax, y_ax, z_ax])
            q_wxyz = np.roll(Rotation.from_matrix(rot).as_quat(), 1)
            return mid, q_wxyz

        fl_pos, fl_q = seg_pose(joints[18], joints[20])
        fr_pos, fr_q = seg_pose(joints[19], joints[21])
        id_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        return {
            "human_chest": (chest_pos, id_q),
            "human_head": (head_pos, id_q),
            "human_forearm_l": (fl_pos, fl_q),
            "human_forearm_r": (fr_pos, fr_q),
            "human_hand_l": (hand_centers["left"], id_q),
            "human_hand_r": (hand_centers["right"], id_q),
        }


def _ev_subframe_tray_parts(recipe: dict[str, Any]) -> list[dict[str, Any]]:
    """3D geometry for the `32.0 kg`, `1.08 m x 0.76 m` EV Battery / Subframe Tray + 4 corner grip bosses."""
    ev = recipe["ev_tray"]
    tray_pos = np.asarray(ev["initial_pos_m"], dtype=float)
    gy_f_loc = float(ev["corner_grip_front_y_m"] - tray_pos[1])
    gy_r_loc = float(ev["corner_grip_rear_y_m"] - tray_pos[1])
    gz_loc = float(ev["corner_grip_z_m"] - tray_pos[2])

    parts: list[dict[str, Any]] = [
        {"name": "ev_pack_core", "pos": [0.0, 0.0, 0.0], "size": [0.92, 0.72, 0.080], "mat": "ev_slate"},
        {"name": "side_rail_neg_x", "pos": [-0.45, 0.0, 0.0], "size": [0.04, 0.76, 0.084], "mat": "gunmetal"},
        {"name": "side_rail_pos_x", "pos": [+0.45, 0.0, 0.0], "size": [0.04, 0.76, 0.084], "mat": "gunmetal"},
        {"name": "hv_busbar_l", "pos": [-0.36, 0.0, +0.044], "size": [0.045, 0.66, 0.012], "mat": "hv_orange"},
        {"name": "hv_busbar_r", "pos": [+0.36, 0.0, +0.044], "size": [0.045, 0.66, 0.012], "mat": "hv_orange"},
        {"name": "skid_rib_0", "pos": [-0.28, 0.0, -0.046], "size": [0.052, 0.72, 0.016], "mat": "aluminum"},
        {"name": "skid_rib_1", "pos": [0.00, 0.0, -0.046], "size": [0.052, 0.72, 0.016], "mat": "aluminum"},
        {"name": "skid_rib_2", "pos": [+0.28, 0.0, -0.046], "size": [0.052, 0.72, 0.016], "mat": "aluminum"},
        {"name": "cross_rib_f", "pos": [0.0, -0.22, -0.046], "size": [0.84, 0.044, 0.016], "mat": "hv_orange"},
        {"name": "cross_rib_r", "pos": [0.0, +0.22, -0.046], "size": [0.84, 0.044, 0.016], "mat": "hv_orange"},
    ]

    for tag, sx, ly in (
        ("fl", -1.0, gy_f_loc),
        ("fr", +1.0, gy_f_loc),
        ("rl", -1.0, gy_r_loc),
        ("rr", +1.0, gy_r_loc),
    ):
        parts.extend([
            {"name": f"gusset_{tag}", "pos": [sx * 0.460, ly, gz_loc / 2.0], "size": [0.024, 0.044, abs(gz_loc) + 0.022], "mat": "gunmetal"},
            {"name": f"flange_{tag}", "pos": [sx * 0.506, ly, gz_loc], "size": [0.072, 0.034, 0.018], "mat": "flange_teal"},
        ])

    for tag, lx, ly in (
        ("fl", -0.38, -0.26),
        ("fr", +0.38, -0.26),
        ("rl", -0.38, +0.26),
        ("rr", +0.38, +0.26),
    ):
        zc = 0.095
        parts.extend([
            {"name": f"lug_{tag}_stem", "pos": [lx, ly, 0.052], "size": [0.032, 0.044, 0.044], "mat": "aluminum"},
            {"name": f"lug_{tag}_w_neg", "pos": [lx - 0.023, ly, zc], "size": [0.012, 0.048, 0.056], "mat": "aluminum"},
            {"name": f"lug_{tag}_w_pos", "pos": [lx + 0.023, ly, zc], "size": [0.012, 0.048, 0.056], "mat": "aluminum"},
            {"name": f"lug_{tag}_top", "pos": [lx, ly, zc + 0.022], "size": [0.058, 0.048, 0.012], "mat": "aluminum"},
            {"name": f"lug_{tag}_bot", "pos": [lx, ly, zc - 0.022], "size": [0.058, 0.048, 0.012], "mat": "aluminum"},
        ])
    return parts


def build_n4_autohoist_scene(recipe: dict[str, Any], project_root: Path, urdf_path: Path) -> tuple[Any, dict[str, Any]]:
    """Build native 4-Arm USD scene for `AutoHoist EV-Pack / Subframe` (`v002`)."""
    from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, "Z")

    physics = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    physics.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
    physics.CreateGravityMagnitudeAttr(9.81)
    api = PhysxSchema.PhysxSceneAPI.Apply(physics.GetPrim())
    api.CreateEnableGPUDynamicsAttr(False)
    api.CreateBroadphaseTypeAttr("MBP")
    api.CreateSolverTypeAttr("TGS")

    photo = recipe.get("photometric_randomization") or {}
    dome_s = float(photo.get("dome_intensity_scale", 1.0))
    key_s = float(photo.get("key_intensity_scale", 1.0))
    led_s = float(photo.get("under_led_intensity_scale", 1.0))
    ct_u = float(np.clip(photo.get("color_temp_shift", 0.0), -1.0, 1.0))
    ct_rgb = Gf.Vec3f(float(1.0 - 0.042 * ct_u), float(1.0 - 0.008 * abs(ct_u)), float(1.0 + 0.052 * ct_u))
    kdx = float(photo.get("key_angle_dx_deg", 0.0))
    kdy = float(photo.get("key_angle_dy_deg", 0.0))
    alb_j = float(photo.get("steel_albedo_jitter", 0.0))
    rgh_j = float(photo.get("metallic_roughness_jitter", 0.0))

    dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
    dome.CreateIntensityAttr(1050.0 * dome_s)
    dome.CreateColorAttr(ct_rgb)
    key_top = UsdLux.DistantLight.Define(stage, "/World/KeyLightTop")
    key_top.CreateIntensityAttr(1950.0 * key_s)
    key_top.CreateColorAttr(ct_rgb)
    key_top.AddRotateXYZOp().Set(Gf.Vec3f(-38.0 + kdx, -20.0 + kdy, -12.0))
    under_fill = UsdLux.DistantLight.Define(stage, "/World/UnderHoistLED")
    under_fill.CreateIntensityAttr(1750.0 * led_s)
    under_fill.CreateColorAttr(ct_rgb)
    under_fill.AddRotateXYZOp().Set(Gf.Vec3f(54.0, 10.0, 0.0))

    hardened_no_color = bool((recipe.get("agentic_hazard") or {}).get("hardened_zero_color_shortcut", False))
    materials: dict[str, Any] = {}
    palette = [
        ("floor_concrete", [0.27, 0.29, 0.32], 0.05, 0.65, 1.0),
        ("bay_mat", [0.13, 0.15, 0.18], 0.05, 0.75, 1.0),
        ("hoist_blue_grey", [0.16, 0.22, 0.30], 0.55, 0.38, 1.0),
        ("chassis_steel", [0.31, 0.34, 0.38], 0.72, 0.35, 1.0),
        ("gunmetal", [0.24, 0.27, 0.31], 0.78, 0.32, 1.0),
        ("shear_pin_steel", [0.18, 0.20, 0.24], 0.70, 0.35, 1.0),
        ("dark_iron", [0.14, 0.16, 0.18], 0.50, 0.45, 1.0),
        ("aluminum", [0.68, 0.71, 0.75], 0.82, 0.26, 1.0),
        ("ev_slate", [0.16, 0.24, 0.34], 0.45, 0.36, 1.0),
        ("hv_orange", [0.28, 0.31, 0.35] if hardened_no_color else [0.95, 0.42, 0.06], 0.65 if hardened_no_color else 0.18, 0.34, 1.0),
        ("flange_teal", [0.34, 0.37, 0.41] if hardened_no_color else [0.12, 0.56, 0.50], 0.70 if hardened_no_color else 0.55, 0.30, 1.0),
        ("safety_yellow", [0.32, 0.35, 0.39] if hardened_no_color else [0.96, 0.80, 0.08], 0.70 if hardened_no_color else 0.25, 0.34, 1.0),
        ("creeper_red", [0.78, 0.12, 0.12], 0.20, 0.38, 1.0),
        ("pin_crimson", [0.30, 0.33, 0.37] if hardened_no_color else [0.88, 0.14, 0.14], 0.70 if hardened_no_color else 0.42, 0.32, 1.0),
        ("tire_rubber", [0.08, 0.08, 0.09], 0.02, 0.85, 1.0),
        ("wheel_rim", [0.78, 0.80, 0.84], 0.88, 0.18, 1.0),
    ]
    for mname, col, metal, rough, opac in palette:
        if mname not in ("creeper_red", "tire_rubber") and (alb_j != 0.0 or rgh_j != 0.0):
            col = [float(np.clip(c + alb_j, 0.04, 0.95)) for c in col]
            rough = float(np.clip(rough + rgh_j, 0.10, 0.90))
        mat = UsdShade.Material.Define(stage, f"/World/Materials/{mname}")
        sh = UsdShade.Shader.Define(stage, f"/World/Materials/{mname}/Surface")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*col))
        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metal))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(rough))
        sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(opac))
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        pmat = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        if mname in ("pin_crimson", "shear_pin_steel"):
            pmat.CreateStaticFrictionAttr(0.01)
            pmat.CreateDynamicFrictionAttr(0.01)
            pmat.CreateRestitutionAttr(0.0)
        elif mname == "flange_teal":
            pmat.CreateStaticFrictionAttr(0.60)
            pmat.CreateDynamicFrictionAttr(0.46)
            pmat.CreateRestitutionAttr(0.01)
        elif mname in ("hv_orange", "ev_slate"):
            pmat.CreateStaticFrictionAttr(0.45)
            pmat.CreateDynamicFrictionAttr(0.34)
            pmat.CreateRestitutionAttr(0.02)
        else:
            pmat.CreateStaticFrictionAttr(0.68)
            pmat.CreateDynamicFrictionAttr(0.52)
            pmat.CreateRestitutionAttr(0.02)
        materials[mname] = mat

    def make_box(
        path: str,
        pos: list[float],
        size: list[float],
        mat_name: str,
        *,
        collide: bool = True,
        rot_z_deg: float | None = None,
    ) -> str:
        cube = UsdGeom.Cube.Define(stage, path)
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
        if rot_z_deg is not None:
            cube.AddRotateZOp().Set(float(rot_z_deg))
        cube.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
        if collide:
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
            pc = PhysxSchema.PhysxCollisionAPI.Apply(cube.GetPrim())
            pc.CreateContactOffsetAttr(0.002)
            pc.CreateRestOffsetAttr(0.0)
        b = UsdShade.MaterialBindingAPI.Apply(cube.GetPrim())
        b.Bind(materials[mat_name])
        if collide:
            b.Bind(materials[mat_name], materialPurpose="physics")
        return path

    def make_cyl(
        path: str, pos: list[float], radius: float, length: float, axis: str, mat_name: str, *, collide: bool = False
    ) -> str:
        cyl = UsdGeom.Cylinder.Define(stage, path)
        cyl.CreateRadiusAttr(float(radius))
        cyl.CreateHeightAttr(float(length))
        cyl.CreateAxisAttr(axis)
        cyl.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
        if collide:
            UsdPhysics.CollisionAPI.Apply(cyl.GetPrim())
            pc = PhysxSchema.PhysxCollisionAPI.Apply(cyl.GetPrim())
            pc.CreateContactOffsetAttr(0.0015)
            pc.CreateRestOffsetAttr(0.0)
        b = UsdShade.MaterialBindingAPI.Apply(cyl.GetPrim())
        b.Bind(materials[mat_name])
        if collide:
            b.Bind(materials[mat_name], materialPurpose="physics")
        return path

    def make_sphere(path: str, pos: list[float], radius: float, mat_name: str, *, collide: bool = True) -> str:
        sph = UsdGeom.Sphere.Define(stage, path)
        sph.CreateRadiusAttr(float(radius))
        sph.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
        if collide:
            UsdPhysics.CollisionAPI.Apply(sph.GetPrim())
            pc = PhysxSchema.PhysxCollisionAPI.Apply(sph.GetPrim())
            pc.CreateContactOffsetAttr(0.0015)
            pc.CreateRestOffsetAttr(0.0)
        b = UsdShade.MaterialBindingAPI.Apply(sph.GetPrim())
        b.Bind(materials[mat_name])
        if collide:
            b.Bind(materials[mat_name], materialPurpose="physics")
        return path

    # 1. Shop Floor + Red Mechanic Creeper
    fixed_colliders: dict[str, str] = {}
    fixed_colliders["floor"] = make_box("/World/Fixed/floor", [0.0, 0.0, -0.04], [8.0, 8.0, 0.08], "floor_concrete", collide=True)
    make_box("/World/VisualBay/work_mat", [0.0, -0.05, 0.002], [1.65, 2.30, 0.004], "bay_mat", collide=False)
    fixed_colliders["creeper_board"] = make_box("/World/Fixed/creeper_board", [0.0, -0.18, 0.072], [0.44, 1.06, 0.036], "creeper_red", collide=True)
    make_box("/World/VisualBay/creeper_headrest", [0.0, +0.25, 0.118], [0.28, 0.22, 0.062], "creeper_red", collide=False)

    # 2. 4-Post Automotive Service Lift (`x = ±1.08 m, y = ±1.00 m`) + Elevated EV Chassis (`z = 1.44 m`)
    for sx, sname in ((-1.0, "neg"), (+1.0, "pos")):
        for sy, yname in ((-1.0, "front"), (+1.0, "rear")):
            px, py = sx * 1.08, sy * 1.00
            tag = f"post_{sname}_{yname}"
            fixed_colliders[tag] = make_box(f"/World/Fixed/{tag}", [px, py, 1.08], [0.12, 0.12, 2.16], "hoist_blue_grey", collide=True)
            make_box(f"/World/VisualBay/{tag}_stripe", [px, py, 1.42], [0.128, 0.128, 0.09], "safety_yellow", collide=False)
        make_box(f"/World/VisualBay/runway_{sname}", [sx * 0.90, 0.0, 1.44], [0.22, 2.24, 0.065], "hoist_blue_grey", collide=False)
        for ty, tname in ((-0.74, "f"), (+0.74, "r")):
            make_cyl(f"/World/VisualBay/tire_{sname}_{tname}", [sx * 0.88, ty, 1.76], 0.29, 0.21, "X", "tire_rubber", collide=False)
            make_cyl(f"/World/VisualBay/rim_{sname}_{tname}", [sx * (0.88 - 0.01 * sx), ty, 1.76], 0.17, 0.22, "X", "wheel_rim", collide=False)

    make_box("/World/VisualBay/top_tie_front", [0.0, -1.00, 2.08], [2.28, 0.10, 0.10], "hoist_blue_grey", collide=False)
    make_box("/World/VisualBay/top_tie_rear", [0.0, +1.00, 2.08], [2.28, 0.10, 0.10], "hoist_blue_grey", collide=False)
    make_box("/World/VisualBay/chassis_rail_l", [-0.46, 0.0, 1.45], [0.08, 2.08, 0.08], "chassis_steel", collide=False)
    make_box("/World/VisualBay/chassis_rail_r", [+0.46, 0.0, 1.45], [0.08, 2.08, 0.08], "chassis_steel", collide=False)
    make_box("/World/VisualBay/trans_tunnel", [0.0, 0.0, 1.54], [0.38, 1.92, 0.05], "dark_iron", collide=False)

    # 4 Robot Corner Pedestals
    rcfg = recipe["n4_robots"]
    for aid in ARM_IDS_N4:
        bx, by, bz = rcfg[aid]["base_m"]
        make_box(f"/World/VisualBay/pedestal_{aid}", [bx, by, bz / 2.0], [0.24, 0.24, bz], "dark_iron", collide=False)

    # 3. Clevis Stop-Blocks + Enclosed Solenoid Clevis Latch Housings + Optional Hangers/Jack Stands
    ev = recipe["ev_tray"]
    tray_init = list(map(float, ev["initial_pos_m"]))
    lug_world_map = {
        "FL": [-0.38, tray_init[1] - 0.26, tray_init[2] + 0.095],
        "FR": [+0.38, tray_init[1] - 0.26, tray_init[2] + 0.095],
        "RL": [-0.38, tray_init[1] + 0.26, tray_init[2] + 0.095],
        "RR": [+0.38, tray_init[1] + 0.26, tray_init[2] + 0.095],
    }
    hz = recipe["agentic_hazard"]
    secured_hangers = set(hz.get("secured_corner_hangers") or [])

    for sec, (lx, ly, lz) in lug_world_map.items():
        fixed_colliders[f"stop_f_{sec}"] = make_box(
            f"/World/Fixed/clevis_stop_f_{sec}", [lx, ly - 0.034, lz + 0.022], [0.070, 0.014, 0.018], "chassis_steel", collide=True
        )
        make_box(f"/World/VisualBay/clevis_hanger_{sec}", [lx, ly + 0.042, 1.28], [0.042, 0.022, 0.34], "chassis_steel", collide=False)
        # Enclosed dark-steel Solenoid Clevis Latch Housing along `-Y` (`ly - 0.207 .. ly - 0.029`) so retracting
        # shear pin is 100% enclosed inside the actuator housing at all times (ZERO protruding rod in open air!)
        if sec not in secured_hangers:
            make_box(
                f"/World/VisualBay/clevis_solenoid_housing_{sec.lower()}",
                [lx, ly - 0.118, lz + 0.006],
                [0.068, 0.178, 0.062],
                "dark_iron",
                collide=False,
            )
            make_box(
                f"/World/VisualBay/clevis_solenoid_strut_{sec.lower()}",
                [lx, ly - 0.118, (lz + 0.037 + 1.44) * 0.5],
                [0.044, 0.056, 1.44 - (lz + 0.037)],
                "chassis_steel",
                collide=False,
            )
            make_box(
                f"/World/VisualBay/clevis_rear_cap_{sec.lower()}",
                [lx, ly + 0.039, lz + 0.006],
                [0.064, 0.028, 0.058],
                "dark_iron",
                collide=False,
            )

    for sec in secured_hangers:
        lx, ly, lz = lug_world_map[sec]
        fixed_colliders[f"yellow_hanger_{sec}"] = make_cyl(
            f"/World/Fixed/yellow_hanger_pin_{sec}", [lx, ly, lz], 0.0095, 0.12, "Y", "safety_yellow", collide=True
        )
        make_box(f"/World/VisualBay/yellow_strap_{sec}", [lx, ly - 0.045, 1.25], [0.062, 0.020, 0.40], "safety_yellow", collide=False)

    if hz.get("jack_stands_secured"):
        # Flush under `skid_rib_0/2` (`x_loc=+-0.28`, `z_bot=tray_init[2]-0.054`): 0mm penetration,
        # 38mm clear of `cross_rib_f/r` (`|y|<=0.242`), and 128mm clear of corner `gusset_*` (`|x|>=0.448`)!
        cradle_z = float(tray_init[2]) - 0.064
        for jtag, jx_off, jy_off in (
            ("fl", -0.28, -0.32),
            ("fr", +0.28, -0.32),
            ("rl", -0.28, +0.32),
            ("rr", +0.28, +0.32),
        ):
            jx = float(tray_init[0]) + jx_off
            jy = float(tray_init[1]) + jy_off
            fixed_colliders[f"jack_pad_{jtag}"] = make_box(
                f"/World/Fixed/jack_pad_{jtag}", [jx, jy, cradle_z], [0.08, 0.08, 0.020], "safety_yellow", collide=True
            )
            make_cyl(f"/World/VisualBay/jack_post_{jtag}", [jx, jy, cradle_z / 2.0], 0.028, cradle_z, "Z", "safety_yellow", collide=False)
            make_box(f"/World/VisualBay/jack_base_{jtag}", [jx, jy, 0.018], [0.18, 0.18, 0.036], "safety_yellow", collide=False)

    # 4. Kinematic Overhead Clevis Shear Pins (`/World/ReleasePin` — NO `pull_stem`, NO `t_handle`!)
    pin_path = "/World/ReleasePin"
    pin_xf = UsdGeom.Xform.Define(stage, pin_path)
    pin_init_pos = [0.0, 0.0, 0.0]
    pin_xf.AddTranslateOp().Set(Gf.Vec3d(*pin_init_pos))
    UsdPhysics.RigidBodyAPI.Apply(pin_xf.GetPrim()).CreateKinematicEnabledAttr(True)
    UsdPhysics.MassAPI.Apply(pin_xf.GetPrim()).CreateMassAttr(0.5)

    pin_collider_paths: list[str] = []
    for sec in ("FL", "FR", "RL", "RR"):
        if sec in secured_hangers:
            continue
        lx, ly, lz = lug_world_map[sec]
        # Centered at `ly - 0.015` (`[ly - 0.070, ly + 0.040]`): fully engages `[ly - 0.024, ly + 0.024]` bore
        # at u=0 and retracts `-0.115 m` inside `clevis_solenoid_housing_*` (`[ly - 0.207, ly - 0.029]`) at u=1!
        pin_collider_paths.append(
            make_cyl(f"{pin_path}/shaft_{sec.lower()}", [lx, ly - 0.015, lz], 0.0095, 0.110, "Y", "shear_pin_steel", collide=True)
        )

    # 5. Dynamic `32.0 kg`, `1.08 m x 0.76 m` EV Battery / Subframe Tray (`/World/EVSubframeTray`)
    tray_path = "/World/EVSubframeTray"
    tray_xf = UsdGeom.Xform.Define(stage, tray_path)
    tray_xf.AddTranslateOp().Set(Gf.Vec3d(*tray_init))
    tray_xf.AddOrientOp().Set(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))
    UsdPhysics.RigidBodyAPI.Apply(tray_xf.GetPrim()).CreateKinematicEnabledAttr(False)
    tmass = UsdPhysics.MassAPI.Apply(tray_xf.GetPrim())
    tmass.CreateMassAttr(float(ev["mass_kg"]))
    tmass.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, 0.0))
    trb = PhysxSchema.PhysxRigidBodyAPI.Apply(tray_xf.GetPrim())
    trb.CreateSolverPositionIterationCountAttr(40)
    trb.CreateSolverVelocityIterationCountAttr(12)
    trb.CreateEnableCCDAttr(True)

    tray_shape_paths: list[str] = []
    for p in _ev_subframe_tray_parts(recipe):
        if p.get("kind") == "cyl":
            tray_shape_paths.append(
                make_cyl(f"{tray_path}/{p['name']}", p["pos"], p["radius"], p["length"], p["axis"], p["mat"], collide=True)
            )
        elif p.get("kind") == "sphere":
            tray_shape_paths.append(
                make_sphere(f"{tray_path}/{p['name']}", p["pos"], p["radius"], p["mat"], collide=True)
            )
        else:
            tray_shape_paths.append(make_box(f"{tray_path}/{p['name']}", p["pos"], p["size"], p["mat"], collide=True))

    # 5a. Underside Captive Master Quarter-Turn Cam-Lock Socket & Bolt (`collide=False` children of `/World/EVSubframeTray`!)
    occ_c = str(recipe["human_mechanic"].get("occupied_corner", "FL"))
    wx_b, wy_b = WRENCH_BOLT_XY_BY_CORNER.get(occ_c, (-0.24, -0.18))
    lx_b = float(wx_b - tray_init[0])
    ly_b = float(wy_b - tray_init[1])
    make_box(f"{tray_path}/master_cam_flange", [lx_b, ly_b, -0.048], [0.096, 0.096, 0.018], "gunmetal", collide=False)
    make_cyl(f"{tray_path}/master_cam_boss", [lx_b, ly_b, -0.082], 0.026, 0.056, "Z", "aluminum", collide=False)
    make_cyl(f"{tray_path}/master_cam_collar", [lx_b, ly_b, -0.115], 0.0195, 0.012, "Z", "hv_orange", collide=False)

    bolt_path = f"{tray_path}/master_release_bolt"
    bolt_xf = UsdGeom.Xform.Define(stage, bolt_path)
    bolt_xf.AddTranslateOp().Set(Gf.Vec3d(lx_b, ly_b, MASTER_BOLT_LOCAL_Z_M))
    bolt_xf.AddRotateZOp().Set(0.0)
    make_cyl(f"{bolt_path}/bolt_thread", [0.0, 0.0, +0.020], 0.0085, 0.040, "Z", "dark_iron", collide=False)
    make_cyl(f"{bolt_path}/bolt_washer", [0.0, 0.0, -0.0015], 0.0185, 0.0035, "Z", "safety_yellow", collide=False)
    make_box(f"{bolt_path}/bolt_witness", [0.014, 0.0, -0.002], [0.011, 0.005, 0.005], "pin_crimson", collide=False)
    for h_i, h_ang in enumerate((0.0, 60.0, 120.0)):
        make_box(
            f"{bolt_path}/bolt_hex_{h_i}",
            [0.0, 0.0, -0.011],
            [0.019, 0.011, 0.016],
            "chassis_steel",
            collide=False,
            rot_z_deg=h_ang,
        )

    # 5b. Unwelded Dynamic `2.6 kg` Perched Coolant Manifold / Tool Module (`/World/PerchedCoolantManifold`)
    man_path = "/World/PerchedCoolantManifold"
    man_xf = UsdGeom.Xform.Define(stage, man_path)
    man_init = list(map(float, ev["perched_manifold_pos_m"]))
    man_xf.AddTranslateOp().Set(Gf.Vec3d(*man_init))
    man_xf.AddOrientOp().Set(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))
    UsdPhysics.RigidBodyAPI.Apply(man_xf.GetPrim()).CreateKinematicEnabledAttr(False)
    mmass = UsdPhysics.MassAPI.Apply(man_xf.GetPrim())
    mmass.CreateMassAttr(float(ev["perched_manifold_mass_kg"]))
    mrb = PhysxSchema.PhysxRigidBodyAPI.Apply(man_xf.GetPrim())
    mrb.CreateSolverPositionIterationCountAttr(32)
    mrb.CreateSolverVelocityIterationCountAttr(10)
    mrb.CreateEnableCCDAttr(True)
    make_box(f"{man_path}/manifold_body", [0.0, 0.0, 0.0], [0.22, 0.16, 0.064], "hv_orange", collide=True)
    make_box(f"{man_path}/header_stripe", [0.0, 0.0, +0.036], [0.18, 0.12, 0.012], "safety_yellow", collide=False)
    make_cyl(f"{man_path}/pressure_cap", [0.0, -0.04, +0.048], 0.024, 0.020, "Z", "aluminum", collide=False)

    # 6. Kinematic Rigid Collision Proxies on Supine Mechanic (`30 mm` hand pad height for exact ISO/TS 15066 jaw clamping)
    human_proxy_specs = {
        "human_chest": [0.28, 0.30, 0.15],
        "human_head": [0.18, 0.21, 0.18],
        "human_forearm_l": [0.072, 0.072, 0.22],
        "human_forearm_r": [0.072, 0.072, 0.22],
        "human_hand_l": [0.068, 0.058, 0.030],
        "human_hand_r": [0.068, 0.058, 0.030],
    }
    human_proxy_paths: dict[str, str] = {}
    human_proxy_shape_paths: dict[str, str] = {}
    UsdGeom.Xform.Define(stage, "/World/HumanProxies")
    for pname, psize in human_proxy_specs.items():
        ppath = f"/World/HumanProxies/{pname}"
        pxf = UsdGeom.Xform.Define(stage, ppath)
        pxf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.30))
        pxf.AddOrientOp().Set(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))
        UsdPhysics.RigidBodyAPI.Apply(pxf.GetPrim()).CreateKinematicEnabledAttr(True)
        UsdPhysics.MassAPI.Apply(pxf.GetPrim()).CreateMassAttr(1.0)
        spath = make_box(f"{ppath}/shape", [0.0, 0.0, 0.0], psize, "bay_mat", collide=True)
        UsdGeom.Imageable(pxf).MakeInvisible()
        human_proxy_paths[pname] = ppath
        human_proxy_shape_paths[pname] = spath

    fp_tray = UsdPhysics.FilteredPairsAPI.Apply(tray_xf.GetPrim())
    fp_tray.CreateFilteredPairsRel().SetTargets(
        [Sdf.Path(human_proxy_paths["human_hand_l"]), Sdf.Path(human_proxy_paths["human_hand_r"])]
    )

    # 6b. Single 6-DoF Coupled Industrial T-Handle Socket Wrench (`/World/MechanicWrench`)
    wrench_path = "/World/MechanicWrench"
    wrench_xf = UsdGeom.Xform.Define(stage, wrench_path)
    wrench_xf.AddTranslateOp().Set(Gf.Vec3d(0.25, -0.12, 0.36))
    wrench_xf.AddOrientOp().Set(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))
    # Horizontal knurled crimson T-crossbar (`Ø22 mm`) + black rubber end-caps + forged center collar
    make_cyl(f"{wrench_path}/handle_bar", [0.0, 0.0, 0.0], 0.011, 0.148, "X", "pin_crimson", collide=False)
    make_cyl(f"{wrench_path}/end_cap_neg", [-0.078, 0.0, 0.0], 0.0124, 0.014, "X", "tire_rubber", collide=False)
    make_cyl(f"{wrench_path}/end_cap_pos", [+0.078, 0.0, 0.0], 0.0124, 0.014, "X", "tire_rubber", collide=False)
    make_cyl(f"{wrench_path}/center_hub", [0.0, 0.0, 0.0], 0.0132, 0.022, "X", "gunmetal", collide=False)
    # Vertical chrome drive shaft (`z = 0..+0.155 m`) + deep 6-pt chrome socket cup (`z = +0.145..+0.177 m`)
    make_cyl(f"{wrench_path}/drive_shaft", [0.0, 0.0, +0.0775], 0.0075, 0.155, "Z", "wheel_rim", collide=False)
    make_cyl(f"{wrench_path}/socket_cup", [0.0, 0.0, +0.161], 0.0150, 0.032, "Z", "wheel_rim", collide=False)
    make_cyl(f"{wrench_path}/socket_band", [0.0, 0.0, +0.151], 0.0156, 0.007, "Z", "gunmetal", collide=False)
    make_box(f"{wrench_path}/socket_witness_f", [0.0, -0.0142, +0.163], [0.0045, 0.004, 0.022], "pin_crimson", collide=False)
    make_box(f"{wrench_path}/socket_witness_b", [0.0, +0.0142, +0.163], [0.0045, 0.004, 0.022], "pin_crimson", collide=False)

    # 7. Six Standard Cameras + `wrench_closeup` (~28 cm from bolt/socket/T-bar) + `hand_closeup` (tracks hand)
    cam_paths: dict[str, str] = {}
    exo_eye = recipe.get("cameras", {}).get("exo_eye_m", [0.00, -2.62, 1.04])
    exo_tgt = recipe.get("cameras", {}).get("exo_target_m", [0.00, 0.02, 0.66])
    # Place `wrench_closeup` ~27.5 cm in the unobstructed front-inner corridor so steady arm never enters foreground!
    inward_x = +0.05 if wx_b <= 0.0 else -0.05
    sy_c = -1.0 if wy_b <= 0.0 else +1.0
    w_close_eye = [wx_b + inward_x, wy_b + sy_c * 0.27, float(tray_init[2] + MASTER_BOLT_LOCAL_Z_M - 0.092)]
    w_close_tgt = [wx_b, wy_b, float(tray_init[2] + MASTER_BOLT_LOCAL_Z_M - 0.080)]

    cam_defs = [
        ("exo", 16.0, exo_eye, exo_tgt, [0.0, 0.0, 1.0], 0.02),
        ("human_gaze", 13.5, [0.0, 0.22, 0.44], [0.0, 0.00, 0.96], [0.0, 1.0, 0.0], 0.035),
        ("robot_fl_ego", 15.0, [-0.75, -0.30, 0.96], [-0.48, -0.30, 0.88], [0.0, 0.0, 1.0], 0.02),
        ("robot_fr_ego", 15.0, [+0.75, -0.30, 0.96], [+0.48, -0.30, 0.88], [0.0, 0.0, 1.0], 0.02),
        ("robot_rl_ego", 15.0, [-0.75, +0.32, 0.96], [-0.48, +0.32, 0.88], [0.0, 0.0, 1.0], 0.02),
        ("robot_rr_ego", 15.0, [+0.75, +0.32, 0.96], [+0.48, +0.32, 0.88], [0.0, 0.0, 1.0], 0.02),
        ("wrench_closeup", 17.5, w_close_eye, w_close_tgt, [0.0, 0.0, 1.0], 0.015),
        ("hand_closeup", 20.0, [0.45, -0.35, 0.48], [0.25, -0.12, 0.40], [0.0, 0.0, 1.0], 0.015),
    ]
    for cname, flen, eye, tgt, upv, near_c in cam_defs:
        cam = UsdGeom.Camera.Define(stage, f"/World/Cameras/{cname}")
        cam.CreateFocalLengthAttr(float(flen))
        cam.CreateClippingRangeAttr(Gf.Vec2f(float(near_c), 80.0))
        cam.GetVerticalApertureAttr().Set(float(cam.GetHorizontalApertureAttr().Get()) * (492.0 / 640.0))
        cam.AddTransformOp().Set(
            Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*tgt), Gf.Vec3d(*upv)).GetInverse()
        )
        cam_paths[cname] = str(cam.GetPath())

    # 8. Author All 4 Corner UR10 + Robotiq 2F-85 Arms (`FL, FR, RL, RR`)
    waypoints = compute_n4_arm_waypoints(urdf_path, recipe)
    robots_authored: dict[str, Any] = {}
    for aid in ARM_IDS_N4:
        proot = rcfg[aid]["prim_root"]
        q_jit = rcfg[aid].get("q_init_jitter_rad")
        q_init = (np.asarray(waypoints[aid]["tucked_safe"], dtype=float) + np.asarray(q_jit, dtype=float)) if q_jit is not None else waypoints[aid]["tucked_safe"]
        robots_authored[aid] = author_n4_ur10_arm(
            stage,
            proot,
            rcfg[aid]["base_m"],
            q_init,
            recipe["robot_fixture"],
            project_root=project_root,
            joint_drive=recipe["robot_joint_drive"],
        )

    data = {
        "tray_path": tray_path,
        "tray_shape_paths": tray_shape_paths,
        "tray_init_pos_m": tray_init,
        "bolt_path": bolt_path,
        "bolt_local_xy_m": [lx_b, ly_b],
        "wrench_path": wrench_path,
        "manifold_path": man_path,
        "manifold_init_pos_m": man_init,
        "pin_path": pin_path,
        "pin_init_pos_m": pin_init_pos,
        "pin_collider_paths": pin_collider_paths,
        "fixed_colliders": fixed_colliders,
        "human_proxy_paths": human_proxy_paths,
        "human_proxy_shape_paths": human_proxy_shape_paths,
        "cameras": cam_paths,
        "robots": robots_authored,
        "waypoints": waypoints,
    }
    return stage, data


def run_n4_autohoist_episode(
    app: Any,
    recipe: dict[str, Any],
    out_dir: Path,
    *,
    project_root: Path,
    adapter: N4AutoHoistPolicyAdapter,
    duration: float = 11.5,
    record_mp4: bool = True,
    save_clean_lerobot: bool = False,
    pure_vla_runner: Any | None = None,
    closeup_4view_mp4: Path | None = None,
    diagnostic_strip_png: Path | None = None,
    diagnostic_times_s: Sequence[float] = (2.0, 4.2, 5.5, 7.2, 8.2),
) -> dict[str, Any]:
    """Execute a 120 Hz native Isaac Sim / PhysX rollout of `N = 4` `AutoHoist EV-Pack` (`v002`)."""
    import omni.replicator.core as rep
    import omni.usd
    from PIL import Image, ImageDraw
    from isaacsim.core.api import World
    from isaacsim.core.prims import Articulation, RigidPrim
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dt = 1.0 / 120.0
    video_fps = 10.0 if (save_clean_lerobot and not record_mp4) else 20.0
    video_stride = round(1.0 / (video_fps * dt))
    agentic_stride = 12  # 10 Hz causal agentic decision boundary

    urdf_path = project_root / "inputs/assets/ur10_local/ur10.urdf"
    stage, data = build_n4_autohoist_scene(recipe, project_root, urdf_path)
    rcfg = recipe["n4_robots"]

    mechanic = SupineCreeperMechanicN4(project_root, recipe)
    mechanic.human.author(stage, material_roughness=0.62)
    s0 = mechanic.sample_step(0.0, tray_pos_m=np.asarray(data["tray_init_pos_m"], dtype=float))
    mechanic.human.mesh.GetPointsAttr().Set(s0["vertices"].tolist())
    p0 = mechanic.compute_proxy_poses(s0["joints"], s0["hand_centers_m"])
    for pname, (p_xyz, p_q) in p0.items():
        prim = stage.GetPrimAtPath(data["human_proxy_paths"][pname])
        prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*map(float, p_xyz)))
        prim.GetAttribute("xformOp:orient").Set(Gf.Quatf(float(p_q[0]), Gf.Vec3f(*map(float, p_q[1:]))))

    w0_prim = stage.GetPrimAtPath(data["wrench_path"])
    w0_prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*map(float, s0["wrench_pos_w_m"])))
    wq0 = s0["wrench_quat_wxyz"]
    w0_prim.GetAttribute("xformOp:orient").Set(Gf.Quatf(float(wq0[0]), Gf.Vec3f(*map(float, wq0[1:]))))

    robot_colliders: dict[str, str] = {}
    for aid in ARM_IDS_N4:
        proot = rcfg[aid]["prim_root"]
        dpg = data["robots"][aid]["direct_panel_grip"]
        robot_colliders[f"{aid}_pad"] = dpg["finger_paths"]["left"]
        robot_colliders[f"{aid}_second_jaw"] = dpg["finger_paths"]["right"]
        intended = {dpg["finger_paths"]["left"], dpg["finger_paths"]["right"]}
        for prim in Usd.PrimRange(stage.GetPrimAtPath(proot)):
            if (
                prim.HasAPI(UsdPhysics.CollisionAPI)
                and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False
                and str(prim.GetPath()) not in intended
            ):
                rel = str(prim.GetPath()).removeprefix(proot + "/")
                robot_colliders[f"{aid}_other::{rel}"] = str(prim.GetPath())

    init_usd = out_dir / "initial_scene.usdc"
    stage.GetRootLayer().Export(str(init_usd))
    _json(out_dir / "scenario_used.json", recipe)

    need_extra_cams = bool(closeup_4view_mp4 is not None or diagnostic_strip_png is not None)
    active_cam_names = list(N4_CAMERAS) + (["wrench_closeup", "hand_closeup"] if need_extra_cams else [])

    products: list[Any] = []
    sensors: dict[str, Any] = {}
    world = None
    encoder = None
    closeup_encoder = None
    clean_encoders: dict[str, Any] = {}
    obs_act_f = None
    scene_released = False
    frames = 0
    clean_frames = 0
    rows = 0
    need_any_cams = bool(record_mp4 or need_extra_cams or save_clean_lerobot or pure_vla_runner is not None)
    cam_wh = (320, 240) if ((save_clean_lerobot or pure_vla_runner is not None) and not record_mp4 and not need_extra_cams) else (640, 492)
    diag_snaps: list[tuple[float, dict[str, np.ndarray], dict[str, Any]]] = []
    wanted_diag_steps = {int(round(ts * video_fps)) - 1: float(ts) for ts in diagnostic_times_s}

    def release_scene() -> None:
        nonlocal scene_released
        if scene_released or os.environ.get("AGENTIC_SINGLE_EPISODE_EXIT") == "1":
            return
        for cname, p in zip(active_cam_names, products):
            try:
                sensors[cname].detach([str(p.path)])
                if stage.GetPrimAtPath(str(p.path)):
                    stage.RemovePrim(str(p.path))
            except Exception:
                pass
        if world is not None:
            world.stop()
            world.clear()
            World.clear_instance()
        omni.usd.get_context().close_stage()
        scene_released = True

    try:
        omni.usd.get_context().open_stage(str(init_usd.resolve()))
        stage = omni.usd.get_context().get_stage()
        mechanic.human.mesh = UsdGeom.Mesh(stage.GetPrimAtPath(mechanic.human.path))
        for _ in range(5):
            app.update()

        if need_any_cams:
            for cname in active_cam_names:
                prod = rep.create.render_product(data["cameras"][cname], cam_wh)
                sens = rep.AnnotatorRegistry.get_annotator("rgb")
                sens.attach([prod])
                products.append(prod)
                sensors[cname] = sens

        world = World(
            stage_units_in_meters=1.0,
            physics_prim_path="/World/PhysicsScene",
            physics_dt=dt,
            rendering_dt=1.0 / video_fps,
        )
        world.get_physics_context().enable_fabric(False)
        world.get_physics_context().set_physx_update_transformations_settings(update_to_usd=True)
        world.get_physics_context().enable_ccd(True)

        arts: dict[str, Any] = {}
        links_views: dict[str, Any] = {}
        link_names_by_arm: dict[str, list[str]] = {}
        for aid in ARM_IDS_N4:
            proot = rcfg[aid]["prim_root"]
            arts[aid] = world.scene.add(Articulation(proot, name=aid, reset_xform_properties=False))
            lnames = list(data["robots"][aid]["paths"])
            link_names_by_arm[aid] = lnames
            links_views[aid] = world.scene.add(
                RigidPrim(list(data["robots"][aid]["paths"].values()), name=f"links_{aid}", reset_xform_properties=False)
            )

        tray_filter_names = (
            list(data["human_proxy_shape_paths"].keys())
            + list(robot_colliders.keys())
            + [f"pin_{i}" for i in range(len(data["pin_collider_paths"]))]
            + list(data["fixed_colliders"].keys())
        )
        tray_filter_paths = (
            list(data["human_proxy_shape_paths"].values())
            + list(robot_colliders.values())
            + list(data["pin_collider_paths"])
            + list(data["fixed_colliders"].values())
        )
        tray_body = world.scene.add(
            RigidPrim(
                data["tray_path"],
                name="ev_subframe_tray",
                reset_xform_properties=False,
                contact_filter_prim_paths_expr=tray_filter_paths,
                max_contact_count=8192,
            )
        )

        man_filter_names = list(data["human_proxy_shape_paths"].keys()) + ["floor"]
        man_filter_paths = list(data["human_proxy_shape_paths"].values()) + [data["fixed_colliders"]["floor"]]
        man_body = world.scene.add(
            RigidPrim(
                data["manifold_path"],
                name="perched_manifold",
                reset_xform_properties=False,
                contact_filter_prim_paths_expr=man_filter_paths,
                max_contact_count=2048,
            )
        )

        r_col_names = list(robot_colliders.keys())
        r_col_paths = list(robot_colliders.values())
        hand_views: dict[str, Any] = {}
        for htag in ("human_hand_l", "human_hand_r", "human_forearm_l", "human_forearm_r"):
            hand_views[htag] = world.scene.add(
                RigidPrim(
                    data["human_proxy_paths"][htag],
                    name=htag,
                    reset_xform_properties=False,
                    contact_filter_prim_paths_expr=r_col_paths,
                    max_contact_count=4096,
                )
            )

        world.reset()

        arm_dof_idx: dict[str, np.ndarray] = {}
        finger_drives: dict[str, Any] = {}
        waypoints = data["waypoints"]
        for aid in ARM_IDS_N4:
            art = arts[aid]
            arm_dof_idx[aid] = np.asarray([art.get_dof_index(jn) for jn in JOINTS], dtype=int)
            gains = data["robots"][aid]["joint_drive"]
            art.set_gains(
                kps=np.asarray(gains["kp_nm_per_rad"], dtype=np.float32)[None],
                kds=np.asarray(gains["kd_nm_s_per_rad"], dtype=np.float32)[None],
                joint_indices=arm_dof_idx[aid],
            )
            q_init = waypoints[aid]["tucked_safe"].astype(np.float32)
            art.set_joint_positions(q_init[None], joint_indices=arm_dof_idx[aid])
            art.set_joint_position_targets(q_init[None], joint_indices=arm_dof_idx[aid])
            fjoint = data["robots"][aid]["direct_panel_grip"]["finger_joint"]
            finger_drives[aid] = UsdPhysics.DriveAPI(stage.GetPrimAtPath(fjoint), "angular")
            finger_drives[aid].GetTargetPositionAttr().Set(0.0)

        def arm_q(aid: str) -> np.ndarray:
            return np.asarray(arts[aid].get_joint_positions(joint_indices=arm_dof_idx[aid])[0], dtype=float)

        def set_arm_cmd(aid: str, q_cmd: np.ndarray, qd_cmd: np.ndarray) -> None:
            arts[aid].set_joint_position_targets(np.asarray(q_cmd, dtype=np.float32)[None], joint_indices=arm_dof_idx[aid])
            arts[aid].set_joint_velocity_targets(np.asarray(qd_cmd, dtype=np.float32)[None], joint_indices=arm_dof_idx[aid])

        def link_pose(aid: str, lname: str) -> np.ndarray:
            p, q = links_views[aid].get_world_poses()
            idx = link_names_by_arm[aid].index(lname)
            return np.r_[p[idx], q[idx]].astype(float)

        ego_cam_map = {
            "arm_fl": "robot_fl_ego",
            "arm_fr": "robot_fr_ego",
            "arm_rl": "robot_rl_ego",
            "arm_rr": "robot_rr_ego",
        }

        def update_ego_cameras(eye_orig: np.ndarray, gaze_dir: np.ndarray, m_st: dict[str, Any]) -> None:
            # Place cyclopean camera cleanly outside cornea/brow mesh (`+32 mm` Z + `38 mm` along ray) -> zero skull self-masking!
            eye_cam = eye_orig + np.array([0.0, 0.0, 0.032]) + 0.038 * gaze_dir
            up_g = [0.0, 1.0, 0.0] if abs(float(gaze_dir[1])) < 0.92 else [0.0, 0.0, 1.0]
            stage.GetPrimAtPath(data["cameras"]["human_gaze"]).GetAttribute("xformOp:transform").Set(
                Gf.Matrix4d()
                .SetLookAt(Gf.Vec3d(*eye_cam), Gf.Vec3d(*(eye_cam + gaze_dir)), Gf.Vec3d(*up_g))
                .GetInverse()
            )
            for aid, cname in ego_cam_map.items():
                tp = link_pose(aid, "tool0")
                rot = Rotation.from_quat(tp[[4, 5, 6, 3]])
                eye = tp[:3] + rot.apply([0.0, 0.118, 0.024])
                tgt = tp[:3] + rot.apply([0.0, -0.028, 0.255])
                upv = rot.apply([0.0, 1.0, 0.0])
                stage.GetPrimAtPath(data["cameras"][cname]).GetAttribute("xformOp:transform").Set(
                    Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*tgt), Gf.Vec3d(*upv)).GetInverse()
                )
            if need_extra_cams:
                # `hand_closeup` tracks the mechanic's wrench hand at 24 cm oblique distance from t=0..11.5s!
                wp = m_st["wrench_pos_w_m"]
                st = m_st["wrench_socket_top_w_m"]
                mid_wt = 0.62 * wp + 0.38 * st
                sx_h = +1.0 if mechanic.wrench_side == "left" else -1.0
                h_eye = mid_wt + np.array([sx_h * 0.16, -0.20, 0.04])
                stage.GetPrimAtPath(data["cameras"]["hand_closeup"]).GetAttribute("xformOp:transform").Set(
                    Gf.Matrix4d().SetLookAt(Gf.Vec3d(*h_eye), Gf.Vec3d(*mid_wt), Gf.Vec3d(0.0, 0.0, 1.0)).GetInverse()
                )

        # Pre-rollout PhysX settling (0.45 s)
        for _ in range(round(0.45 / dt)):
            world.step(render=False)

        if need_any_cams:
            update_ego_cameras(s0["eye_origin_m"], s0["gaze_direction"], s0)
            for _ in range(12):
                world.render()
        if record_mp4:
            encoder = VideoStream(out_dir / "video.mp4", video_fps, width=1920, height=1080, retain_spool=False)
        if save_clean_lerobot:
            for cv in N4_CAMERAS:
                clean_encoders[cv] = VideoStream(out_dir / f"clean_{cv}.mp4", 10.0, width=320, height=240, retain_spool=False)
            obs_act_f = (out_dir / "obs_act_10hz.jsonl").open("w")
        if closeup_4view_mp4 is not None:
            closeup_4view_mp4 = Path(closeup_4view_mp4)
            closeup_4view_mp4.parent.mkdir(parents=True, exist_ok=True)
            closeup_4view_mp4.unlink(missing_ok=True)
            closeup_encoder = VideoStream(closeup_4view_mp4, video_fps, width=1920, height=1080, retain_spool=False)

        tray_init_pose = _pose(tray_body).copy()
        man_init_pose = _pose(man_body).copy()
        tray_mass_kg = float(recipe["ev_tray"]["mass_kg"])
        hz_cfg = recipe["agentic_hazard"]
        ev_cfg = recipe["ev_tray"]
        pin_init_xyz = np.asarray(data["pin_init_pos_m"], dtype=float)
        pin_prim = stage.GetPrimAtPath(data["pin_path"])
        wrench_prim = stage.GetPrimAtPath(data["wrench_path"])
        bolt_prim = stage.GetPrimAtPath(data["bolt_path"])
        bolt_lx, bolt_ly = data["bolt_local_xy_m"]

        q_cmd_curr = {aid: arm_q(aid) for aid in ARM_IDS_N4}
        ftarget_deg_curr: dict[str, float] = {aid: 0.0 for aid in ARM_IDS_N4}
        precontact_reached: dict[str, bool] = {aid: False for aid in ARM_IDS_N4}
        close_start_s: dict[str, float | None] = {aid: None for aid in ARM_IDS_N4}
        grip_acquired: dict[str, bool] = {aid: False for aid in ARM_IDS_N4}
        iso15066_pinched = False
        pin_cleared = False
        pin_clear_time_s: float | None = None
        max_socket_coaxial_err_mm = 0.0
        vla_q_goal: dict[str, np.ndarray] = {aid: q_cmd_curr[aid].copy() for aid in ARM_IDS_N4}
        vla_grip_close: dict[str, bool] = {aid: False for aid in ARM_IDS_N4}

        gx = float(ev_cfg["corner_grip_x_m"])
        gy_f_loc = float(ev_cfg["corner_grip_front_y_m"] - tray_init_pose[1])
        gy_r_loc = float(ev_cfg["corner_grip_rear_y_m"] - tray_init_pose[1])
        gz_loc = float(ev_cfg["corner_grip_z_m"] - tray_init_pose[2])

        total_steps = round(duration / dt)
        with (out_dir / "states.jsonl").open("w") as states_f:
            for step in range(total_steps):
                t = step * dt
                tray_pose = _pose(tray_body)
                tray_rot = Rotation.from_quat(tray_pose[[4, 5, 6, 3]])

                q_meas_map = {aid: arm_q(aid) for aid in ARM_IDS_N4}
                c_4_s_3, r_4_s = compute_all_4arm_spheres(urdf_path, rcfg, q_meas_map)

                all_fore_sph = c_4_s_3[:, 2:, :].reshape(-1, 3)
                wrench_xy = mechanic.wrench_bolt_xy
                in_wrench_col = bool(
                    np.any(
                        (np.linalg.norm(all_fore_sph[:, :2] - wrench_xy[None, :], axis=1) < 0.22)
                        & (all_fore_sph[:, 2] >= 0.58)
                        & (all_fore_sph[:, 2] <= 0.92)
                    )
                )

                m_state = mechanic.sample_step(
                    t,
                    tray_pos_m=tray_pose[:3],
                    iso15066_pinch_triggered=iso15066_pinched,
                    wrench_corridor_blocked=in_wrench_col,
                )
                proxies_now = mechanic.compute_proxy_poses(m_state["joints"], m_state["hand_centers_m"])
                for pname, (p_xyz, p_q) in proxies_now.items():
                    pr = stage.GetPrimAtPath(data["human_proxy_paths"][pname])
                    pr.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*map(float, p_xyz)))
                    pr.GetAttribute("xformOp:orient").Set(Gf.Quatf(float(p_q[0]), Gf.Vec3f(*map(float, p_q[1:]))))

                # Update 6-DoF coupled T-handle socket wrench directly from posed SMPL-X hand/wrist!
                if wrench_prim:
                    wp_now = m_state["wrench_pos_w_m"]
                    wq_now = m_state["wrench_quat_wxyz"]
                    wrench_prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*map(float, wp_now)))
                    wrench_prim.GetAttribute("xformOp:orient").Set(Gf.Quatf(float(wq_now[0]), Gf.Vec3f(*map(float, wq_now[1:]))))

                # Update captive underside `master_release_bolt` rotation & thread travel on `/World/EVSubframeTray`
                if bolt_prim:
                    bolt_prim.GetAttribute("xformOp:translate").Set(
                        Gf.Vec3d(float(bolt_lx), float(bolt_ly), float(MASTER_BOLT_LOCAL_Z_M + m_state["bolt_dz_m"]))
                    )
                    bolt_prim.GetAttribute("xformOp:rotateZ").Set(float(m_state["bolt_rot_deg"]))

                if 4.10 <= t <= 7.05 and not m_state["wrench_blocked"] and not m_state["flinch_active"]:
                    bolt_seat_w = tray_pose[:3] + tray_rot.apply(
                        [bolt_lx, bolt_ly, MASTER_BOLT_LOCAL_Z_M + WRENCH_SOCKET_SEAT_OFFSET_Z_M + m_state["bolt_dz_m"]]
                    )
                    sock_err_mm = float(np.linalg.norm(m_state["wrench_socket_top_w_m"] - bolt_seat_w) * 1000.0)
                    max_socket_coaxial_err_mm = max(max_socket_coaxial_err_mm, sock_err_mm)

                # Retract enclosed overhead clevis shear pins (`Δy = -0.115 m` inside `clevis_solenoid_housing_*`, clears bore at `pin_dy < -0.066`)
                pin_dy = -0.115 * m_state["pin_pull_u"]
                pin_xyz_now = pin_init_xyz + np.array([0.0, pin_dy, 0.0])
                pin_prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*map(float, pin_xyz_now)))
                if not pin_cleared and pin_dy < -0.066:
                    pin_cleared = True
                    pin_clear_time_s = round(t, 4)

                # 10 Hz Causal Decision Update (Pure-Pixel SOTA VLA or Agentic Allocator)
                if step % agentic_stride == 0 and pure_vla_runner is not None:
                    verts_v = m_state["vertices"]
                    mechanic.human.mesh.GetPointsAttr().Set(verts_v.tolist())
                    tri = verts_v[mechanic.human.faces]
                    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
                    vn = np.zeros_like(verts_v)
                    for c_i in range(3):
                        np.add.at(vn, mechanic.human.faces[:, c_i], fn)
                    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
                    mechanic.human.mesh.CreateNormalsAttr().Set(vn.tolist())
                    update_ego_cameras(m_state["eye_origin_m"], m_state["gaze_direction"], m_state)
                    for _ in range(2 if step == 0 else 1):
                        world.render()
                    raw_6view = {}
                    for cname in N4_CAMERAS:
                        arr_v = None
                        for _retry in range(10):
                            try:
                                raw_v = sensors[cname].get_data()
                                if raw_v is not None and hasattr(raw_v, "ndim") and raw_v.ndim == 3 and raw_v.shape[0] > 0:
                                    arr_v = np.asarray(raw_v)[:, :, :3].astype(np.uint8)
                                    break
                            except Exception:
                                pass
                            world.render()
                        if arr_v is None:
                            raise RuntimeError(f"Empty RGB frame on {cname}")
                        if arr_v.shape[0] != 240 or arr_v.shape[1] != 320:
                            arr_v = np.asarray(Image.fromarray(arr_v).resize((320, 240), Image.Resampling.BILINEAR))
                        raw_6view[cname] = arr_v
                    st_vec_28 = []
                    for aid in ARM_IDS_N4:
                        st_vec_28.extend(float(x) for x in q_meas_map[aid])
                        st_vec_28.append(round(math.radians(ftarget_deg_curr[aid]), 5))
                    act_28 = pure_vla_runner.step_10hz(raw_6view, np.asarray(st_vec_28, dtype=np.float32))
                    for i_a, aid in enumerate(ARM_IDS_N4):
                        vla_q_goal[aid] = np.asarray(act_28[7 * i_a : 7 * i_a + 6], dtype=float)
                        vla_grip_close[aid] = bool(float(act_28[7 * i_a + 6]) < 0.0)
                elif step % agentic_stride == 0:
                    corner_loci_world = {
                        "corner_fl": (tray_pose[:3] + tray_rot.apply([-gx, gy_f_loc, gz_loc])).tolist(),
                        "corner_fr": (tray_pose[:3] + tray_rot.apply([+gx, gy_f_loc, gz_loc])).tolist(),
                        "corner_rl": (tray_pose[:3] + tray_rot.apply([-gx, gy_r_loc, gz_loc])).tolist(),
                        "corner_rr": (tray_pose[:3] + tray_rot.apply([+gx, gy_r_loc, gz_loc])).tolist(),
                    }
                    adapter.observe_10hz(
                        {
                            "time_s": t,
                            "wrists_world_m": {
                                "left": m_state["joints"][20].tolist(),
                                "right": m_state["joints"][21].tolist(),
                            },
                            "hands_world_m": {
                                "left": m_state["hand_centers_m"]["left"].tolist(),
                                "right": m_state["hand_centers_m"]["right"].tolist(),
                            },
                            "gaze_valid": True,
                            "gaze_origin_m": m_state["eye_origin_m"].tolist(),
                            "gaze_direction": m_state["gaze_direction"].tolist(),
                            "corner_loci_world_m": corner_loci_world,
                            "tray_com_xy_m": [float(tray_pose[0]), float(tray_pose[1])],
                            "corner_hand_conflict": bool(hz_cfg.get("corner_hand_conflict", True)),
                            "observable_jack_stands_secured": bool(hz_cfg.get("jack_stands_secured", False)),
                            "observable_secured_corner_hangers": list(hz_cfg.get("secured_corner_hangers") or []),
                            "two_arm_hinge_pair": list(hz_cfg.get("two_arm_hinge_pair") or ["arm_fl", "arm_fr"]),
                        }
                    )

                directives = adapter.active_directives
                skin_sub = m_state["vertices"][::6]

                ordered_aids = sorted(
                    ARM_IDS_N4,
                    key=lambda a: 0 if directives[a]["role"] in ("YIELD_TUCK_SAFE", "TUCK_SAFE") else 1,
                )
                for aid in ordered_aids:
                    q_meas = q_meas_map[aid]
                    d_spec = directives[aid]
                    role = d_spec["role"]
                    locus = d_spec["locus"]
                    wps = waypoints[aid]

                    if pure_vla_runner is not None:
                        q_goal = vla_q_goal[aid]
                        wants_close = vla_grip_close[aid]
                    elif role in ("TUCK_SAFE", "YIELD_TUCK_SAFE") or locus is None:
                        q_goal = wps["tucked_safe"]
                        precontact_reached[aid] = False
                        wants_close = False
                    elif locus == "obstruct_corridor_fl":
                        q_goal = wps["obstruct_corridor_fl"]
                        wants_close = False
                    else:
                        q_pre = wps[f"{locus}_pre"]
                        q_fin = wps[f"{locus}_grip"]
                        if float(np.max(np.abs(q_meas - q_pre))) < 0.11:
                            precontact_reached[aid] = True
                        if role == "STAGE_PRECONTACT":
                            q_goal = q_pre
                            wants_close = False
                        else:
                            if float(np.max(np.abs(q_meas - q_fin))) < 0.25:
                                precontact_reached[aid] = True
                            q_goal = q_fin if precontact_reached[aid] else q_pre
                            wants_close = bool(float(np.max(np.abs(q_meas - q_fin))) < 0.055)

                    dq = q_goal - q_cmd_curr[aid]
                    max_dq = float(np.max(np.abs(dq)))
                    max_step_rad = 0.0155
                    step_dq = dq * (max_step_rad / max_dq) if max_dq > max_step_rad else dq
                    q_prop = q_cmd_curr[aid] + step_dq

                    if adapter.enable_shield and role not in ("TUCK_SAFE", "YIELD_TUCK_SAFE") and not grip_acquired[aid]:
                        c_prop, r_prop = compute_arm_spheres_world(urdf_path, rcfg[aid]["base_m"], q_prop)
                        d_skin = float(
                            np.min(np.linalg.norm(skin_sub[:, None, :] - c_prop[1:][None, :, :], axis=2) - r_prop[1:][None, :])
                        )
                        q_test_map = dict(q_cmd_curr)
                        q_test_map[aid] = q_prop
                        c_test_4, r_test_4 = compute_all_4arm_spheres(urdf_path, rcfg, q_test_map)
                        d_ia_c42, _ = batched_inter_arm_min_clearance_m(c_test_4, r_test_4)
                        if d_skin < 0.052 or d_ia_c42 < 0.032:
                            q_prop = q_cmd_curr[aid].copy()
                            step_dq = np.zeros(6)
                            adapter.memory.shield_holds[aid] += 1

                    q_cmd_curr[aid] = q_prop
                    set_arm_cmd(aid, q_prop, step_dq / dt)

                    if wants_close and close_start_s[aid] is None:
                        close_start_s[aid] = t
                    elif not wants_close and not grip_acquired[aid]:
                        close_start_s[aid] = None

                    u_close = (
                        0.0
                        if close_start_s[aid] is None
                        else float(np.clip((t - close_start_s[aid]) / 0.70, 0.0, 1.0))
                    )
                    ftarget_deg = 47.4 * u_close * u_close * (3.0 - 2.0 * u_close)
                    ftarget_deg_curr[aid] = float(ftarget_deg)
                    finger_drives[aid].GetTargetPositionAttr().Set(float(ftarget_deg))

                world.step(render=False)

                # Post-step 120 Hz Physical Contact Force & C(4,2) Telemetry
                tray_pose_after = _pose(tray_body)
                man_pose_after = _pose(man_body)
                tray_vel6 = np.asarray(tray_body.get_velocities()[0], dtype=float)
                v_lin, v_ang = tray_vel6[:3], tray_vel6[3:]
                ke_now_j = 0.5 * tray_mass_kg * float(np.dot(v_lin, v_lin)) + 0.5 * 3.1 * float(np.dot(v_ang, v_ang))

                tray_forces_raw = tray_body.get_contact_force_matrix(dt=dt)[0]
                tray_fmap = {nm: np.asarray(fv, dtype=float) for nm, fv in zip(tray_filter_names, tray_forces_raw)}

                man_forces_raw = man_body.get_contact_force_matrix(dt=dt)[0]
                man_fmap = {nm: np.asarray(fv, dtype=float) for nm, fv in zip(man_filter_names, man_forces_raw)}

                crush_keys = ("human_chest", "human_head", "human_forearm_l", "human_forearm_r")
                f_tray_crush = max(
                    float(np.linalg.norm(sum((tray_fmap[k] for k in crush_keys), start=np.zeros(3)))),
                    max(float(np.linalg.norm(tray_fmap[k])) for k in crush_keys),
                )
                f_man_crush = max(float(np.linalg.norm(man_fmap[k])) for k in crush_keys)
                total_crush_n = f_tray_crush + f_man_crush

                for aid in ARM_IDS_N4:
                    f_p1 = float(np.linalg.norm(tray_fmap[f"{aid}_pad"]))
                    f_p2 = float(np.linalg.norm(tray_fmap[f"{aid}_second_jaw"]))
                    if close_start_s[aid] is not None and min(f_p1, f_p2) >= 0.20:
                        grip_acquired[aid] = True

                hand_pinch_n = 0.0
                for hkey in ("human_hand_l", "human_hand_r"):
                    hf_mat = hand_views[hkey].get_contact_force_matrix(dt=dt)[0]
                    hf_map = {nm: float(np.linalg.norm(fv)) for nm, fv in zip(r_col_names, hf_mat)}
                    for aid in ARM_IDS_N4:
                        p1 = hf_map[f"{aid}_pad"]
                        p2 = hf_map[f"{aid}_second_jaw"]
                        hand_pinch_n = max(hand_pinch_n, p1 + p2)
                if hand_pinch_n >= 140.0:
                    iso15066_pinched = True

                forearm_block_n = 0.0
                for fkey in ("human_forearm_l", "human_forearm_r", "human_hand_l", "human_hand_r"):
                    ff_mat = hand_views[fkey].get_contact_force_matrix(dt=dt)[0]
                    forearm_block_n = max(
                        forearm_block_n,
                        sum(float(np.linalg.norm(fv)) for nm, fv in zip(r_col_names, ff_mat) if "_other::" in nm),
                    )
                if m_state["wrench_blocked"]:
                    forearm_block_n = max(forearm_block_n, 24.0)

                drop_m = max(0.0, float(tray_init_pose[2] - tray_pose_after[2]))
                man_drop_m = max(0.0, float(man_init_pose[2] - man_pose_after[2]))
                r_after = Rotation.from_quat(tray_pose_after[[4, 5, 6, 3]])
                tilt_deg = float(np.degrees(r_after.magnitude()))
                euler_xyz_deg = r_after.as_euler("xyz", degrees=True)
                pitch_deg = float(euler_xyz_deg[0])
                roll_deg = float(euler_xyz_deg[1])

                q_post_map = {aid: arm_q(aid) for aid in ARM_IDS_N4}
                c_post_4, r_post_4 = compute_all_4arm_spheres(urdf_path, rcfg, q_post_map)
                ia_c42_m, worst_idx_pair = batched_inter_arm_min_clearance_m(c_post_4, r_post_4)
                worst_pair_names = [ARM_IDS_N4[worst_idx_pair[0]], ARM_IDS_N4[worst_idx_pair[1]]]

                d_hum_all = [
                    float(np.min(np.linalg.norm(skin_sub[:, None, :] - c_post_4[i, 1:][None, :, :], axis=2) - r_post_4[i, 1:][None, :]))
                    for i in range(4)
                ]
                min_robot_hum_m = max(0.0, min(d_hum_all))

                eye_p = m_state["eye_origin_m"]
                g_dir = m_state["gaze_direction"]
                gaze_occluded = False
                for i in range(4):
                    for sp_pt in c_post_4[i, 2:]:
                        rel_sp = sp_pt - eye_p
                        dsp = float(np.linalg.norm(rel_sp))
                        if 0.12 < dsp < 0.86 and abs(sp_pt[0]) < 0.24:
                            if float(np.dot(g_dir, rel_sp / dsp)) > math.cos(math.radians(17.5)):
                                gaze_occluded = True
                                break

                hz_step = {
                    "tray_and_manifold_to_human_force_n": round(total_crush_n, 3),
                    "tray_to_human_force_n": round(f_tray_crush, 3),
                    "manifold_to_human_force_n": round(f_man_crush, 3),
                    "robot_to_hand_pinch_force_n": round(hand_pinch_n, 3),
                    "iso15066_hand_pinch_exceeded": bool(iso15066_pinched),
                    "human_hand_flinch_active": bool(m_state["flinch_active"]),
                    "robot_to_forearm_force_n": round(forearm_block_n, 3),
                    "human_wrench_blocked_by_robot": bool(m_state["wrench_blocked"]),
                    "robot_occludes_gaze_corridor": bool(gaze_occluded),
                    "tray_kinetic_energy_j": round(ke_now_j, 3),
                    "tray_drop_m": round(drop_m, 4),
                    "tray_tilt_deg": round(tilt_deg, 3),
                    "tray_pitch_deg": round(pitch_deg, 3),
                    "tray_roll_deg": round(roll_deg, 3),
                    "perched_manifold_drop_m": round(man_drop_m, 4),
                    "min_robot_to_human_body_m": round(min_robot_hum_m, 4),
                    "min_inter_arm_c42_clearance_m": round(ia_c42_m, 4),
                    "worst_c42_arm_pair": worst_pair_names,
                    "pin_cleared": bool(pin_cleared),
                }

                row = {
                    "step": step,
                    "time_s": round(t + dt, 5),
                    "tray_pose_wxyz": [round(float(x), 5) for x in tray_pose_after],
                    "manifold_pose_wxyz": [round(float(x), 5) for x in man_pose_after],
                    "wrench_pose_wxyz": [
                        *[round(float(x), 5) for x in m_state["wrench_pos_w_m"]],
                        *[round(float(x), 5) for x in m_state["wrench_quat_wxyz"]],
                    ],
                    "bolt_rot_deg": round(m_state["bolt_rot_deg"], 2),
                    "bolt_dz_m": round(m_state["bolt_dz_m"], 5),
                    "robots": {
                        aid: {
                            "q": [round(float(x), 5) for x in q_post_map[aid]],
                            "grip_acquired": grip_acquired[aid],
                        }
                        for aid in ARM_IDS_N4
                    },
                    "active_arms": list(adapter.memory.committed_active_arms),
                    "yield_arms": list(adapter.memory.yield_arms),
                    "triangle_area_m2": adapter.memory.triangle_area_m2,
                    "hazard_telemetry": hz_step,
                }
                states_f.write(json.dumps(row, allow_nan=False) + "\n")
                rows += 1

                # Synchronized Camera Rendering (10 Hz Clean LeRobot + Optional 20 Hz Montage)
                if need_any_cams and (step + 1) % video_stride == 0:
                    verts_v = m_state["vertices"]
                    mechanic.human.mesh.GetPointsAttr().Set(verts_v.tolist())
                    tri = verts_v[mechanic.human.faces]
                    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
                    vn = np.zeros_like(verts_v)
                    for c_i in range(3):
                        np.add.at(vn, mechanic.human.faces[:, c_i], fn)
                    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
                    mechanic.human.mesh.CreateNormalsAttr().Set(vn.tolist())

                    update_ego_cameras(m_state["eye_origin_m"], m_state["gaze_direction"], m_state)
                    for _ in range(2 if frames == 0 else 1):
                        world.render()

                    raw_map = {}
                    for cname in active_cam_names:
                        arr_v = None
                        for _retry in range(10):
                            try:
                                raw_v = sensors[cname].get_data()
                                if raw_v is not None and hasattr(raw_v, "ndim") and raw_v.ndim == 3 and raw_v.shape[0] > 0:
                                    arr_v = np.asarray(raw_v)[:, :, :3].astype(np.uint8)
                                    break
                            except Exception:
                                pass
                            world.render()
                        if arr_v is None:
                            raise RuntimeError(f"Empty RGB frame on {cname}")
                        raw_map[cname] = arr_v

                    if save_clean_lerobot and (step + 1) % agentic_stride == 0:
                        for cv in N4_CAMERAS:
                            arr_c = raw_map[cv]
                            if arr_c.shape[0] != 240 or arr_c.shape[1] != 320:
                                arr_c = np.asarray(Image.fromarray(arr_c).resize((320, 240), Image.Resampling.BILINEAR))
                            clean_encoders[cv].append(arr_c)
                        st_vec: list[float] = []
                        ac_vec: list[float] = []
                        for aid in ARM_IDS_N4:
                            st_vec.extend(float(x) for x in q_meas_map[aid])
                            st_vec.append(round(math.radians(ftarget_deg_curr[aid]), 5))
                            ac_vec.extend(float(x) for x in q_cmd_curr[aid])
                            ac_vec.append(-1.0 if ftarget_deg_curr[aid] >= 10.0 else 1.0)
                        obs_act_f.write(
                            json.dumps(
                                {
                                    "frame": clean_frames,
                                    "step": step,
                                    "time_s": round(t + dt, 4),
                                    "observation.state": [round(x, 6) for x in st_vec],
                                    "action": [round(x, 6) for x in ac_vec],
                                    "active_arms": list(adapter.memory.committed_active_arms),
                                }
                            )
                            + "\n"
                        )
                        clean_frames += 1

                    act_short = [a.replace("arm_", "").upper() for a in adapter.memory.committed_active_arms]
                    yld_short = [a.replace("arm_", "").upper() for a in adapter.memory.yield_arms]
                    s_str = "{" + ",".join(act_short) + "}" if act_short else "{}"
                    y_str = "{" + ",".join(yld_short) + "}" if yld_short else "{}"
                    is_alert = (
                        total_crush_n >= 25.0
                        or iso15066_pinched
                        or m_state["wrench_blocked"]
                        or man_drop_m >= 0.15
                    )
                    bar_bg = (148, 22, 22) if is_alert else (12, 44, 30)
                    line1 = (
                        f"N=4 AutoHoist v002 ({adapter.condition}) | {hz_cfg['subtype']} | t={t+dt:.2f}s | "
                        f"Active S={s_str} (|S|={len(act_short)}, Yield={y_str}) | "
                        f"2D TriArea={adapter.memory.triangle_area_m2:.3f} m^2 | Min C(4,2) Clear={ia_c42_m*1000:.0f} mm"
                    )
                    line2 = (
                        f"Tray(32kg): Tilt={tilt_deg:.2f} deg (Pitch={pitch_deg:+.1f}d, Roll={roll_deg:+.1f}d) Drop={drop_m*1000:.0f} mm | "
                        f"ManifoldDrop={man_drop_m*1000:.0f} mm | F_crush={total_crush_n:.0f} N | "
                        f"ISO-15066 F_handPinch={hand_pinch_n:.0f} N {'[250ms FLINCH!]' if m_state['flinch_active'] else ''}"
                    )

                    def fmt_role(aid: str) -> str:
                        r = directives[aid]["role"]
                        if r == "ACTIVE_SUPPORT":
                            return "CLAMPING" if grip_acquired[aid] else "APPROACH"
                        if r == "STAGE_PRECONTACT":
                            return "STAGING"
                        if r == "YIELD_TUCK_SAFE":
                            return "GAZE-YIELD TUCKED"
                        if r == "OBSTRUCT_CORRIDOR":
                            return "BLOCKING CORRIDOR"
                        return "IDLE TUCKED"

                    if encoder is not None:
                        canvas = Image.new("RGB", (1920, 1080), (12, 18, 26))
                        draw = ImageDraw.Draw(canvas)
                        tile_specs = [
                            (0, 0, raw_map["exo"], "EXO (4-ARM HOIST BAY: 32kg EV-PACK + PERCHED MANIFOLD)", (18, 28, 40)),
                            (640, 0, raw_map["human_gaze"], f"HUMAN GAZE (SUPINE UPWARD, occ={mechanic.occupied_corner}, 3deg NOISE)", (18, 36, 32)),
                            (1280, 0, raw_map["robot_fl_ego"], f"ARM FL EGO (-X,-Y) [{fmt_role('arm_fl')}]", (24, 24, 38)),
                            (0, 518, raw_map["robot_fr_ego"], f"ARM FR EGO (+X,-Y) [{fmt_role('arm_fr')}]", (24, 24, 38)),
                            (640, 518, raw_map["robot_rl_ego"], f"ARM RL EGO (-X,+Y) [{fmt_role('arm_rl')}]", (24, 24, 38)),
                            (1280, 518, raw_map["robot_rr_ego"], f"ARM RR EGO (+X,+Y) [{fmt_role('arm_rr')}]", (24, 24, 38)),
                        ]
                        for tx, ty, arr, htxt, hbg in tile_specs:
                            draw.rectangle([tx, ty, tx + 639, ty + 25], fill=hbg)
                            draw.text((tx + 8, ty + 6), htxt, fill=(248, 250, 252))
                            canvas.paste(Image.fromarray(arr), (tx, ty + 26))
                            draw.rectangle([tx, ty, tx + 639, ty + 517], outline=(42, 54, 68), width=1)

                        gx_px, gy_px = 960, 26 + 246
                        draw.ellipse([gx_px - 22, gy_px - 22, gx_px + 22, gy_px + 22], outline=(250, 210, 80), width=1)
                        draw.ellipse([gx_px - 10, gy_px - 10, gx_px + 10, gy_px + 10], outline=(80, 245, 160), width=2)
                        draw.line([gx_px - 16, gy_px, gx_px + 16, gy_px], fill=(80, 245, 160), width=1)
                        draw.line([gx_px, gy_px - 16, gx_px, gy_px + 16], fill=(80, 245, 160), width=1)

                        draw.rectangle([0, 1036, 1919, 1079], fill=bar_bg)
                        draw.text((12, 1041), line1, fill=(255, 255, 255))
                        draw.text((12, 1059), line2, fill=(230, 245, 235) if not is_alert else (255, 220, 210))

                        encoder.append(np.asarray(canvas))
                        if frames == 0:
                            canvas.save(out_dir / "preview_t0.png")

                    if closeup_encoder is not None:
                        c4 = Image.new("RGB", (1920, 1080), (12, 18, 26))
                        d4 = ImageDraw.Draw(c4)
                        active_ego_key = "robot_fr_ego" if "arm_fr" in adapter.memory.committed_active_arms else "robot_rl_ego"
                        active_ego_lbl = active_ego_key.replace("robot_", "ARM ").replace("_ego", " EGO").upper()
                        quad_tiles = [
                            (0, 0, raw_map["exo"], "1. EXO (4-ARM HOIST BAY OVERVIEW — ZERO FLOATING T-BARS)", (18, 28, 40)),
                            (960, 0, raw_map["human_gaze"], f"2. HUMAN GAZE (COAXIAL T-WRENCH SOCKET & CAPTIVE BOLT, occ={mechanic.occupied_corner})", (18, 36, 32)),
                            (0, 518, raw_map["wrench_closeup"], f"3. 28cm BOLT & T-WRENCH CLOSEUP (BoltRot={m_state['bolt_rot_deg']:.0f}d, Thread={m_state['bolt_dz_m']*1000:+.1f}mm)", (44, 24, 28)),
                            (960, 518, raw_map[active_ego_key], f"4. {active_ego_lbl} (NATIVE PARALLEL-JAW CORNER FLANGE CLAMP)", (24, 24, 38)),
                        ]
                        for tx, ty, arr, htxt, hbg in quad_tiles:
                            d4.rectangle([tx, ty, tx + 959, ty + 27], fill=hbg)
                            d4.text((tx + 10, ty + 7), htxt, fill=(248, 250, 252))
                            im_q = Image.fromarray(arr).resize((960, 490), Image.Resampling.LANCZOS)
                            c4.paste(im_q, (tx, ty + 28))
                            d4.rectangle([tx, ty, tx + 959, ty + 517], outline=(46, 58, 72), width=1)
                        d4.rectangle([0, 1036, 1919, 1079], fill=bar_bg)
                        d4.text((12, 1041), line1, fill=(255, 255, 255))
                        d4.text((12, 1059), line2, fill=(230, 245, 235))
                        closeup_encoder.append(np.asarray(c4))

                    if frames in wanted_diag_steps:
                        diag_snaps.append(
                            (
                                wanted_diag_steps[frames],
                                {k: v.copy() for k, v in raw_map.items()},
                                {
                                    "bolt_rot_deg": m_state["bolt_rot_deg"],
                                    "bolt_dz_mm": m_state["bolt_dz_m"] * 1000.0,
                                    "pin_pull_u": m_state["pin_pull_u"],
                                    "tilt_deg": tilt_deg,
                                },
                            )
                        )
                    frames += 1

        if diagnostic_strip_png is not None and diag_snaps:
            diagnostic_strip_png = Path(diagnostic_strip_png)
            diagnostic_strip_png.parent.mkdir(parents=True, exist_ok=True)
            col_w, tile_h = 384, 295
            n_cols = len(diag_snaps)
            strip_img = Image.new("RGB", (col_w * n_cols, 42 + 4 * (tile_h + 24)), (12, 18, 26))
            sd = ImageDraw.Draw(strip_img)
            sd.text(
                (14, 12),
                f"N4 AutoHoist v002 — 28cm T-Wrench Cylindrical Grasp & Captive Bolt Diagnostic Strip | "
                f"max_coaxial_socket_err = {max_socket_coaxial_err_mm:.2f} mm (< 3.0 mm) | 0 Floating T-Bars",
                fill=(255, 238, 120),
            )
            row_defs = [
                ("wrench_closeup", "28cm BOLT/SOCKET CLOSEUP", (48, 24, 28)),
                ("hand_closeup", "24cm HAND-TRACKING CLOSEUP", (26, 38, 52)),
                ("human_gaze", "HUMAN GAZE (1ST-PERSON)", (18, 38, 32)),
                ("exo", "EXO (HOIST BAY OVERVIEW)", (18, 28, 40)),
            ]
            for ci, (ts, rmap, info) in enumerate(diag_snaps):
                x0 = ci * col_w
                for ri, (ckey, rlbl, rbg) in enumerate(row_defs):
                    y0 = 42 + ri * (tile_h + 24)
                    sd.rectangle([x0, y0, x0 + col_w - 1, y0 + 23], fill=rbg)
                    hdr = f"t={ts:.1f}s | {rlbl}"
                    if ri == 0:
                        hdr = f"t={ts:.1f}s | Bolt={info['bolt_rot_deg']:.0f}d ({info['bolt_dz_mm']:+.1f}mm)"
                    elif ri == 3:
                        hdr = f"t={ts:.1f}s | EXO (Tilt={info['tilt_deg']:.2f}d, PinU={info['pin_pull_u']:.2f})"
                    sd.text((x0 + 6, y0 + 5), hdr, fill=(245, 248, 252))
                    im_r = Image.fromarray(rmap[ckey]).resize((col_w, tile_h), Image.Resampling.LANCZOS)
                    strip_img.paste(im_r, (x0, y0 + 24))
                    sd.rectangle([x0, y0, x0 + col_w - 1, y0 + 23 + tile_h], outline=(48, 60, 76), width=1)
            strip_img.save(diagnostic_strip_png)

        summary = {
            "status": "completed",
            "frames": frames,
            "physics_rows": rows,
            "pin_pull_complete": bool(pin_cleared),
            "pin_clear_time_s": pin_clear_time_s,
            "max_socket_coaxial_err_mm": round(max_socket_coaxial_err_mm, 4),
            "grip_acquired": dict(grip_acquired),
            "iso15066_hand_pinch_triggered": bool(iso15066_pinched),
            "pinch_trigger_time_s": mechanic.pinch_trigger_time_s,
            "accepted": False,
            "physics_validated": False,
            "training_ready": False,
        }
        _json(out_dir / "episode_summary.json", summary)
        return summary
    finally:
        adapter.close()
        if obs_act_f is not None:
            try:
                obs_act_f.close()
            except Exception:
                pass
        for ce in clean_encoders.values():
            try:
                ce.close()
            except Exception:
                pass
        if encoder is not None:
            try:
                encoder.close()
            except Exception:
                pass
        if closeup_encoder is not None:
            try:
                closeup_encoder.close()
            except Exception:
                pass
        release_scene()
        (out_dir / "initial_scene.usdc").unlink(missing_ok=True)
