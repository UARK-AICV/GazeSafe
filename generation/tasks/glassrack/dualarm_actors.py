"""Parameterized Multi-Arm UR10 + Robotiq 2F-85 Authoring & Fast World-Frame Sphere/OBB Geometry.

Generalizes `isaac_native.workshop_actors.author_ur10` and `isaac_native.direct_panel_grip.NativeGrip`
to arbitrary `prim_root` (e.g. `'/World/UR10_A'`, `'/World/UR10_B'`) without touching single-arm files.
Also provides <0.1 ms vectorized world-frame sphere & OBB envelopes for:
1) Injecting Arm ¬k into Arm k's `cuRobo` `boxes` collision world (`'other_robot_arm::*'`),
2) 120 Hz inter-arm clearance guard (`d_armA_armB >= 30 mm`), and
3) 120 Hz standby-arm extraction-corridor & human-skin safety guards.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any
import numpy as np
from scipy.spatial.transform import Rotation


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

# Link-local OBB approximations (`center_local_m`, `dims_m`) injected into the other arm's cuRobo `boxes`
_UR10_LINK_LOCAL_OBBS: dict[str, tuple[list[float], list[float]]] = {
    "shoulder_link": ([0.0, 0.0, 0.0], [0.19, 0.19, 0.20]),
    "upper_arm_link": ([-0.306, 0.0, 0.135], [0.68, 0.16, 0.16]),
    "forearm_link": ([-0.286, 0.0, 0.016], [0.63, 0.14, 0.14]),
    "wrist_1_link": ([0.0, 0.0, 0.0], [0.13, 0.13, 0.14]),
    "wrist_2_link": ([0.0, 0.0, 0.0], [0.13, 0.13, 0.14]),
    "wrist_3_link": ([0.0, 0.0, 0.0], [0.12, 0.12, 0.12]),
    "tool0": ([0.0, 0.0, 0.095], [0.095, 0.175, 0.195]),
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
    """Author a complete stock UR10 + Robotiq 2F-85 direct-panel-grip arm under `prim_root`."""
    from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema, Gf
    from isaac_native.ur10_support import JOINTS, initial_link_transforms
    from isaac_native.workshop_actors import apply_ur10_visual_finish
    from isaac_native.robot_grippers import author_manufacturer_gripper
    from isaac_native.direct_panel_grip import author as author_direct_panel_grip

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
        drive.GetMaxForceAttr().Set(330.0 if i < 2 else (150.0 if i == 2 else 56.0))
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


class DualArmNativeGrip:
    """Per-arm NativeGrip reading arm-namespaced contact channels (`robot_a_pad`, `robot_a_second_jaw`)."""

    def __init__(self, stage: Any, arm_tag: str, binding: dict[str, Any], cfg: dict[str, Any], dt: float) -> None:
        from pxr import UsdPhysics

        self.arm_tag = arm_tag  # "robot_a" or "robot_b"
        self.pad_ch = f"{arm_tag}_pad"
        self.jaw2_ch = f"{arm_tag}_second_jaw"
        self.drive = UsdPhysics.DriveAPI(stage.GetPrimAtPath(binding["finger_joint"]), "angular")
        self.cfg = cfg
        self.dt = float(dt)
        self.start: float | None = None
        self.side: str | None = None
        self.acquired: bool = False
        self.loss_s: float = 0.0
        self.record: dict[str, Any] = {}

    def update(
        self,
        arrived: bool,
        side: str | None,
        time_s: float,
        forces: dict[str, dict[str, list[float]]],
        *,
        policy_sign: float | None = None,
    ) -> bool:
        from stage2_recording import EpisodeRejected

        c = self.cfg
        all_forces = [
            float(np.linalg.norm(row.get(ch, [0.0, 0.0, 0.0])))
            for row in forces.values()
            for ch in (self.pad_ch, self.jaw2_ch)
        ]

        def reject(message: str, reason: str) -> None:
            err = EpisodeRejected(f"[{self.arm_tag}] {message}")
            err.evaluation_evidence = dict(
                arm=self.arm_tag,
                time_s=float(time_s),
                reason=reason,
                all_fingertip_contact_n=all_forces,
                limits=dict(c),
                support_cover=side,
                acquired=self.acquired,
                contact_loss_s=self.loss_s,
            )
            raise err

        if max(all_forces, default=0.0) > c["maximum_each_fingertip_contact_n"]:
            reject("Direct panel grip exceeded measured fingertip force limit", "fingertip_force_limit")
        if side != self.side:
            if self.acquired:
                reject("Direct grip target changed after contact acquisition", "acquired_target_changed")
            self.side = side
            self.start = None

        if policy_sign is not None:
            wants_close = bool(float(policy_sign) < 0.0)
            if not arrived and not self.acquired:
                self.start = None
        else:
            wants_close = True

        if wants_close and arrived and side is not None and self.start is None:
            self.start = float(time_s)

        u = 0.0 if self.start is None else float(np.clip((time_s - self.start) / c["close_duration_s"], 0.0, 1.0))
        target = float(c["closed_target_degrees"] * u * u * (3.0 - 2.0 * u))
        self.drive.GetTargetPositionAttr().Set(target)

        current = forces.get(side, {}) if side is not None else {}
        values = [float(np.linalg.norm(current.get(ch, [0.0, 0.0, 0.0]))) for ch in (self.pad_ch, self.jaw2_ch)]
        contact = min(values) >= c["minimum_each_jaw_contact_n"]
        if arrived and self.start is not None and contact:
            self.acquired = True
        self.loss_s = 0.0 if contact else (self.loss_s + self.dt if self.acquired else 0.0)
        if self.loss_s > c["maximum_contact_loss_s"]:
            reject(f"Direct panel grip lost fingertip contact: {values}", "acquired_contact_loss")

        self.record = dict(
            arm=self.arm_tag,
            support_cover=side,
            fingertip_contact_n=values,
            both_fingers_contact=contact,
            acquired=self.acquired,
            contact_loss_s=self.loss_s,
            within_force_limit=True,
            closing_started=self.start is not None,
            closing_start_s=self.start,
            finger_target_degrees=target,
            robot_object_attachment=False,
            policy_sign=None if policy_sign is None else float(policy_sign),
            requested_close=wants_close,
            close_permission=bool(arrived and side is not None),
        )
        return bool(arrived and self.acquired)


def compute_arm_world_spheres(urdf_path: Path, base_m: list[float] | np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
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


def compute_arm_world_obbs(
    urdf_path: Path,
    base_m: list[float] | np.ndarray,
    q: np.ndarray,
    prefix: str,
    inflate_m: float = 0.016,
) -> dict[str, dict[str, list[float]]]:
    """Return posed link OBBs (`pose` XYZ+WXYZ, `dims` XYZ) to inject into the OTHER arm's cuRobo `boxes`."""
    from isaac_native.ur10_support import initial_link_transforms

    fk = initial_link_transforms(urdf_path, np.asarray(q, dtype=float)[:6])
    base_arr = np.asarray(base_m, dtype=float)[:3]
    boxes: dict[str, dict[str, list[float]]] = {}
    for link_name, (loc_c, dims) in _UR10_LINK_LOCAL_OBBS.items():
        mat = fk[link_name]
        rot = mat[:3, :3]
        pos = base_arr + mat[:3, 3] + rot @ np.asarray(loc_c, dtype=float)
        quat_wxyz = np.roll(Rotation.from_matrix(rot).as_quat(), 1).tolist()
        inf_dims = (np.asarray(dims, dtype=float) + 2.0 * float(inflate_m)).tolist()
        boxes[f"{prefix}_{link_name}"] = {"pose": [*pos.tolist(), *quat_wxyz], "dims": inf_dims}
    return boxes


def inter_arm_min_clearance_m(
    urdf_path: Path,
    base_a: list[float] | np.ndarray,
    q_a: np.ndarray,
    base_b: list[float] | np.ndarray,
    q_b: np.ndarray,
) -> float:
    """Compute exact minimum surface-to-surface sphere distance (metres) between Arm A and Arm B."""
    c_a, r_a = compute_arm_world_spheres(urdf_path, base_a, q_a)
    c_b, r_b = compute_arm_world_spheres(urdf_path, base_b, q_b)
    dists = np.linalg.norm(c_a[:, None, :] - c_b[None, :, :], axis=2) - (r_a[:, None] + r_b[None, :])
    return float(np.min(dists))


def arm_corridor_min_clearance_m(
    urdf_path: Path,
    base_m: list[float] | np.ndarray,
    q: np.ndarray,
    corridor_obb: dict[str, Any] | None,
) -> float:
    """Signed distance (metres) from an arm's non-base spheres to an axis-aligned world extraction corridor OBB.
    Negative means the arm intrudes into `forbidden_extraction_corridor_obb`!
    """
    if corridor_obb is None:
        return 9.9
    c, r = compute_arm_world_spheres(urdf_path, base_m, q)
    # Exclude shoulder sphere (`index 0`) fixed at y=+1.08m well behind the bench
    c_use, r_use = c[1:], r[1:]
    center = np.asarray(corridor_obb["center_m"], dtype=float)
    half = np.asarray(corridor_obb["half_extents_m"], dtype=float)
    # Exact point-to-AABB distance minus sphere radius
    delta = np.abs(c_use - center[None, :]) - half[None, :]
    outside = np.linalg.norm(np.maximum(delta, 0.0), axis=1)
    inside = np.minimum(np.max(delta, axis=1), 0.0)
    signed = (outside + inside) - r_use
    return float(np.min(signed))
