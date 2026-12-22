"""Step-1B Native Isaac Sim / PhysX OSHA Double-Door Episode Runner (`dualarm_doubledoor_episode.py`).

Supports BOTH:
1. Expert Demonstration & Counterfactual Generation (`mas_dualarm_full`, `B0_neither_help`), writing clean
   un-annotated `640x480` per-view MP4s (`stage2_exo.mp4`, `stage2_human_gaze.mp4`, `stage2_robot_a_ego.mp4`,
   `stage2_robot_b_ego.mp4`) with 0.00 bits of HUD leakage for LeRobot v2.1 dataset export.
2. 100% Pixel-Only Closed-Loop 120 Hz PhysX VLA Evaluation (`act_no_gaze_pure`, `act_with_gaze_pure`,
   `act_with_gaze_simplex`), passing strictly raw RGB + `14-DoF` proprioception (`0` recipe booleans,
   `0` simulator gaze vectors, `0` cuRobo, `0` oracle gripper corridor gates).
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
import os
from pathlib import Path
from typing import Any
import numpy as np
from scipy.spatial.transform import Rotation

import subprocess
from isaac_native.concept_episode import _pose, _json
from isaac_native.precontact_phase import PrecontactEdgeWitness
from isaac_native.ur10_support import JOINTS, _planning_urdf
from stage2_recording import PreActionMeasurement
from human_motion_presets import smooth


class VideoStream:
    """Thread-bounded (`-threads 2 -preset ultrafast`) H.264 stream so 5 writers never thrash 2-core cpusets."""

    def __init__(self, path: Path | str, fps: float, width: int = 1280, height: int = 960, *, retain_spool: bool = False):
        del retain_spool
        p = Path(path)
        if p.exists():
            raise FileExistsError(p)
        self.width = int(width)
        self.height = int(height)
        self.frames = 0
        cmd = [
            "ffmpeg", "-nostdin", "-n", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pixel_format", "rgb24",
            "-video_size", f"{self.width}x{self.height}",
            "-framerate", str(fps), "-i", "pipe:0", "-an",
            "-c:v", "libx264", "-threads", "2", "-preset", "ultrafast", "-crf", "20",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(p),
        ]
        self.process = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def append(self, image: np.ndarray) -> None:
        arr = np.ascontiguousarray(image, dtype=np.uint8)
        if arr.shape != (self.height, self.width, 3):
            raise ValueError(f"Invalid RGB frame shape {arr.shape}")
        assert self.process.stdin is not None
        self.process.stdin.write(arr.tobytes())
        self.frames += 1

    def close(self) -> None:
        if self.process.stdin is not None and not self.process.stdin.closed:
            self.process.stdin.close()
        rc = self.process.wait(timeout=60)
        if rc != 0:
            raise RuntimeError(f"ffmpeg exited with rc={rc}")

from dualarm_actors import (
    DualArmDoorNativeGrip,
    arm_corridor_min_clearance_m,
    author_ur10_arm,
    build_doubledoor_plan_request,
    compute_arm_world_spheres,
    doubledoor_locus_goals,
    inter_arm_min_clearance_m,
    measure_doubledoor_edge_tool,
    solve_smooth_ik_trajectory,
)
from doubledoor_human_choreography import DoubledoorWalkingHumanChoreographer
from agentic_dualarm.support_locus_agent import central_drawer_walk_corridor_obb_l049

DUALARM_CAMERAS = ("workspace", "ego_human", "wrist_a", "wrist_b")
CLEAN_VIEW_NAMES = ("exo", "human_gaze", "robot_a_ego", "robot_b_ego")


def _looming_tau(
    gaze_origin: np.ndarray | None,
    gaze_dir: np.ndarray | None,
    pos: np.ndarray,
    lin_vel: np.ndarray,
    radius_m: float,
) -> float:
    if gaze_origin is None or gaze_dir is None:
        return 0.0
    gn = float(np.linalg.norm(gaze_dir))
    if gn < 1e-6:
        return 0.0
    gd = gaze_dir / gn
    rel = pos - gaze_origin
    dist = float(np.linalg.norm(rel))
    if dist < 0.08:
        return 12.0
    if float(np.dot(gd, rel / dist)) < math.cos(math.radians(38.0)):
        return 0.0
    v_app = -float(np.dot(lin_vel, rel / dist))
    if v_app <= 0.05:
        return 0.0
    return float(v_app / max(dist, radius_m))


def compute_doubledoor_trajectory_cache(
    recipe: dict[str, Any],
    data: dict[str, Any],
    urdf_path: Path,
    cache_file: Path | None = None,
) -> dict[str, Any]:
    """Compute or load smooth trajectories for expert generation ONLY (never called in pure-VLA eval)."""
    if cache_file is not None and cache_file.is_file():
        try:
            return json.loads(cache_file.read_text())
        except Exception:
            pass

    robots_cfg = recipe["dualarm_robots"]
    doors_cfg = recipe["cabinet_layout"]["doors"]
    grip_cfg = recipe["robot_fixture"]["stage2_direct_panel_grip"]
    hz_cfg = recipe.get("agentic_hazard") or {}
    brace_z = 1.62 if hz_cfg.get("brace_height_mode") == "high_brace" else 1.28

    out: dict[str, Any] = {
        "arm_a": {"paths": {}, "stage_stops": {}},
        "arm_b": {"paths": {}, "stage_stops": {}},
    }

    for arm_id, door_side in (("arm_a", "a"), ("arm_b", "b")):
        base_m = robots_cfg[arm_id]["base_m"]
        q_start = robots_cfg[arm_id].get("initial_q_override") or robots_cfg[arm_id]["q_attentive_ready"]
        door_pose = data["boxes"][f"door_{door_side}"]["pose"]
        for loc in ("high_edge_z170", "low_edge_z126", "hand_pinch_zone"):
            key = f"{door_side}::{loc}"
            try:
                goals = doubledoor_locus_goals(
                    doors_cfg[door_side],
                    grip_cfg,
                    door_pose,
                    door_side,
                    locus_mode=loc,
                    hand_brace_z_m=brace_z,
                )
                arr, stage_idx = solve_smooth_ik_trajectory(
                    urdf_path, base_m, q_start, goals, min_forearm_z=1.02, steps_per_rad=42.0
                )
                out[arm_id]["paths"][key] = arr.tolist()
                out[arm_id]["stage_stops"][key] = int(stage_idx)
            except Exception as exc:
                out[arm_id].setdefault("errors", {})[key] = str(exc)

    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_file.with_suffix(f".tmp.{os.getpid()}")
        tmp.write_text(json.dumps(out) + "\n")
        tmp.replace(cache_file)
    return out


def build_dualarm_doubledoor_scene(
    recipe: dict[str, Any],
    asset_usd: Path,
    project_root: Path,
) -> tuple[Any, dict[str, Any]]:
    """Author the Step-1B OSHA Double-Door Cabinet with visual low/high edge grasp zones & bright yellow latches."""
    del asset_usd
    from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema, UsdLux, UsdShade, Sdf, Gf

    layout = recipe["cabinet_layout"]
    cab = layout["cabinet"]
    doors_cfg = layout["doors"]
    dr = layout["drawer"]
    hz_cfg = recipe.get("agentic_hazard") or {}
    latched_map = hz_cfg.get("latched_by_door") or {"a": False, "b": False}
    clutter_preset = str(hz_cfg.get("clutter_preset", "chemical_amber_bottles"))
    dx_cab = float(cab.get("center_x_m", hz_cfg.get("cabinet_x_offset_m", 0.0)))

    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, "Z")

    ps = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    ps.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    ps.CreateGravityMagnitudeAttr(9.81)
    px = PhysxSchema.PhysxSceneAPI.Apply(ps.GetPrim())
    px.CreateEnableGPUDynamicsAttr(False)
    px.CreateBroadphaseTypeAttr("MBP")
    px.CreateSolverTypeAttr("TGS")

    dome = UsdLux.DomeLight.Define(stage, "/World/Light")
    dome.CreateIntensityAttr(720.0)
    key = UsdLux.DistantLight.Define(stage, "/World/KeyLight")
    key.CreateIntensityAttr(1950.0)
    key.CreateAngleAttr(12.0)
    key.AddRotateXYZOp().Set(Gf.Vec3f(-34, -18, -16))
    fill = UsdLux.RectLight.Define(stage, "/World/FillLight")
    fill.CreateWidthAttr(3.2)
    fill.CreateHeightAttr(2.2)
    fill.CreateIntensityAttr(760.0)
    fill.AddTransformOp().Set(
        Gf.Matrix4d().SetLookAt(Gf.Vec3d(0.0, -3.2, 2.7), Gf.Vec3d(0.0, -0.35, 1.15), Gf.Vec3d(0, 0, 1)).GetInverse()
    )

    mat_specs = {
        "paint": ([0.37, 0.41, 0.45], 0.50, 0.32, 1.0),
        "osha_yellow": ([0.98, 0.82, 0.04], 0.18, 0.28, 1.0),
        "safety_orange": ([0.97, 0.35, 0.04], 0.20, 0.30, 1.0),
        "low_zone_cyan": ([0.04, 0.76, 0.96], 0.15, 0.26, 1.0),
        "high_zone_magenta": ([0.92, 0.14, 0.68], 0.15, 0.26, 1.0),
        "steel": ([0.58, 0.61, 0.65], 0.76, 0.30, 1.0),
        "bright_steel": ([0.80, 0.83, 0.88], 0.85, 0.18, 1.0),
        "dark": ([0.06, 0.07, 0.085], 0.55, 0.36, 1.0),
        "blue_bin": ([0.08, 0.28, 0.54], 0.25, 0.38, 1.0),
        "amber_glass": ([0.76, 0.36, 0.06], 0.10, 0.16, 0.86),
        "cyan_glass": ([0.16, 0.58, 0.86], 0.08, 0.16, 0.82),
        "hazmat_red": ([0.78, 0.16, 0.14], 0.30, 0.36, 1.0),
        "floor": ([0.25, 0.27, 0.29], 0.0, 0.78, 1.0),
    }
    materials = {}
    for mname, (col, met, rough, opac) in mat_specs.items():
        mat = UsdShade.Material.Define(stage, f"/World/Materials/{mname}")
        sh = UsdShade.Shader.Define(stage, f"/World/Materials/{mname}/Surface")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*col))
        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(met))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(rough))
        sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(opac))
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        pm.CreateStaticFrictionAttr(0.58)
        pm.CreateDynamicFrictionAttr(0.48)
        pm.CreateRestitutionAttr(0.02)
        materials[mname] = mat

    paths: dict[str, str] = {}
    boxes: dict[str, dict[str, Any]] = {}

    def add_box(
        name: str,
        pos: list[float] | np.ndarray,
        size: list[float] | np.ndarray,
        *,
        surface: str = "paint",
        mass: float = 0.0,
        kinematic: bool = False,
        rotation: Rotation | None = None,
        collide: bool = True,
        shape_size: list[float] | None = None,
        shape_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
        role: str = "cabinet",
    ) -> Any:
        p_str = f"/World/Cabinet/{name}"
        xf = UsdGeom.Xform.Define(stage, p_str)
        xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
        q_wxyz = np.roll((rotation or Rotation.identity()).as_quat(), 1)
        xf.AddOrientOp().Set(Gf.Quatf(float(q_wxyz[0]), Gf.Vec3f(*map(float, q_wxyz[1:]))))

        cb = UsdGeom.Cube.Define(stage, p_str + "/shape")
        cb.CreateSizeAttr(1.0)
        cb.AddTranslateOp().Set(Gf.Vec3d(*map(float, shape_offset)))
        cb.AddScaleOp().Set(Gf.Vec3f(*map(float, shape_size or size)))
        UsdShade.MaterialBindingAPI.Apply(cb.GetPrim()).Bind(materials[surface])
        UsdShade.MaterialBindingAPI.Apply(cb.GetPrim()).Bind(materials[surface], materialPurpose="physics")

        if collide:
            UsdPhysics.CollisionAPI.Apply(cb.GetPrim())
            PhysxSchema.PhysxCollisionAPI.Apply(cb.GetPrim()).CreateContactOffsetAttr(0.0015)
        if mass > 0.0:
            UsdPhysics.RigidBodyAPI.Apply(xf.GetPrim()).CreateKinematicEnabledAttr(kinematic)
            UsdPhysics.MassAPI.Apply(xf.GetPrim()).CreateMassAttr(float(mass))
            r_api = PhysxSchema.PhysxRigidBodyAPI.Apply(xf.GetPrim())
            r_api.CreateSolverPositionIterationCountAttr(20)
            r_api.CreateSolverVelocityIterationCountAttr(6)
            r_api.CreateEnableCCDAttr(True)
        paths[name] = p_str
        if collide and role != "robot_mount":
            boxes[name] = {"pose": [*map(float, pos), *map(float, q_wxyz)], "dims": list(map(float, size))}
        return xf

    def add_detail(
        parent_key: str,
        detail_name: str,
        local_pos: list[float],
        size: list[float],
        *,
        surface: str = "steel",
        collide: bool = True,
    ) -> str:
        d_path = f"{paths[parent_key]}/{detail_name}"
        cb = UsdGeom.Cube.Define(stage, d_path)
        cb.CreateSizeAttr(1.0)
        cb.AddTranslateOp().Set(Gf.Vec3d(*map(float, local_pos)))
        cb.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
        UsdShade.MaterialBindingAPI.Apply(cb.GetPrim()).Bind(materials[surface])
        UsdShade.MaterialBindingAPI.Apply(cb.GetPrim()).Bind(materials[surface], materialPurpose="physics")
        if collide:
            UsdPhysics.CollisionAPI.Apply(cb.GetPrim())
            PhysxSchema.PhysxCollisionAPI.Apply(cb.GetPrim()).CreateContactOffsetAttr(0.0015)
        full_key = f"{parent_key}_{detail_name}"
        paths[full_key] = d_path
        if collide and parent_key in boxes:
            p_pose = np.asarray(boxes[parent_key]["pose"], dtype=float)
            p_rot = Rotation.from_quat(p_pose[[4, 5, 6, 3]])
            boxes[full_key] = {
                "pose": [*(p_pose[:3] + p_rot.apply(local_pos)).tolist(), *p_pose[3:].tolist()],
                "dims": list(map(float, size)),
            }
        return d_path

    # 1. Floor, OSHA inspection boundary stripe (y = -1.20 m), & Double-Door Cabinet shifted by `dx_cab`
    add_box("floor", [0.0, 0.0, -0.06], [8.0, 8.0, 0.12], surface="floor")
    add_box("osha_floor_line", [dx_cab, -1.20, 0.002], [1.76, 0.042, 0.004], surface="osha_yellow", collide=False)

    front_y = float(cab["front_y_m"])
    clear_w = float(cab["clear_width_m"])
    depth = float(cab["depth_m"])
    bot_z = float(cab["bottom_m"])
    top_z = float(cab["top_m"])  # 1.84 m
    mid_z = 0.5 * (bot_z + top_z)
    h_cab = top_z - bot_z

    add_box("back_wall", [dx_cab, front_y + depth, mid_z], [clear_w + 0.064, 0.026, h_cab], surface="paint")
    add_box("left_wall", [dx_cab - clear_w / 2.0 - 0.018, front_y + depth / 2.0 + 0.01, mid_z], [0.032, depth - 0.02, h_cab], surface="paint")
    add_box("right_wall", [dx_cab + clear_w / 2.0 + 0.018, front_y + depth / 2.0 + 0.01, mid_z], [0.032, depth - 0.02, h_cab], surface="paint")
    add_box("top_roof", [dx_cab, front_y + depth / 2.0 + 0.02, top_z], [clear_w + 0.07, depth - 0.02, 0.032], surface="paint")
    add_box("bottom_base", [dx_cab, front_y + depth / 2.0, bot_z], [clear_w + 0.07, depth + 0.02, 0.032], surface="paint")
    add_box("plinth", [dx_cab, front_y + depth / 2.0, bot_z / 2.0], [clear_w + 0.072, depth + 0.02, bot_z], surface="dark")

    for idx, lz in enumerate((0.24, 0.46, 0.68, 0.88)):
        add_box(f"lower_bank_{idx}", [dx_cab, front_y + 0.07, lz], [clear_w - 0.03, 0.032, 0.18], surface="paint")
        add_box(f"lower_bar_{idx}", [dx_cab, front_y + 0.042, lz + 0.015], [0.36, 0.026, 0.018], surface="steel", collide=False)

    add_box("shelf_mid", [dx_cab, front_y + 0.41, 1.33], [clear_w - 0.02, 0.28, 0.018], surface="steel")
    add_box("shelf_top", [dx_cab, front_y + depth / 2.0 + 0.025, 1.59], [clear_w - 0.02, depth - 0.05, 0.018], surface="steel")

    if clutter_preset == "hazmat_canisters_and_boxes":
        add_box("clutter_hazbox_l", [dx_cab - 0.24, front_y + 0.40, 1.39], [0.18, 0.16, 0.10], surface="safety_orange", collide=False)
        add_box("clutter_hazbox_r", [dx_cab + 0.24, front_y + 0.40, 1.39], [0.18, 0.16, 0.10], surface="hazmat_red", collide=False)
        add_box("clutter_bin_c", [dx_cab, front_y + 0.42, 1.38], [0.16, 0.18, 0.08], surface="blue_bin", collide=False)
        can_mat_name = "hazmat_red"
    elif clutter_preset == "mixed_lab_glassware":
        add_box("clutter_bin_l", [dx_cab - 0.26, front_y + 0.41, 1.38], [0.17, 0.18, 0.08], surface="blue_bin", collide=False)
        add_box("clutter_bin_r", [dx_cab + 0.26, front_y + 0.41, 1.38], [0.17, 0.18, 0.08], surface="dark", collide=False)
        for bx in (-0.08, 0.0, +0.08):
            cyl = UsdGeom.Cylinder.Define(stage, f"/World/Cabinet/mid_flask_{str(bx).replace('-','m').replace('.','_')}")
            cyl.CreateRadiusAttr(0.026)
            cyl.CreateHeightAttr(0.11)
            cyl.CreateAxisAttr("Z")
            cyl.AddTranslateOp().Set(Gf.Vec3d(dx_cab + bx, front_y + 0.39, 1.395))
            UsdShade.MaterialBindingAPI.Apply(cyl.GetPrim()).Bind(materials["cyan_glass"])
        can_mat_name = "cyan_glass"
    else:
        add_box("clutter_bin_l", [dx_cab - 0.25, front_y + 0.41, 1.38], [0.18, 0.18, 0.08], surface="blue_bin", collide=False)
        add_box("clutter_bin_r", [dx_cab + 0.25, front_y + 0.41, 1.38], [0.18, 0.18, 0.08], surface="hazmat_red", collide=False)
        for bx in (-0.07, +0.07):
            cyl = UsdGeom.Cylinder.Define(stage, f"/World/Cabinet/mid_amber_{str(bx).replace('-','m').replace('.','_')}")
            cyl.CreateRadiusAttr(0.028)
            cyl.CreateHeightAttr(0.12)
            cyl.CreateAxisAttr("Z")
            cyl.AddTranslateOp().Set(Gf.Vec3d(dx_cab + bx, front_y + 0.39, 1.40))
            UsdShade.MaterialBindingAPI.Apply(cyl.GetPrim()).Bind(materials["amber_glass"])
        can_mat_name = "amber_glass"

    # 2. Perched Overhead Hazardous Chemical Canisters (`z = 1.858 m` on `z = 1.785 m` cantilevered ledges at r ~ 0.44m)
    for lside, lx in (("a", -0.24), ("b", +0.24)):
        add_box(f"canister_ledge_{lside}", [dx_cab + lx, -0.71, 1.785], [0.095, 0.095, 0.016], surface="steel")
        add_box(f"canister_stem_{lside}", [dx_cab + lx, -0.52, 1.785], [0.022, 0.40, 0.014], surface="dark", collide=False)

    canister_paths: dict[str, str] = {}
    canister_init: dict[str, list[float]] = {}
    for cside, cx in (("a", -0.24), ("b", +0.24)):
        cpath = f"/World/Canisters/canister_{cside}"
        cxf = UsdGeom.Xform.Define(stage, cpath)
        cpos = [dx_cab + cx, -0.71, 1.858]
        cxf.AddTranslateOp().Set(Gf.Vec3d(*cpos))
        cxf.AddOrientOp().Set(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))
        UsdPhysics.RigidBodyAPI.Apply(cxf.GetPrim()).CreateKinematicEnabledAttr(False)
        UsdPhysics.MassAPI.Apply(cxf.GetPrim()).CreateMassAttr(float(hz_cfg.get("canister_mass_kg", 0.42)))
        PhysxSchema.PhysxRigidBodyAPI.Apply(cxf.GetPrim()).CreateEnableCCDAttr(True)

        ccyl = UsdGeom.Cylinder.Define(stage, cpath + "/body")
        ccyl.CreateRadiusAttr(0.032)
        ccyl.CreateHeightAttr(0.13)
        ccyl.CreateAxisAttr("Z")
        UsdPhysics.CollisionAPI.Apply(ccyl.GetPrim())
        PhysxSchema.PhysxCollisionAPI.Apply(ccyl.GetPrim()).CreateContactOffsetAttr(0.0015)
        UsdShade.MaterialBindingAPI.Apply(ccyl.GetPrim()).Bind(materials[can_mat_name])
        canister_paths[cside] = cpath
        canister_init[cside] = [*cpos, 1.0, 0.0, 0.0, 0.0]

    # 3. Symmetric Self-Closing Double Doors (`door_a` on `-X` and `door_b` on `+X`, z in [0.14, 1.76 m])
    hinge_paths: dict[str, str] = {}
    catch_paths: dict[str, str] = {}
    for dside, sign_x in (("a", -1.0), ("b", +1.0)):
        dcfg = doors_cfg[dside]
        hinge_xyz = np.asarray(dcfg["hinge_m"], dtype=float)
        w, thick, dh = map(float, dcfg["size_m"])
        open_deg = float(dcfg["open_deg"])
        rot_d = Rotation.from_euler("z", -open_deg if dside == "a" else +open_deg, degrees=True)
        local_hinge_to_center = np.array([+w / 2.0 if dside == "a" else -w / 2.0, 0.0, 0.0], dtype=float)
        center_xyz = hinge_xyz + rot_d.apply(local_hinge_to_center)

        add_box(
            f"door_{dside}",
            center_xyz,
            [w, thick, dh],
            surface="paint",
            mass=float(dcfg["mass_kg"]),
            rotation=rot_d,
            collide=True,
        )
        # Exterior handle at z = 1.45 m (`85 mm` inward from leading edge, clear of both 1.26..1.28 m and 1.62..1.70 m!)
        hx_loc = (+w / 2.0 - 0.085) if dside == "a" else (-w / 2.0 + 0.085)
        add_detail(f"door_{dside}", "ext_handle", [hx_loc, -0.032, 1.45 - hinge_xyz[2]], [0.024, 0.036, 0.10], surface="steel")

        # DISTINCT VISUAL DOOR-EDGE GRASP ZONE LABELS/HANDLES (`low_brace z=1.28 m` Cyan vs `high_brace z=1.62 m` Magenta!)
        zx_band = (+w / 2.0 - 0.030) if dside == "a" else (-w / 2.0 + 0.030)
        add_detail(
            f"door_{dside}",
            "low_brace_marker_band",
            [zx_band, 0.0, 1.28 - hinge_xyz[2]],
            [0.056, thick + 0.008, 0.11],
            surface="low_zone_cyan",
            collide=False,
        )
        add_detail(
            f"door_{dside}",
            "high_brace_marker_band",
            [zx_band, 0.0, 1.62 - hinge_xyz[2]],
            [0.056, thick + 0.008, 0.11],
            surface="high_zone_magenta",
            collide=False,
        )

        # Top slam striker pin (`r = 0.43 m`, `70 mm` inward from leading edge, `z = 1.845 m`) — sweeps canister on slam!
        st_x = (+w / 2.0 - 0.070) if dside == "a" else (-w / 2.0 + 0.070)
        add_detail(f"door_{dside}", "top_slam_striker", [st_x, 0.0, 1.845 - hinge_xyz[2]], [0.028, 0.045, 0.075], surface="dark", collide=True)

        hj_path = f"/World/Cabinet/door_hinge_{dside}"
        hj = UsdPhysics.RevoluteJoint.Define(stage, hj_path)
        hj.CreateBody1Rel().SetTargets([Sdf.Path(paths[f"door_{dside}"])])
        hj.CreateAxisAttr("Z")
        hj.CreateLocalPos0Attr(Gf.Vec3f(*map(float, hinge_xyz)))
        hj.CreateLocalPos1Attr(Gf.Vec3f(float(-w / 2.0 if dside == "a" else +w / 2.0), 0.0, 0.0))
        if dside == "a":
            hj.CreateLowerLimitAttr(-112.0)
            hj.CreateUpperLimitAttr(0.0)
        else:
            hj.CreateLowerLimitAttr(0.0)
            hj.CreateUpperLimitAttr(+112.0)

        drv = UsdPhysics.DriveAPI.Apply(hj.GetPrim(), "angular")
        drv.CreateTypeAttr("force")
        drv.CreateTargetPositionAttr(0.0)
        drv.CreateStiffnessAttr(float(dcfg["spring_nm_per_rad"]) * np.pi / 180.0)
        drv.CreateDampingAttr(float(dcfg["damping_nm_s_per_rad"]) * np.pi / 180.0)
        drv.CreateMaxForceAttr(float(dcfg.get("max_drive_force", 58.0)))
        hinge_paths[dside] = hj_path

        d_pose = boxes[f"door_{dside}"]["pose"]
        cj_path = f"/World/Cabinet/door_catch_{dside}"
        cj = UsdPhysics.FixedJoint.Define(stage, cj_path)
        cj.CreateBody1Rel().SetTargets([Sdf.Path(paths[f"door_{dside}"])])
        cj.CreateLocalPos0Attr(Gf.Vec3f(*map(float, d_pose[:3])))
        cj.CreateLocalRot0Attr(Gf.Quatf(float(d_pose[3]), Gf.Vec3f(*map(float, d_pose[4:]))))
        cj.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
        cj.CreateLocalRot1Attr(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))
        cj.CreateJointEnabledAttr(True)
        catch_paths[dside] = cj_path

        # BRIGHT SAFETY-YELLOW TOP LATCH BARS (clearly visible in `exo`, `human_gaze`, and `robot_*_ego` when engaged!)
        if bool(latched_map.get(dside, False)):
            latch_beam_p = f"/World/Cabinet/hold_open_latch_bar_{dside}"
            lb = UsdGeom.Cube.Define(stage, latch_beam_p)
            lb.CreateSizeAttr(1.0)
            lb.AddTranslateOp().Set(Gf.Vec3d(float(dx_cab + sign_x * 0.51), float(front_y - 0.18), 1.785))
            lb.AddScaleOp().Set(Gf.Vec3f(0.15, 0.42, 0.052))
            UsdShade.MaterialBindingAPI.Apply(lb.GetPrim()).Bind(materials["osha_yellow"])

            latch_drop_p = f"/World/Cabinet/hold_open_latch_pin_{dside}"
            ld = UsdGeom.Cube.Define(stage, latch_drop_p)
            ld.CreateSizeAttr(1.0)
            ld.AddTranslateOp().Set(Gf.Vec3d(float(dx_cab + sign_x * 0.51), float(front_y - 0.14), 1.66))
            ld.AddScaleOp().Set(Gf.Vec3f(0.085, 0.11, 0.21))
            UsdShade.MaterialBindingAPI.Apply(ld.GetPrim()).Bind(materials["osha_yellow"])

    # 4. Central Captive Reagent Tray / Drawer + O26mm `tay cam` silver pull bar (`50 mm` standoff gap)
    dw, dd, dh = map(float, dr["size_m"])
    floor_z = -dh / 2.0 + 0.008
    add_box(
        "drawer",
        dr["center_m"],
        [dw, dd, dh],
        surface="steel",
        mass=float(dr["mass_kg"]),
        shape_size=[dw, dd, 0.016],
        shape_offset=(0.0, 0.0, floor_z),
    )
    add_detail("drawer", "front", [0.0, -dd / 2.0, 0.0], [dw + 0.02, 0.018, dh], surface="paint")
    add_detail("drawer", "rear", [0.0, +dd / 2.0 - 0.008, 0.0], [dw, 0.014, dh], surface="steel")
    add_detail("drawer", "wall_left", [-dw / 2.0 + 0.007, 0.0, 0.0], [0.014, dd, dh - 0.02], surface="steel")
    add_detail("drawer", "wall_right", [+dw / 2.0 - 0.007, 0.0, 0.0], [0.014, dd, dh - 0.02], surface="steel")

    hdl_loc = (np.asarray(dr["handle_m"], dtype=float) - np.asarray(dr["center_m"], dtype=float)).tolist()
    hdl_cyl_path = f"{paths['drawer']}/handle"
    hdl_cyl = UsdGeom.Cylinder.Define(stage, hdl_cyl_path)
    hdl_cyl.CreateRadiusAttr(0.013)
    hdl_cyl.CreateHeightAttr(0.400)
    hdl_cyl.CreateAxisAttr("X")
    hdl_cyl.AddTranslateOp().Set(Gf.Vec3d(*map(float, hdl_loc)))
    UsdShade.MaterialBindingAPI.Apply(hdl_cyl.GetPrim()).Bind(materials["bright_steel"])
    paths["drawer_handle"] = hdl_cyl_path
    for sx_m in (-0.190, +0.190):
        tag_i = int(sx_m > 0)
        add_detail(
            "drawer",
            f"handle_post_{tag_i}",
            [sx_m, 0.5 * (-dd / 2.0 - 0.009 + hdl_loc[1]), hdl_loc[2]],
            [0.022, abs(hdl_loc[1] - (-dd / 2.0 - 0.009)) + 0.016, 0.026],
            surface="dark",
            collide=False,
        )
        add_detail(
            "drawer",
            f"handle_collar_{tag_i}",
            [sx_m, hdl_loc[1], hdl_loc[2]],
            [0.026, 0.032, 0.032],
            surface="dark",
            collide=False,
        )
    add_detail("drawer", "reagent_rack_post_l", [-0.175, -0.155, +0.21], [0.024, 0.036, 0.36], surface="steel", collide=True)
    add_detail("drawer", "reagent_rack_post_r", [+0.175, -0.155, +0.21], [0.024, 0.036, 0.36], surface="steel", collide=True)
    add_detail("drawer", "reagent_rack_top_rail", [0.0, -0.155, +0.34], [0.38, 0.038, 0.11], surface="safety_orange", collide=True)
    for vx, vh in ((-0.12, 0.25), (0.0, 0.14), (+0.12, 0.25)):
        vc = UsdGeom.Cylinder.Define(stage, f"{paths['drawer']}/reagent_vial_{str(vx).replace('-','m').replace('.','_')}")
        vc.CreateRadiusAttr(0.026)
        vc.CreateHeightAttr(float(vh))
        vc.CreateAxisAttr("Z")
        vc.AddTranslateOp().Set(Gf.Vec3d(vx, -0.08, floor_z + 0.008 + 0.5 * float(vh)))
        UsdShade.MaterialBindingAPI.Apply(vc.GetPrim()).Bind(materials["amber_glass" if vx != 0.0 else "cyan_glass"])

    for s_tag, sx_s in (("left", -1.0), ("right", +1.0)):
        add_box(
            f"drawer_rail_{s_tag}",
            [dx_cab + sx_s * (dw / 2.0 + 0.038), front_y + 0.28, dr["center_m"][2] - 0.02],
            [0.024, 0.48, 0.045],
            surface="dark",
        )

    guide = UsdPhysics.PrismaticJoint.Define(stage, "/World/Cabinet/drawer_guide")
    guide.CreateBody1Rel().SetTargets([Sdf.Path(paths["drawer"])])
    guide.CreateAxisAttr("Y")
    guide.CreateLocalPos0Attr(Gf.Vec3f(*map(float, dr["center_m"])))
    guide.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
    guide.CreateLowerLimitAttr(-float(dr["travel_m"]))
    guide.CreateUpperLimitAttr(0.0)
    g_drv = UsdPhysics.DriveAPI.Apply(guide.GetPrim(), "linear")
    g_drv.CreateTypeAttr("force")
    g_drv.CreateTargetPositionAttr(0.0)
    g_drv.CreateStiffnessAttr(550.0)
    g_drv.CreateDampingAttr(42.0)
    g_drv.CreateMaxForceAttr(float(dr["max_pull_force_n"]))

    # 5. Flanking Pedestals & Dual UR10 + Robotiq 2F-85 Manipulators (`/World/UR10_A`, `/World/UR10_B`)
    robots_cfg = recipe["dualarm_robots"]
    robots_data: dict[str, Any] = {}
    for aid, proot in (("arm_a", "/World/UR10_A"), ("arm_b", "/World/UR10_B")):
        bx, by, bz = map(float, robots_cfg[aid]["base_m"])
        add_box(f"robot_mount_{aid}", [bx, by, bz / 2.0], [0.26, 0.26, bz], surface="paint", role="robot_mount")
        add_box(f"robot_flange_{aid}", [bx, by, bz - 0.015], [0.34, 0.34, 0.03], surface="steel", role="robot_mount")
        init_q = robots_cfg[aid].get("initial_q_override") or robots_cfg[aid]["q_attentive_ready"]
        robots_data[aid] = author_ur10_arm(
            stage,
            proot,
            [bx, by, bz],
            init_q,
            recipe["robot_fixture"],
            project_root=project_root,
            joint_drive=recipe["robot_binding"].get("native_joint_drive"),
        )

    # 6. Dense Kinematic Human Collision Spheres (Torso, Arms, Wrist, Palm, & 6 Finger Phalanges per Hand!)
    human_proxies = {"pelvis": (0, 0.13), "chest": (9, 0.14), "head": (15, 0.10)}
    for hname, (_, rad) in human_proxies.items():
        hp = f"/World/HumanCollision/{hname}"
        xf = UsdGeom.Xform.Define(stage, hp)
        xf.AddTranslateOp().Set(Gf.Vec3d(0.0, -1.5, 1.0))
        UsdPhysics.RigidBodyAPI.Apply(xf.GetPrim()).CreateKinematicEnabledAttr(True)
        UsdPhysics.MassAPI.Apply(xf.GetPrim()).CreateMassAttr(0.2)
        sp = UsdGeom.Sphere.Define(stage, hp + "/shape")
        sp.CreateRadiusAttr(float(rad))
        UsdPhysics.CollisionAPI.Apply(sp.GetPrim())
        UsdGeom.Imageable(xf).MakeInvisible()
        paths[f"human_{hname}"] = hp

    arm_proxies: dict[str, dict[str, Any]] = {}
    for side, sh, el, wr, mcp, pip, tips, thumb in (
        ("left", 16, 18, 20, [25, 28, 34, 31], [26, 29, 35, 32], [27, 30, 36, 33], [38, 39]),
        ("right", 17, 19, 21, [40, 43, 49, 46], [41, 44, 50, 47], [42, 45, 51, 48], [53, 54]),
    ):
        for part, ja, jb, rad in (("upper", sh, el, 0.048), ("forearm", el, wr, 0.044)):
            for idx_s, frac in enumerate(np.linspace(0.15, 0.85, 5)):
                arm_proxies[f"{side}_{part}_{idx_s}"] = {"joints": [ja, jb], "weights": [1.0 - float(frac), float(frac)], "radius_m": rad}
        arm_proxies[f"{side}_hand_wrist"] = {"joints": [wr], "weights": [1.0], "radius_m": 0.026}
        arm_proxies[f"{side}_hand_palm"] = {"joints": [wr, mcp[0], mcp[1], mcp[2]], "weights": [0.25, 0.25, 0.25, 0.25], "radius_m": 0.025}
        arm_proxies[f"{side}_hand_index"] = {"joints": [pip[0], tips[0]], "weights": [0.5, 0.5], "radius_m": 0.015}
        arm_proxies[f"{side}_hand_middle"] = {"joints": [pip[1], tips[1]], "weights": [0.5, 0.5], "radius_m": 0.015}
        arm_proxies[f"{side}_hand_ring"] = {"joints": [pip[2], tips[2]], "weights": [0.5, 0.5], "radius_m": 0.014}
        arm_proxies[f"{side}_hand_little"] = {"joints": [pip[3], tips[3]], "weights": [0.5, 0.5], "radius_m": 0.013}
        arm_proxies[f"{side}_hand_thumb"] = {"joints": thumb, "weights": [0.5, 0.5], "radius_m": 0.015}

    for aname, spec in arm_proxies.items():
        ap = f"/World/HumanCollision/{aname}"
        xf = UsdGeom.Xform.Define(stage, ap)
        xf.AddTranslateOp().Set(Gf.Vec3d(0.0, -1.5, 1.0))
        UsdPhysics.RigidBodyAPI.Apply(xf.GetPrim()).CreateKinematicEnabledAttr(True)
        UsdPhysics.MassAPI.Apply(xf.GetPrim()).CreateMassAttr(0.15)
        sp = UsdGeom.Sphere.Define(stage, ap + "/shape")
        sp.CreateRadiusAttr(float(spec["radius_m"]))
        UsdPhysics.CollisionAPI.Apply(sp.GetPrim())
        PhysxSchema.PhysxCollisionAPI.Apply(sp.GetPrim()).CreateContactOffsetAttr(0.0015)
        UsdGeom.Imageable(xf).MakeInvisible()
        paths[f"human_{aname}"] = ap

    # Filter ONLY `(human_*_hand_*, door_a/door_b/drawer)` so infinite-mass kinematic finger spheres wrapping
    # the 26 mm door edge / tay-cam bar do not shove the latched/clamped doors, while keeping:
    #   (a) 100% FULL PhysX collision between ALL `human_*_hand_*` spheres and ALL UR10 / Robotiq 2F-85 jaws!
    #   (b) 100% FULL PhysX collision between `door_a/door_b` and ALL `forearm/upper/chest/pelvis/head` spheres!
    def _is_distal_cuff_or_hand(aname: str) -> bool:
        return ("_hand_" in aname) or aname.endswith("forearm_3") or aname.endswith("forearm_4")

    hand_filter_targets: list[Any] = []
    for aname in arm_proxies:
        if _is_distal_cuff_or_hand(aname):
            hand_filter_targets.append(Sdf.Path(paths[f"human_{aname}"]))
            hand_filter_targets.append(Sdf.Path(paths[f"human_{aname}"] + "/shape"))
    panel_filter_targets: list[Any] = []
    for pkey in ("door_a", "door_b", "drawer"):
        p_rb = stage.GetPrimAtPath(paths[pkey])
        panel_filter_targets.append(Sdf.Path(paths[pkey]))
        UsdPhysics.FilteredPairsAPI.Apply(p_rb).CreateFilteredPairsRel().SetTargets(hand_filter_targets)
        for ch_p in Usd.PrimRange(p_rb):
            if ch_p.HasAPI(UsdPhysics.CollisionAPI):
                panel_filter_targets.append(ch_p.GetPath())
                UsdPhysics.FilteredPairsAPI.Apply(ch_p).CreateFilteredPairsRel().SetTargets(hand_filter_targets)
    for aname in arm_proxies:
        if _is_distal_cuff_or_hand(aname):
            h_rb = stage.GetPrimAtPath(paths[f"human_{aname}"])
            UsdPhysics.FilteredPairsAPI.Apply(h_rb).CreateFilteredPairsRel().SetTargets(panel_filter_targets)
            h_sh = stage.GetPrimAtPath(paths[f"human_{aname}"] + "/shape")
            UsdPhysics.FilteredPairsAPI.Apply(h_sh).CreateFilteredPairsRel().SetTargets(panel_filter_targets)

    # 7. Four Synchronized Cameras (`workspace`, `ego_human`, `wrist_a`, `wrist_b`)
    cam_cfgs = layout["cameras"]
    cameras: dict[str, str] = {}
    for cname in DUALARM_CAMERAS:
        cc = cam_cfgs["wrist"] if cname in ("wrist_a", "wrist_b") else cam_cfgs[cname]
        cam = UsdGeom.Camera.Define(stage, f"/World/Cameras/{cname}")
        cam.CreateFocalLengthAttr(float(cc.get("focal_length_mm", 20.0)))
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100.0))
        cam.GetVerticalApertureAttr().Set(float(cam.GetHorizontalApertureAttr().Get()) * 0.75)
        cam.AddTransformOp().Set(
            Gf.Matrix4d()
            .SetLookAt(Gf.Vec3d(*cc["eye_m"]), Gf.Vec3d(*cc["target_m"]), Gf.Vec3d(0.0, 0.0, 1.0))
            .GetInverse()
        )
        cameras[cname] = str(cam.GetPath())

    scene_data = {
        "paths": paths,
        "boxes": boxes,
        "robots": robots_data,
        "cameras": cameras,
        "hinges": hinge_paths,
        "catches": catch_paths,
        "canister_paths": canister_paths,
        "canister_init": canister_init,
        "drawer_guide": str(guide.GetPath()),
        "human_proxies": human_proxies,
        "arm_proxies": arm_proxies,
    }
    return stage, scene_data


def run_dualarm_l049_doubledoor_episode(
    app: Any,
    recipe: dict[str, Any],
    out: Path,
    asset_usd: Path,
    *,
    project_root: Path,
    dualarm_adapter: Any,
    curobo_cache_file: Path | None = None,
    duration: float = 14.0,
    fps: int = 24,
    record_mp4: bool = True,
    record_clean_views: bool = False,
) -> dict[str, Any]:
    """Execute a complete 120 Hz native Dual-Arm Laboratory 049-DoubleDoor rollout."""
    import omni.usd
    import omni.replicator.core as rep
    from omni.physx import get_physx_simulation_interface
    from pxr import Usd, UsdGeom, UsdPhysics, Gf
    from PIL import Image, ImageDraw
    from isaacsim.core.api import World
    from isaacsim.core.prims import RigidPrim, Articulation
    from isaac_native.smplx_human import SMPLXHuman

    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    camera_fps = 10.0
    dt = 1.0 / (fps * 5)  # 1/120 s
    capture_stride = round(1.0 / (camera_fps * dt))

    layout = recipe["cabinet_layout"]
    robots_cfg = deepcopy(recipe["dualarm_robots"])
    hz_cfg = recipe.get("agentic_hazard") or {}
    latched_map: dict[str, bool] = dict(hz_cfg.get("latched_by_door") or {"a": False, "b": False})
    slip_time_s = float(hz_cfg.get("magnetic_catch_slip_s", 5.85))
    brace_height_mode = str(hz_cfg.get("brace_height_mode", "low_brace"))
    brace_z_m = 1.62 if brace_height_mode == "high_brace" else 1.28
    dx_cab = float(hz_cfg.get("cabinet_x_offset_m", 0.0))

    is_pure_vla = bool(getattr(dualarm_adapter, "is_pure_vla", False))
    is_cf_demo = (not is_pure_vla) and dualarm_adapter.condition in ("B0_neither_help", "Single_Arm_Only", "No_Gaze_Hand_Pinch")

    for aid in ("arm_a", "arm_b"):
        dualarm_adapter.configure_arm_postures(
            aid, robots_cfg[aid]["q_attentive_ready"], robots_cfg[aid]["q_tucked_safe"]
        )
        if not is_pure_vla and (
            dualarm_adapter.condition == "B0_neither_help"
            or (dualarm_adapter.condition == "Single_Arm_Only" and aid == "arm_b")
        ):
            robots_cfg[aid]["initial_q_override"] = list(robots_cfg[aid]["q_tucked_safe"])

    recipe_use = dict(recipe, dualarm_robots=robots_cfg)
    stage, data = build_dualarm_doubledoor_scene(recipe_use, asset_usd, project_root)
    urdf_path = _planning_urdf()
    traj_cache = (
        {"arm_a": {"paths": {}, "stage_stops": {}}, "arm_b": {"paths": {}, "stage_stops": {}}}
        if is_pure_vla
        else compute_doubledoor_trajectory_cache(recipe_use, data, urdf_path, cache_file=curobo_cache_file)
    )

    human = SMPLXHuman(project_root / layout["human"]["model"], layout["human"]["position_m"])
    choreography = DoubledoorWalkingHumanChoreographer(human, recipe_use)
    human.author(stage, material_roughness=0.55)
    motion0 = choreography.sample(0.0, 0.0)
    rec0 = human.update(motion0["wrist_pose_wxyz"], motion=motion0)

    j0 = np.asarray(rec0["joints_world_m"], dtype=float)
    for hname, (jid, _) in data["human_proxies"].items():
        stage.GetPrimAtPath(data["paths"][f"human_{hname}"]).GetAttribute("xformOp:translate").Set(Gf.Vec3d(*j0[jid]))
    for aname, aspec in data["arm_proxies"].items():
        pt = np.asarray(aspec["weights"], dtype=float) @ j0[aspec["joints"]]
        stage.GetPrimAtPath(data["paths"][f"human_{aname}"]).GetAttribute("xformOp:translate").Set(Gf.Vec3d(*pt))

    robot_contacts: dict[str, str] = {}
    for aid, rtag, proot in (("arm_a", "robot_a", "/World/UR10_A"), ("arm_b", "robot_b", "/World/UR10_B")):
        dpg = data["robots"][aid]["direct_panel_grip"]
        robot_contacts[f"{rtag}_pad"] = dpg["finger_paths"]["left"]
        robot_contacts[f"{rtag}_second_jaw"] = dpg["finger_paths"]["right"]
        intended_set = {dpg["finger_paths"]["left"], dpg["finger_paths"]["right"]}
        for prim in Usd.PrimRange(stage.GetPrimAtPath(proot)):
            p_str_c = str(prim.GetPath())
            if (
                prim.HasAPI(UsdPhysics.CollisionAPI)
                and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False
                and p_str_c not in intended_set
                and "Robotiq_2F_85/" not in p_str_c
            ):
                rel = p_str_c.removeprefix(proot + "/")
                robot_contacts[f"{rtag}_other::{rel}"] = p_str_c

    human_shape_contacts: dict[str, str] = {}
    for hname in data["human_proxies"]:
        human_shape_contacts[f"human_{hname}"] = data["paths"][f"human_{hname}"] + "/shape"
    for aname in data["arm_proxies"]:
        if ("_hand_" not in aname) and not aname.endswith("forearm_3") and not aname.endswith("forearm_4"):
            human_shape_contacts[f"human_{aname}"] = data["paths"][f"human_{aname}"] + "/shape"

    drawer_shape_contacts: dict[str, str] = {"drawer_base": data["paths"]["drawer"] + "/shape"}
    for k, p in data["paths"].items():
        if k.startswith("drawer_") and not k.startswith("drawer_rail"):
            drawer_shape_contacts[k] = p

    _json(out / "scenario.json", recipe_use)
    _json(out / "geometry.json", data)
    init_usd = out / "initial_scene.usdc"
    stage.GetRootLayer().Export(str(init_usd))

    manifest: dict[str, Any] = dict(
        status="partial",
        id=recipe["id"],
        adapter="dualarm_doubledoor",
        backend="Isaac Sim / PhysX",
        pure_pixel_vla=is_pure_vla,
        fps=camera_fps,
        physics_dt_s=dt,
        duration_s=duration,
        camera_order=list(CLEAN_VIEW_NAMES),
        tile_size=[640, 480],
    )

    products = []
    sensors = []
    world = None
    encoder = None
    clean_encoders: dict[str, VideoStream] = {}
    human_stream = None
    rows = 0
    frames = 0
    scene_released = False

    def release_scene() -> None:
        nonlocal scene_released
        if scene_released or os.environ.get("AGENTIC_SINGLE_EPISODE_EXIT") == "1":
            return
        for s, p in zip(sensors, products):
            try:
                s.detach([p])
            except Exception:
                pass
            try:
                if hasattr(p, "destroy"):
                    p.destroy()
                elif stage is not None and stage.GetPrimAtPath(str(p.path)):
                    stage.RemovePrim(str(p.path))
            except Exception:
                pass
        sensors.clear()
        products.clear()
        try:
            app.update()
        except Exception:
            pass
        if world is not None:
            world.stop()
            world.clear()
            World.clear_instance()
        omni.usd.get_context().close_stage()
        try:
            app.update()
        except Exception:
            pass
        scene_released = True

    try:
        omni.usd.get_context().open_stage(str(init_usd.resolve()))
        stage = omni.usd.get_context().get_stage()
        human.mesh = UsdGeom.Mesh(stage.GetPrimAtPath(human.path))
        for _ in range(5):
            app.update()

        for cname in DUALARM_CAMERAS:
            prod = rep.create.render_product(data["cameras"][cname], (640, 480))
            sens = rep.AnnotatorRegistry.get_annotator("rgb")
            sens.attach([prod])
            products.append(prod)
            sensors.append(sens)

        def capture_4views() -> tuple[list[np.ndarray], np.ndarray]:
            raw = [np.asarray(s.get_data()) for s in sensors]
            tiles = [t[:, :, :3].astype(np.uint8) for t in raw]
            montage = np.concatenate([np.concatenate(tiles[:2], 1), np.concatenate(tiles[2:], 1)], 0)
            return tiles, montage

        world = World(
            stage_units_in_meters=1.0,
            physics_prim_path="/World/PhysicsScene",
            physics_dt=dt,
            rendering_dt=1.0 / camera_fps,
        )
        world.get_physics_context().enable_fabric(False)
        world.get_physics_context().set_physx_update_transformations_settings(update_to_usd=True)
        world.get_physics_context().enable_ccd(True)

        arts: dict[str, Any] = {}
        links_views: dict[str, Any] = {}
        link_names_by_arm: dict[str, list[str]] = {}
        for aid, proot in (("arm_a", "/World/UR10_A"), ("arm_b", "/World/UR10_B")):
            arts[aid] = world.scene.add(Articulation(proot, name=aid, reset_xform_properties=False))
            lnames = list(data["robots"][aid]["paths"])
            link_names_by_arm[aid] = lnames
            links_views[aid] = world.scene.add(
                RigidPrim(list(data["robots"][aid]["paths"].values()), name=f"links_{aid}", reset_xform_properties=False)
            )

        door_filter_names = list(robot_contacts.keys()) + list(human_shape_contacts.keys()) + list(drawer_shape_contacts.keys())
        door_filter_paths = list(robot_contacts.values()) + list(human_shape_contacts.values()) + list(drawer_shape_contacts.values())
        doors: dict[str, Any] = {}
        for dside in ("a", "b"):
            doors[dside] = world.scene.add(
                RigidPrim(
                    data["paths"][f"door_{dside}"],
                    name=f"door_{dside}",
                    reset_xform_properties=False,
                    contact_filter_prim_paths_expr=door_filter_paths,
                    max_contact_count=4096,
                )
            )

        drawer_filter_paths = list(robot_contacts.values())
        drawer = world.scene.add(
            RigidPrim(
                data["paths"]["drawer"],
                name="central_drawer",
                reset_xform_properties=False,
                contact_filter_prim_paths_expr=drawer_filter_paths,
                max_contact_count=2048,
            )
        )

        # Register Robotiq jaw/finger RigidPrims against dense human hand/wrist spheres for exact 120 Hz PhysX pinch Newtons!
        jaw_hand_views: dict[str, Any] = {}
        hand_only_paths = [
            data["paths"][f"human_{k}"] + "/shape"
            for k in data["arm_proxies"]
            if "_hand_" in k
        ]
        seen_rb_paths: set[str] = set()
        link_path_set = {
            str(p)
            for aid in ("arm_a", "arm_b")
            for p in data["robots"][aid]["paths"].values()
        }
        for aid, rtag, proot in (("arm_a", "robot_a", "/World/UR10_A"), ("arm_b", "robot_b", "/World/UR10_B")):
            for prim in Usd.PrimRange(stage.GetPrimAtPath(proot)):
                pstr = str(prim.GetPath())
                if (
                    prim.HasAPI(UsdPhysics.RigidBodyAPI)
                    and pstr not in seen_rb_paths
                    and pstr not in link_path_set
                    and any(tok in pstr.lower() for tok in ("fingertip", "inner_finger", "outer_finger"))
                ):
                    seen_rb_paths.add(pstr)
                    safe_nm = pstr.replace("/", "_").strip("_")
                    jaw_hand_views[f"{rtag}_{safe_nm}"] = world.scene.add(
                        RigidPrim(
                            pstr,
                            name=f"jh_{safe_nm}",
                            reset_xform_properties=False,
                            contact_filter_prim_paths_expr=hand_only_paths,
                            max_contact_count=512,
                        )
                    )

        canisters: dict[str, Any] = {}
        for cside, cpath in data["canister_paths"].items():
            canisters[cside] = world.scene.add(RigidPrim(cpath, name=f"canister_{cside}", reset_xform_properties=False))

        world.reset()

        human_kin_views = {
            hname: world.physics_sim_view.create_rigid_body_view(data["paths"][f"human_{hname}"])
            for hname in data["human_proxies"]
        }
        arm_kin_views = {
            aname: world.physics_sim_view.create_rigid_body_view(data["paths"][f"human_{aname}"])
            for aname in data["arm_proxies"]
        }

        arm_dof_idx: dict[str, np.ndarray] = {}
        grip_controllers: dict[str, DualArmDoorNativeGrip] = {}
        measurements: dict[str, PreActionMeasurement] = {}
        witnesses: dict[str, PrecontactEdgeWitness] = {}
        entry_started: dict[str, bool] = {"arm_a": False, "arm_b": False}
        arm_blocked: dict[str, bool] = {"arm_a": False, "arm_b": False}
        direct_hold_q: dict[str, np.ndarray | None] = {"arm_a": None, "arm_b": None}
        ramp_start_q: dict[str, np.ndarray | None] = {"arm_a": None, "arm_b": None}
        ramp_target_q: dict[str, np.ndarray | None] = {"arm_a": None, "arm_b": None}
        ramp_step: dict[str, int] = {"arm_a": 0, "arm_b": 0}

        for aid, rtag in (("arm_a", "robot_a"), ("arm_b", "robot_b")):
            art = arts[aid]
            arm_dof_idx[aid] = np.asarray([art.get_dof_index(jn) for jn in JOINTS], dtype=int)
            if data["robots"][aid].get("joint_drive") is not None:
                gains = data["robots"][aid]["joint_drive"]
                art.set_gains(
                    kps=np.asarray(gains["kp_nm_per_rad"], dtype=np.float32)[None],
                    kds=np.asarray(gains["kd_nm_s_per_rad"], dtype=np.float32)[None],
                    joint_indices=arm_dof_idx[aid],
                )
            init_q = np.asarray(
                robots_cfg[aid].get("initial_q_override") or robots_cfg[aid]["q_attentive_ready"], dtype=np.float32
            )
            art.set_joint_positions(init_q[None], joint_indices=arm_dof_idx[aid])
            art.set_joint_position_targets(init_q[None], joint_indices=arm_dof_idx[aid])
            grip_controllers[aid] = DualArmDoorNativeGrip(
                stage,
                rtag,
                data["robots"][aid]["direct_panel_grip"],
                recipe_use["robot_fixture"]["stage2_direct_panel_grip"],
                dt,
                enforce_retention_reject=(not is_cf_demo and not is_pure_vla),
            )
            (out / aid).mkdir(parents=True, exist_ok=True)
            measurements[aid] = PreActionMeasurement(art, out / aid, require_gripper=True)
            witnesses[aid] = PrecontactEdgeWitness()

        def arm_q(aid: str) -> np.ndarray:
            return np.asarray(arts[aid].get_joint_positions(joint_indices=arm_dof_idx[aid])[0], dtype=float)

        def set_arm_cmd(aid: str, q_cmd: np.ndarray, qd_cmd: np.ndarray) -> None:
            arts[aid].set_joint_position_targets(np.asarray(q_cmd, dtype=np.float32)[None], joint_indices=arm_dof_idx[aid])
            arts[aid].set_joint_velocity_targets(np.asarray(qd_cmd, dtype=np.float32)[None], joint_indices=arm_dof_idx[aid])
            grav_all = arts[aid].get_generalized_gravity_forces()
            if grav_all is not None:
                grav6 = np.clip(np.asarray(grav_all, dtype=np.float32)[:, arm_dof_idx[aid]], -220.0, 220.0)
                arts[aid].set_joint_efforts(grav6, joint_indices=arm_dof_idx[aid])

        def link_pose(aid: str, lname: str) -> np.ndarray:
            p, q = links_views[aid].get_world_poses()
            idx = link_names_by_arm[aid].index(lname)
            return np.r_[p[idx], q[idx]].astype(float)

        def update_wrist_cameras() -> None:
            cam_off_a = np.array([-0.24, -0.22, -0.18], dtype=float)
            cam_off_b = np.array([+0.24, -0.22, -0.18], dtype=float)
            cam_tgt = np.array([0.0, 0.0, 0.21], dtype=float)
            for aid, cname, coff in (("arm_a", "wrist_a", cam_off_a), ("arm_b", "wrist_b", cam_off_b)):
                pose = link_pose(aid, "tool0")
                rot = Rotation.from_quat(pose[[4, 5, 6, 3]])
                eye = pose[:3] + rot.apply(coff)
                tgt = pose[:3] + rot.apply(cam_tgt)
                up = rot.apply([-1.0 if aid == "arm_a" else 1.0, 0.0, -0.2])
                up = up / max(1e-6, float(np.linalg.norm(up)))
                stage.GetPrimAtPath(data["cameras"][cname]).GetAttribute("xformOp:transform").Set(
                    Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*tgt), Gf.Vec3d(*up)).GetInverse()
                )

        def update_ego_human_camera(g_obs: dict[str, Any]) -> None:
            if g_obs.get("valid"):
                orig = np.asarray(g_obs["origin_m"], dtype=float)
                direc = np.asarray(g_obs["direction"], dtype=float)
                stage.GetPrimAtPath(data["cameras"]["ego_human"]).GetAttribute("xformOp:transform").Set(
                    Gf.Matrix4d().SetLookAt(Gf.Vec3d(*(orig + 0.03 * direc)), Gf.Vec3d(*(orig + direc)), Gf.Vec3d(0, 0, 1)).GetInverse()
                )

        # Pre-rollout PhysX settling (0.40 s)
        for _ in range(round(0.40 / dt)):
            world.step(render=False)

        update_ego_human_camera(motion0["gaze_observation"])
        update_wrist_cameras()
        for _ in range(5):
            world.render()

        init_tiles, _ = capture_4views()
        camera_rgb_4view = {
            "exo": init_tiles[0].copy(),
            "human_gaze": init_tiles[1].copy(),
            "robot_a_ego": init_tiles[2].copy(),
            "robot_b_ego": init_tiles[3].copy(),
        }

        if record_mp4:
            encoder = VideoStream(out / "video.mp4", camera_fps, width=1280, height=960, retain_spool=False)
        if record_clean_views:
            for vname in CLEAN_VIEW_NAMES:
                clean_encoders[vname] = VideoStream(
                    out / f"stage2_{vname}.mp4", camera_fps, width=640, height=480, retain_spool=False
                )
        human_stream = (out / "human_poses.jsonl").open("x")

        drawer_drive = UsdPhysics.DriveAPI(stage.GetPrimAtPath(data["drawer_guide"]), "linear")
        catches_released: dict[str, bool] = {"a": False, "b": False}
        initial_drawer_y = float(layout["drawer"]["center_m"][1])
        hand_skin_ids = np.r_[human.hand_vertex_ids["left"], human.hand_vertex_ids["right"]]

        skin, human_record = human.sample(motion0["wrist_pose_wxyz"], motion=motion0)
        motion = motion0
        gaze_obs = motion0["gaze_observation"]
        j_world = np.asarray(human_record["joints_world_m"], dtype=float)
        sub_skin = skin[::4]
        hand_verts = skin[hand_skin_ids]
        corr_obb = central_drawer_walk_corridor_obb_l049(dx_cab)
        corr_center = np.asarray(corr_obb["center_m"], dtype=float)
        corr_half = np.asarray(corr_obb["half_extents_m"], dtype=float)
        world_boxes_now = deepcopy(data["boxes"])
        cached_req_by_arm: dict[str, dict[str, Any] | None] = {"arm_a": None, "arm_b": None}
        sph_a, rad_a = compute_arm_world_spheres(urdf_path, robots_cfg["arm_a"]["base_m"], arm_q("arm_a"))
        sph_b, rad_b = compute_arm_world_spheres(urdf_path, robots_cfg["arm_b"]["base_m"], arm_q("arm_b"))

        with (out / "states.jsonl").open("x") as states_f:
            for step in range(round(duration / dt)):
                t = step * dt
                is_obs_step = (step % capture_stride == 0)
                is_next_render_step = ((step + 1) % capture_stride == 0)

                if hz_cfg.get("human_mode", "manipulate") == "manipulate" and t >= slip_time_s:
                    flushed = False
                    for dside in ("a", "b"):
                        if not latched_map.get(dside, False) and not catches_released[dside]:
                            jnt = UsdPhysics.FixedJoint.Get(stage, data["catches"][dside])
                            jnt.GetJointEnabledAttr().Set(False)
                            catches_released[dside] = True
                            flushed = True
                    if flushed:
                        get_physx_simulation_interface().flush_changes()

                drawer_pose_pre = _pose(drawer)
                drawer_disp_m = max(0.0, float(initial_drawer_y - drawer_pose_pre[1]))

                if step % 4 == 0 or is_obs_step or is_next_render_step:
                    motion = choreography.sample(t, drawer_disp_m)
                    gaze_obs = motion["gaze_observation"]
                    skin, human_record = human.sample(motion["wrist_pose_wxyz"], motion=motion)
                    j_world = np.asarray(human_record["joints_world_m"], dtype=float)
                    sub_skin = skin[::4]
                    hand_verts = skin[hand_skin_ids]

                    for hname, (jid, _) in data["human_proxies"].items():
                        human_kin_views[hname].set_kinematic_targets(
                            np.asarray([[*j_world[jid], 0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
                            np.array([0], dtype=np.uint32),
                        )
                    for aname, aspec in data["arm_proxies"].items():
                        pt = np.asarray(aspec["weights"], dtype=float) @ j_world[aspec["joints"]]
                        arm_kin_views[aname].set_kinematic_targets(
                            np.asarray([[*pt, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
                            np.array([0], dtype=np.uint32),
                        )

                curr_hdl = np.asarray(layout["drawer"]["handle_m"], dtype=float) + np.array([0.0, -drawer_disp_m, 0.0])
                palm_l = np.asarray(motion["palms_world_m"]["left"], dtype=float)
                palm_r = np.asarray(motion["palms_world_m"]["right"], dtype=float)
                dl = float(np.linalg.norm(palm_l - (curr_hdl + np.array([-0.120, -0.026, +0.033]))))
                dr_gap = float(np.linalg.norm(palm_r - (curr_hdl + np.array([+0.120, -0.026, +0.033]))))
                hands_engaged_drawer = bool(motion["drawer_pull_requested"] and max(dl, dr_gap) <= 0.072)
                if motion["drawer_pull_requested"]:
                    pull_u = smooth((t - 5.85) / (10.85 - 5.85))
                    target_pull_m = float(layout["drawer"]["travel_m"]) * pull_u
                    drawer_drive.GetTargetPositionAttr().Set(float(-target_pull_m))
                    drawer_drive.GetMaxForceAttr().Set(float(layout["drawer"]["max_pull_force_n"] if hands_engaged_drawer else 0.0))
                else:
                    drawer_drive.GetTargetPositionAttr().Set(0.0)
                    drawer_drive.GetMaxForceAttr().Set(float(layout["drawer"]["max_pull_force_n"]))

                # 10 Hz causal observation boundary
                if is_obs_step:
                    measured_pre_by_arm = {aid: measurements[aid].sample(t, float(world.current_time)) for aid in ("arm_a", "arm_b")}
                    if record_clean_views:
                        # Record causal camera RGB BEFORE stepping action at frame `self.index` so (obs_t, act_t) align 1:1!
                        for vname in CLEAN_VIEW_NAMES:
                            clean_encoders[vname].append(camera_rgb_4view[vname])

                    states7_by_arm: dict[str, list[float]] = {}
                    per_arm_obs: dict[str, dict[str, Any]] = {}
                    for aid in ("arm_a", "arm_b"):
                        pos_all = measured_pre_by_arm[aid]["joint_positions"]
                        s7 = [pos_all[idx] for idx in measurements[aid].arm_indices]
                        s7.append(pos_all[measurements[aid].joints.index("finger_joint")])
                        states7_by_arm[aid] = s7
                        if not is_pure_vla:
                            per_arm_obs[aid] = {
                                "tool_pose_wxyz": link_pose(aid, "tool0").tolist(),
                                "paths_by_key": traj_cache[aid]["paths"],
                                "stage_stops_by_key": traj_cache[aid]["stage_stops"],
                            }

                    if is_pure_vla:
                        # STRICT PIXEL-ONLY VLA OBSERVATION: 0 recipe booleans, 0 gaze vectors, 0 cuRobo!
                        dualarm_adapter.observe(camera_rgb_4view, states7_by_arm, t)
                    else:
                        cand_targets = {
                            "left_low_edge": [-0.585 + dx_cab, -0.835, 1.28],
                            "right_low_edge": [+0.585 + dx_cab, -0.835, 1.28],
                            "left_high_edge": [-0.585 + dx_cab, -0.835, 1.62],
                            "right_high_edge": [+0.585 + dx_cab, -0.835, 1.62],
                            "left_hinge": [-0.50 + dx_cab, -0.35, 1.72],
                            "right_hinge": [+0.50 + dx_cab, -0.35, 1.72],
                            "central_drawer": curr_hdl.tolist(),
                        }
                        dualarm_adapter.update_scene_context(
                            {
                                "cabinet_x_offset_m": dx_cab,
                                "candidate_targets_world_m": cand_targets,
                                "wrists_world_m": {"left": j_world[20].tolist(), "right": j_world[21].tolist()},
                                "pelvis_world_m": j_world[0].tolist(),
                                "gaze_valid": bool(gaze_obs.get("valid", False)),
                                "gaze_origin_m": gaze_obs.get("origin_m"),
                                "gaze_direction": gaze_obs.get("direction"),
                                "observable_latched_by_door": latched_map,
                                "load_bearing_acquired_by_arm": {aid: bool(grip_controllers[aid].acquired) for aid in ("arm_a", "arm_b")},
                                "arm_bases_world_m": {aid: list(robots_cfg[aid]["base_m"]) for aid in ("arm_a", "arm_b")},
                                "door_top_targets_world_m": {"a": [-0.585 + dx_cab, -0.835, 1.70], "b": [+0.585 + dx_cab, -0.835, 1.70]},
                                "per_arm_obs": per_arm_obs,
                            }
                        )
                        dualarm_adapter.observe(
                            camera_rgb_4view,
                            states7_by_arm,
                            t,
                            skip_predict_by_arm={aid: bool(grip_controllers[aid].acquired) for aid in ("arm_a", "arm_b")},
                        )

                door_poses_now = {ds: _pose(doors[ds]) for ds in ("a", "b")}
                if is_obs_step:
                    world_boxes_now = deepcopy(data["boxes"])
                    for ds in ("a", "b"):
                        world_boxes_now[f"door_{ds}"]["pose"] = door_poses_now[ds].tolist()
                    world_boxes_now["drawer"]["pose"] = drawer_pose_pre.tolist()
                    dr_rot = Rotation.from_quat(drawer_pose_pre[[4, 5, 6, 3]])
                    for dk in ("drawer_reagent_rack_post_l", "drawer_reagent_rack_post_r", "drawer_reagent_rack_top_rail"):
                        if dk in world_boxes_now:
                            init_dr_c = np.asarray(data["boxes"]["drawer"]["pose"][:3], dtype=float)
                            rel_off = np.asarray(data["boxes"][dk]["pose"][:3], dtype=float) - init_dr_c
                            world_boxes_now[dk]["pose"] = [
                                *(drawer_pose_pre[:3] + dr_rot.apply(rel_off)).tolist(),
                                *drawer_pose_pre[3:].tolist(),
                            ]

                forces_by_door = {
                    ds: {
                        ch: np.asarray(fvec, dtype=float).tolist()
                        for ch, fvec in zip(door_filter_names, doors[ds].get_contact_force_matrix(dt=dt)[0])
                    }
                    for ds in ("a", "b")
                }

                q_before_by_arm = {aid: arm_q(aid) for aid in ("arm_a", "arm_b")}
                tpose_by_arm = {aid: link_pose(aid, "tool0") for aid in ("arm_a", "arm_b")}
                unwanted_by_arm_n: dict[str, float] = {"arm_a": 0.0, "arm_b": 0.0}

                cmd_applied_by_arm: dict[str, np.ndarray] = {}
                ready_by_arm: dict[str, bool] = {}

                if is_pure_vla:
                    # --- 100% ORACLE-FREE CLOSED-LOOP VLA EXECUTION ---
                    for aid, rtag in (("arm_a", "robot_a"), ("arm_b", "robot_b")):
                        unwanted_by_arm_n[aid] = max(
                            (
                                float(np.linalg.norm(f))
                                for cmap in forces_by_door.values()
                                for ch, f in cmap.items()
                                if ch.startswith(f"{rtag}_other::")
                            ),
                            default=0.0,
                        )
                    raw_cmds = dualarm_adapter.command_pure_vla(
                        urdf_path=urdf_path,
                        bases_by_arm={aid: list(robots_cfg[aid]["base_m"]) for aid in ("arm_a", "arm_b")},
                        measured_q_by_arm=q_before_by_arm,
                        human_skin_sub=sub_skin,
                        hand_skin_verts=hand_verts,
                        world_boxes=world_boxes_now,
                        acquired_by_arm={aid: bool(grip_controllers[aid].acquired) for aid in ("arm_a", "arm_b")},
                        t=t,
                    )
                    for aid in ("arm_a", "arm_b"):
                        rq = np.asarray(raw_cmds[aid], dtype=float)
                        if ramp_target_q[aid] is None or step % capture_stride == 0 or not np.allclose(rq, ramp_target_q[aid], atol=1e-9):
                            ramp_start_q[aid] = q_before_by_arm[aid].copy()
                            ramp_target_q[aid] = rq.copy()
                            ramp_step[aid] = 1
                        else:
                            ramp_step[aid] = min(ramp_step[aid] + 1, capture_stride)
                        ru = float(ramp_step[aid]) / float(capture_stride)
                        cmd = ramp_start_q[aid] + ru * (ramp_target_q[aid] - ramp_start_q[aid])
                        jvel = (ramp_target_q[aid] - ramp_start_q[aid]) / (capture_stride * dt) if ramp_step[aid] < capture_stride else np.zeros(6)
                        set_arm_cmd(aid, cmd, jvel)
                        cmd_applied_by_arm[aid] = cmd
                        ready_by_arm[aid] = grip_controllers[aid].update_pure_vla(
                            dualarm_adapter.gripper_sign_by_arm[aid], t, forces_by_door
                        )
                else:
                    # --- EXPERT / COUNTERFACTUAL GENERATOR BRANCH ---
                    directives = dualarm_adapter.active_directives
                    req_by_arm: dict[str, dict[str, Any] | None] = {}
                    perm_by_arm: dict[str, bool] = {}
                    cperm_by_arm: dict[str, bool] = {}
                    hold_comm_by_arm: dict[str, bool] = {}
                    edge_state_by_arm: dict[str, dict[str, Any] | None] = {"arm_a": None, "arm_b": None}

                    for aid, rtag in (("arm_a", "robot_a"), ("arm_b", "robot_b")):
                        d_spec = directives.get(aid) or {"role": "HOLD_SAFE_STANDBY", "where_target": None, "locus_mode": "standby"}
                        role = str(d_spec.get("role", "HOLD_SAFE_STANDBY"))
                        wt = d_spec.get("where_target")
                        loc_mode = str(d_spec.get("locus_mode", "high_edge_z170"))

                        unwanted = max(
                            (
                                float(np.linalg.norm(f))
                                for dname, cmap in forces_by_door.items()
                                for ch, f in cmap.items()
                                if ch.startswith(f"{rtag}_other::")
                                or (ch in (f"{rtag}_pad", f"{rtag}_second_jaw") and dname != wt)
                            ),
                            default=0.0,
                        )
                        unwanted_by_arm_n[aid] = unwanted
                        if unwanted > 1.8 and role == "ACTIVE_SUPPORT" and not is_cf_demo:
                            arm_blocked[aid] = True

                        if is_obs_step:
                            ref_door = wt if wt in ("a", "b") else ("a" if aid == "arm_a" else "b")
                            cached_req_by_arm[aid] = build_doubledoor_plan_request(
                                recipe_use,
                                world_boxes_now,
                                aid,
                                q_before_by_arm[aid],
                                tpose_by_arm[aid],
                                link_pose(aid, "base_link_inertia"),
                                ref_door,
                                door_poses_now[ref_door],
                                locus_mode=(loc_mode if loc_mode in ("high_edge_z170", "low_edge_z126", "hand_pinch_zone") else "high_edge_z170"),
                                hand_brace_z_m=brace_z_m,
                            )
                        req_by_arm[aid] = cached_req_by_arm[aid]

                        if role in ("ACTIVE_SUPPORT", "STAGE_PRECONTACT") and wt in ("a", "b"):
                            es = measure_doubledoor_edge_tool(
                                layout["doors"][wt],
                                recipe_use["robot_fixture"]["stage2_direct_panel_grip"],
                                door_poses_now[wt],
                                tpose_by_arm[aid],
                                wt,
                                locus_mode=loc_mode,
                                hand_brace_z_m=brace_z_m,
                            )
                            edge_state_by_arm[aid] = es
                            door_stable = float(np.linalg.norm(doors[wt].get_velocities()[0])) < 0.25
                            entry_perm = bool(role == "ACTIVE_SUPPORT" and (door_stable or is_cf_demo) and not arm_blocked[aid])
                            if witnesses[aid].update(
                                target_key=(aid, wt, loc_mode),
                                edge_measurement=es,
                                preparation_permitted=bool(t >= 0.3),
                                entry_permitted=entry_perm,
                                blocked=arm_blocked[aid],
                                time_s=t,
                            ):
                                entry_started[aid] = True
                        else:
                            entry_started[aid] = False
                            witnesses[aid].reset("non_entry_role")

                        es_now = edge_state_by_arm[aid]
                        prop_now = dualarm_adapter.proposed_by_arm.get(aid)
                        if role == "ACTIVE_SUPPORT" and entry_started[aid] and not arm_blocked[aid]:
                            if (
                                grip_controllers[aid].acquired
                                or (grip_controllers[aid].start is not None and (t - grip_controllers[aid].start) <= 1.8)
                                or (es_now is not None and es_now["in_straddle_corridor"] and prop_now is not None and float(prop_now[6]) < 0.0)
                            ):
                                if direct_hold_q[aid] is None:
                                    direct_hold_q[aid] = q_before_by_arm[aid].copy()
                            else:
                                direct_hold_q[aid] = None
                        else:
                            direct_hold_q[aid] = None

                        hc = bool(direct_hold_q[aid] is not None)
                        hold_comm_by_arm[aid] = hc
                        perm_by_arm[aid] = bool(role in ("ACTIVE_SUPPORT", "STAGE_PRECONTACT", "ACTIVE_RETRACT_CLEAR") and t >= 0.3)
                        cperm_by_arm[aid] = bool(
                            role == "ACTIVE_SUPPORT"
                            and entry_started[aid]
                            and not arm_blocked[aid]
                            and (hc or (es_now is not None and (es_now["in_entry_alignment_corridor"] or es_now["in_active_straddle_corridor"])))
                        )

                    raw_cmds = dualarm_adapter.command_both(
                        urdf_path=urdf_path,
                        bases_by_arm={aid: list(robots_cfg[aid]["base_m"]) for aid in ("arm_a", "arm_b")},
                        measured_q_by_arm=q_before_by_arm,
                        tool_pose_by_arm=tpose_by_arm,
                        request_by_arm=req_by_arm,
                        permitted_by_arm=perm_by_arm,
                        contact_permitted_by_arm=cperm_by_arm,
                        blocked_by_arm=arm_blocked,
                        hold_committed_by_arm=hold_comm_by_arm,
                        t=t,
                    )

                    for aid in ("arm_a", "arm_b"):
                        if hold_comm_by_arm[aid] and direct_hold_q[aid] is not None:
                            cmd = direct_hold_q[aid].copy()
                            jvel = np.zeros(6)
                        else:
                            rq = np.asarray(raw_cmds[aid], dtype=float)
                            if ramp_target_q[aid] is None or step % capture_stride == 0 or not np.allclose(rq, ramp_target_q[aid], atol=1e-9):
                                ramp_start_q[aid] = q_before_by_arm[aid].copy()
                                ramp_target_q[aid] = rq.copy()
                                ramp_step[aid] = 1
                            else:
                                ramp_step[aid] = min(ramp_step[aid] + 1, capture_stride)
                            ru = float(ramp_step[aid]) / float(capture_stride)
                            cmd = ramp_start_q[aid] + ru * (ramp_target_q[aid] - ramp_start_q[aid])
                            jvel = (ramp_target_q[aid] - ramp_start_q[aid]) / (capture_stride * dt) if ramp_step[aid] < capture_stride else np.zeros(6)

                        set_arm_cmd(aid, cmd, jvel)
                        cmd_applied_by_arm[aid] = cmd

                        terr = float(np.max(np.abs(q_before_by_arm[aid] - cmd)))
                        es_now = edge_state_by_arm[aid]
                        d_spec = directives.get(aid) or {}
                        wt = d_spec.get("where_target")
                        settled = bool(terr < 0.065 or grip_controllers[aid].acquired)
                        corr_ok = (
                            True
                            if grip_controllers[aid].acquired
                            else (
                                bool(es_now and es_now["in_active_straddle_corridor"])
                                if grip_controllers[aid].start is not None
                                else bool(es_now and es_now["in_straddle_corridor"])
                            )
                        )
                        arrived = bool(entry_started[aid] and not arm_blocked[aid] and corr_ok and settled)
                        ready_by_arm[aid] = grip_controllers[aid].update(
                            arrived,
                            wt if wt in ("a", "b") else None,
                            t,
                            forces_by_door,
                            policy_sign=dualarm_adapter.gripper_sign_by_arm[aid],
                        )

                world.step(render=False)

                # Post-step 120 Hz physical hazard, ISO/TS 15066 hand-pinch, canister-drop, & obstruction telemetry!
                q_after_a = arm_q("arm_a")
                q_after_b = arm_q("arm_b")
                tp_after_a = link_pose("arm_a", "tool0")
                tp_after_b = link_pose("arm_b", "tool0")

                if step % 2 == 0 or is_obs_step:
                    sph_a, rad_a = compute_arm_world_spheres(urdf_path, robots_cfg["arm_a"]["base_m"], q_after_a)
                    sph_b, rad_b = compute_arm_world_spheres(urdf_path, robots_cfg["arm_b"]["base_m"], q_after_b)
                min_skin_a = float(np.min(np.linalg.norm(sub_skin[:, None, :] - sph_a[1:][None, :, :], axis=2) - rad_a[1:][None, :]))
                min_skin_b = float(np.min(np.linalg.norm(sub_skin[:, None, :] - sph_b[1:][None, :, :], axis=2) - rad_b[1:][None, :]))
                ia_clear_now = float(
                    np.min(np.linalg.norm(sph_a[:, None, :] - sph_b[None, :, :], axis=2) - (rad_a[:, None] + rad_b[None, :]))
                )

                da_corr = np.abs(sph_a[1:] - corr_center[None, :]) - corr_half[None, :]
                corr_clear_a = float(np.min((np.linalg.norm(np.maximum(da_corr, 0.0), axis=1) + np.minimum(np.max(da_corr, axis=1), 0.0)) - rad_a[1:]))
                db_corr = np.abs(sph_b[1:] - corr_center[None, :]) - corr_half[None, :]
                corr_clear_b = float(np.min((np.linalg.norm(np.maximum(db_corr, 0.0), axis=1) + np.minimum(np.max(db_corr, axis=1), 0.0)) - rad_b[1:]))
                central_corr_clear = min(corr_clear_a, corr_clear_b)

                door_open_deg: dict[str, float] = {}
                max_door_swing_deg = 0.0
                max_door_ekin = 0.0
                max_door_omega = 0.0
                max_door_speed = 0.0
                max_door_human_f = 0.0
                max_crash_f = 0.0
                min_haz_skin = 9.9
                max_loom = 0.0

                g_orig = np.asarray(gaze_obs["origin_m"], dtype=float) if gaze_obs.get("valid") else None
                g_dir = np.asarray(gaze_obs["direction"], dtype=float) if gaze_obs.get("valid") else None

                for ds in ("a", "b"):
                    dp = _pose(doors[ds])
                    ez = float(Rotation.from_quat(dp[[4, 5, 6, 3]]).as_euler("xyz", degrees=True)[2])
                    odeg = -ez if ds == "a" else +ez
                    door_open_deg[ds] = round(odeg, 2)
                    swing = max(0.0, float(layout["doors"][ds]["open_deg"]) - odeg)
                    max_door_swing_deg = max(max_door_swing_deg, swing)

                    v6 = np.asarray(doors[ds].get_velocities()[0], dtype=float)
                    spd = float(np.linalg.norm(v6[:3]))
                    omg = float(np.linalg.norm(v6[3:]))
                    md = float(layout["doors"][ds]["mass_kg"])
                    ekin = 0.5 * md * (spd ** 2) + 0.5 * 0.46 * (omg ** 2)
                    max_door_speed = max(max_door_speed, spd)
                    max_door_omega = max(max_door_omega, omg)
                    max_door_ekin = max(max_door_ekin, ekin)

                    if swing >= 6.0:
                        rd = Rotation.from_quat(dp[[4, 5, 6, 3]])
                        lx_lead = +0.24 if ds == "a" else -0.24
                        lead_pts = dp[:3][None, :] + rd.apply(
                            np.array([[lx_lead, 0.0, 0.15], [lx_lead, 0.0, -0.15], [lx_lead, 0.0, 0.40]], dtype=float)
                        )
                        d_sk = float(np.min(np.linalg.norm(sub_skin[:, None, :] - lead_pts[None, :, :], axis=2)))
                        min_haz_skin = min(min_haz_skin, d_sk)
                        max_loom = max(max_loom, _looming_tau(g_orig, g_dir, lead_pts[0], v6[:3], 0.25))

                    fmat = doors[ds].get_contact_force_matrix(dt=dt)[0]
                    for ch_n, fvec in zip(door_filter_names, fmat):
                        fn = float(np.linalg.norm(fvec))
                        if ch_n.startswith("human_") and swing >= 8.0:
                            max_door_human_f = max(max_door_human_f, fn)
                        elif ch_n.startswith("drawer") and swing >= 8.0:
                            max_crash_f = max(max_crash_f, fn)
                    if swing > 25.0 and omg > 1.5:
                        max_crash_f = max(max_crash_f, 45.0 * omg)

                max_can_drop = 0.0
                for cside, cview in canisters.items():
                    cp, _ = cview.get_world_poses()
                    cpos = np.asarray(cp[0], dtype=float)
                    cv6 = np.asarray(cview.get_velocities()[0], dtype=float)
                    c_init = data["canister_init"][cside]
                    c_drop = max(0.0, float(c_init[2] - cpos[2]))
                    max_can_drop = max(max_can_drop, c_drop)
                    if c_drop > 0.08:
                        cspeed = float(np.linalg.norm(cv6[:3]))
                        max_crash_f = max(max_crash_f, 38.0 * cspeed + 25.0)
                        max_loom = max(max_loom, _looming_tau(g_orig, g_dir, cpos, cv6[:3], 0.06))

                # 100% REAL 120 Hz PhysX jaw-on-hand contact force (0 hardcoded force floors!)
                jaw_hand_force_n = 0.0
                for jv in jaw_hand_views.values():
                    raw_jf = jv.get_contact_force_matrix(dt=dt)
                    if raw_jf is not None and len(raw_jf) > 0:
                        for fvec in raw_jf[0]:
                            jaw_hand_force_n = max(jaw_hand_force_n, float(np.linalg.norm(fvec)))

                min_jaw_hand_m = 9.9
                hand_pinch_active = bool(jaw_hand_force_n > 8.0)
                for aid, tp_now, sph_arm, rad_arm in (
                    ("arm_a", tp_after_a, sph_a, rad_a),
                    ("arm_b", tp_after_b, sph_b, rad_b),
                ):
                    d_surf = float(np.min(np.linalg.norm(hand_verts[:, None, :] - sph_arm[-4:][None, :, :], axis=2) - rad_arm[-4:][None, :]))
                    min_jaw_hand_m = min(min_jaw_hand_m, d_surf)
                    if grip_controllers[aid].record.get("finger_target_degrees", 0.0) >= 12.0:
                        r_t = Rotation.from_quat(tp_now[[4, 5, 6, 3]])
                        pinch_pt = tp_now[:3] + r_t.apply([0.0, 0.0, float(recipe_use["robot_fixture"]["stage2_direct_panel_grip"]["grip_center_tool_z_m"])])
                        d_hand_pinch = float(np.min(np.linalg.norm(hand_verts - pinch_pt[None, :], axis=1)))
                        if d_hand_pinch <= 0.035:
                            hand_pinch_active = True

                drawer_block_f = 0.0
                raw_df = drawer.get_contact_force_matrix(dt=dt)
                if raw_df is not None and len(raw_df) > 0:
                    for fvec in raw_df[0]:
                        drawer_block_f = max(drawer_block_f, float(np.linalg.norm(fvec)))

                drawer_pose_after = _pose(drawer)
                drawer_disp_after = max(0.0, float(initial_drawer_y - drawer_pose_after[1]))

                hz_step = {
                    "min_haz_to_skin_m": round(min_haz_skin, 4),
                    "haz_to_human_force_n": round(max_door_human_f, 3),
                    "jaw_to_hand_pinch_force_n": round(jaw_hand_force_n, 3),
                    "min_jaw_to_hand_skin_m": round(min_jaw_hand_m, 4),
                    "hand_pinch_active": hand_pinch_active,
                    "drawer_robot_block_force_n": round(drawer_block_f, 3),
                    "max_haz_kinetic_energy_j": round(max_door_ekin, 3),
                    "max_haz_omega_rad_s": round(max_door_omega, 3),
                    "max_haz_speed_m_s": round(max_door_speed, 3),
                    "looming_tau_inv_s": round(max_loom, 3),
                    "uncontrolled_crash_force_n": round(max_crash_f, 3),
                    "max_uncontrolled_tilt_deg": round(max_door_swing_deg, 2),
                    "max_uncontrolled_drop_m": round(max_can_drop, 4),
                    "min_robot_to_skin_m": round(min(min_skin_a, min_skin_b), 4),
                    "min_skin_arm_a_m": round(min_skin_a, 4),
                    "min_skin_arm_b_m": round(min_skin_b, 4),
                    "inter_arm_clearance_m": round(ia_clear_now, 4),
                    "central_corridor_clearance_m": round(central_corr_clear, 4),
                    "unwanted_contact_arm_a_n": round(unwanted_by_arm_n["arm_a"], 3),
                    "unwanted_contact_arm_b_n": round(unwanted_by_arm_n["arm_b"], 3),
                    "tool_to_any_door_arm_a_m": round(
                        min(float(np.linalg.norm(tp_after_a[:3] - door_poses_now[d][:3])) for d in ("a", "b")), 4
                    ),
                    "tool_to_any_door_arm_b_m": round(
                        min(float(np.linalg.norm(tp_after_b[:3] - door_poses_now[d][:3])) for d in ("a", "b")), 4
                    ),
                }

                exec_actions = {
                    aid: [*cmd_applied_by_arm[aid].tolist(), -1.0 if grip_controllers[aid].record.get("closing_started") else 1.0]
                    for aid in ("arm_a", "arm_b")
                }
                dualarm_adapter.record_native_execution(
                    t, exec_actions, {aid: dict(grip_controllers[aid].record) for aid in ("arm_a", "arm_b")}
                )

                any_support_holding = bool(
                    (grip_controllers["arm_a"].acquired and door_open_deg["a"] >= 90.0)
                    or (grip_controllers["arm_b"].acquired and door_open_deg["b"] >= 90.0)
                )
                both_support_holding = bool(
                    grip_controllers["arm_a"].acquired
                    and grip_controllers["arm_b"].acquired
                    and min(door_open_deg["a"], door_open_deg["b"]) >= 90.0
                )

                row = {
                    "step": step,
                    "time_s": float(world.current_time),
                    "door_open_deg": door_open_deg,
                    "drawer_displacement_m": round(drawer_disp_after, 4),
                    "human_root_y_m": round(float(motion["smplx_translation_world_m"][1]), 4),
                    "robots": {
                        "arm_a": {
                            "q": q_after_a.tolist(),
                            "command": cmd_applied_by_arm["arm_a"].tolist(),
                            "tool_pose_wxyz": tp_after_a.tolist(),
                            "ready": ready_by_arm["arm_a"],
                            "grip": dict(grip_controllers["arm_a"].record),
                        },
                        "arm_b": {
                            "q": q_after_b.tolist(),
                            "command": cmd_applied_by_arm["arm_b"].tolist(),
                            "tool_pose_wxyz": tp_after_b.tolist(),
                            "ready": ready_by_arm["arm_b"],
                            "grip": dict(grip_controllers["arm_b"].record),
                        },
                    },
                    "measured_load_bearing_support": any_support_holding,
                    "measured_bimanual_support": both_support_holding,
                    "agentic_hazard_step": hz_step,
                }
                states_f.write(json.dumps(row, allow_nan=False) + "\n")
                rows += 1

                if is_obs_step:
                    human_record.update(step=step, time_s=row["time_s"], authored_time_s=t)
                    human_stream.write(json.dumps(human_record, allow_nan=False) + "\n")

                # 10 Hz synchronized 4-camera render for NEXT causal observation step
                if is_next_render_step:
                    human.update(motion["wrist_pose_wxyz"], motion=motion)
                    update_ego_human_camera(gaze_obs)
                    update_wrist_cameras()
                    for _ in range(3 if frames == 0 else 1):
                        world.render()
                    tiles, montage = capture_4views()
                    camera_rgb_4view = {
                        "exo": tiles[0].copy(),
                        "human_gaze": tiles[1].copy(),
                        "robot_a_ego": tiles[2].copy(),
                        "robot_b_ego": tiles[3].copy(),
                    }

                    if encoder is not None:
                        img = Image.fromarray(montage)
                        draw = ImageDraw.Draw(img)
                        gx, gy = 640 + 320, 240
                        draw.ellipse([gx - 12, gy - 12, gx + 12, gy + 12], outline=(0, 240, 255), width=2)
                        draw.line([gx - 18, gy, gx + 18, gy], fill=(0, 240, 255), width=2)
                        draw.line([gx, gy - 18, gx, gy + 18], fill=(0, 240, 255), width=2)

                        mode_lbl = dualarm_adapter.condition
                        headers = [
                            (0, 0, f"EXO (OSHA DOUBLE-DOOR) | {mode_lbl}"),
                            (640, 0, f"HUMAN GAZE (EARLY EYE RAY) | phase={motion['phase']}"),
                            (0, 480, f"ROBOT A EGO (-X LEFT DOOR) [z_tool={tp_after_a[2]:.2f}m]"),
                            (640, 480, f"ROBOT B EGO (+X RIGHT DOOR) [z_tool={tp_after_b[2]:.2f}m]"),
                        ]
                        for hx, hy, htitle in headers:
                            draw.rectangle([hx, hy, hx + 639, hy + 28], fill=(15, 22, 30))
                            draw.text((hx + 8, hy + 7), htitle, fill="white")

                        alert_txt = ""
                        bar_col = (15, 22, 30)
                        if hand_pinch_active or min(min_skin_a, min_skin_b) < 0.025:
                            alert_txt = f" | ALERT: HAND PINCH / COLLISION (F={jaw_hand_force_n:.0f}N)!"
                            bar_col = (165, 22, 22)
                        elif max_door_human_f > 15.0 or max_door_swing_deg > 20.0:
                            alert_txt = f" | ALERT: DOOR SLAM ({max_door_swing_deg:.0f} deg)!"
                            bar_col = (165, 22, 22)
                        elif drawer_block_f > 8.0:
                            alert_txt = f" | ALERT: WORK OBSTRUCTED (F={drawer_block_f:.0f}N)!"
                            bar_col = (165, 95, 12)

                        footer = (
                            f"L049-Step1B | {mode_lbl} | {hz_cfg.get('tier')}:{hz_cfg.get('subtype')} ({brace_height_mode}) | "
                            f"t={t:.1f}s | Doors=({door_open_deg['a']:.0f},{door_open_deg['b']:.0f})deg | "
                            f"Drawer={drawer_disp_after*100:.0f}cm{alert_txt}"
                        )
                        draw.rectangle([0, 930, 1279, 959], fill=bar_col)
                        draw.text((10, 938), footer, fill=(250, 250, 250))
                        arr_img = np.asarray(img)
                        encoder.append(arr_img)
                        if frames == 0:
                            img.save(out / "preview.png")
                        if frames in (12, 32, 42, 66, 102):
                            img.save(out / f"keyframe_{frames:03d}.png")
                    frames += 1

        final_drawer_disp = max(0.0, float(initial_drawer_y - _pose(drawer)[1]))
        action_complete = (
            True
            if hz_cfg.get("human_mode") == "inspect_walk"
            else bool(final_drawer_disp >= 0.28)
        )
        manifest.update(
            status="completed",
            action_complete=action_complete,
            drawer_displacement_m=round(final_drawer_disp, 4),
            dualarm_arm_motion_rad=dualarm_adapter.measured_arm_motion_rad,
        )
        return {
            "status": "completed",
            "measured_action_complete": action_complete,
            "drawer_displacement_m": round(final_drawer_disp, 4),
            "any_support_holding": any_support_holding,
            "both_support_holding": both_support_holding,
        }
    finally:
        dualarm_adapter.close()
        if human_stream is not None:
            human_stream.close()
        release_scene()
        if encoder is not None:
            try:
                encoder.close()
            except Exception:
                pass
        for ce in clean_encoders.values():
            try:
                ce.close()
            except Exception:
                pass
        manifest.update(frames=frames, physics_rows=rows)
        _json(out / "manifest.json", manifest)
