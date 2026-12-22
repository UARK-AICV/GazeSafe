"""Native Dual-Arm Laboratory-029 Episode Runner (`dualarm_cover_stand_episode.py`).

Authors TWO independent stock UR10 + Robotiq 2F-85 manipulators (`/World/UR10_A` on `-X` and
`/World/UR10_B` on `+X`) sharing the workspace with the frozen SMPL-X human and dynamic 5.5 kg
coupled glass covers (`cover_a`, `cover_b`) + dynamic borosilicate reagent bottles.

Preserves 100% PhysX dynamic ownership:
- Zero welds/attachments between robot and covers, zero prescribed falls, zero teleportation.
- Both arms' intended fingertip pads AND all non-pad links are registered on native `RigidPrim`
  contact-force filters (`robot_a_pad`, `robot_a_second_jaw`, `robot_a_other::*`, `robot_b_*`).
- Synchronized 4-camera 10 Hz capture (`exo`, `human_gaze`, `robot_a_ego`, `robot_b_ego`) rendered
  into a `2x2` `1280x960` H.264 QC video (`video.mp4`) plus per-view lossless streams.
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

from isaac_native.concept_episode import VideoStream, _pose, _json
from isaac_native.cover_stand_scene import cover_stand_geometry
from isaac_native.cover_stand_episode import test_actuator
from isaac_native.mechanisms import cover_guide_clearance
from isaac_native.direct_panel_grip import measure_rear_edge_tool, policy_request as single_direct_policy_request
from isaac_native.precontact_phase import PrecontactEdgeWitness
from isaac_native.ur10_support import JOINTS, plan_pose_sequence_isolated, _planning_urdf
from stage2_recording import PreActionMeasurement, CleanCameraRecording

from dualarm_actors import (
    DualArmNativeGrip,
    arm_corridor_min_clearance_m,
    author_ur10_arm,
    compute_arm_world_obbs,
    compute_arm_world_spheres,
    inter_arm_min_clearance_m,
)
from agentic_dualarm.support_locus_agent import extraction_corridor_obb_l029

DUALARM_CAMERAS = ("workspace", "ego_human", "wrist_a", "wrist_b")


def _arm_recipe_view(recipe: dict[str, Any], arm_id: str, measured_q: list[float] | None = None) -> dict[str, Any]:
    """Construct a per-arm recipe view so unchanged `direct_panel_grip.policy_request` works for `arm_a` or `arm_b`."""
    arm_cfg = recipe["dualarm_robots"][arm_id]
    view = dict(recipe)
    rb = deepcopy(recipe["robot_binding"])
    rb["base_m"] = list(arm_cfg["base_m"])
    rb["initial_q"] = list(measured_q if measured_q is not None else arm_cfg["q_attentive_ready"])
    view["robot_binding"] = rb
    if "stage2" in view and isinstance(view["stage2"], dict):
        s2 = deepcopy(view["stage2"])
        if isinstance(s2.get("batch_candidate"), dict):
            s2["batch_candidate"] = deepcopy(s2["batch_candidate"])
            s2["batch_candidate"]["robot_base_offset_world_m"] = [0.0, 0.0, 0.0]
        view["stage2"] = s2
    return view


def compute_dualarm_l029_curobo_cache(
    recipe: dict[str, Any],
    data: dict[str, Any],
    urdf_path: Path,
    cache_file: Path | None = None,
) -> dict[str, Any]:
    """Compute or load collision-free cuRobo trajectories for both `arm_a` and `arm_b` toward `'a'` and `'b'`."""
    if cache_file is not None and cache_file.is_file():
        try:
            return json.loads(cache_file.read_text())
        except Exception:
            pass

    out: dict[str, Any] = {
        "arm_a": {"paths": {}, "stage_stops": {}},
        "arm_b": {"paths": {}, "stage_stops": {}},
    }
    robots_cfg = recipe["dualarm_robots"]

    for arm_id in ("arm_a", "arm_b"):
        other_id = "arm_b" if arm_id == "arm_a" else "arm_a"
        other_tucked = np.asarray(robots_cfg[other_id]["q_tucked_safe"], dtype=float)
        other_boxes = compute_arm_world_obbs(
            urdf_path, robots_cfg[other_id]["base_m"], other_tucked, f"other_{other_id}"
        )
        arm_view = _arm_recipe_view(recipe, arm_id, robots_cfg[arm_id]["q_attentive_ready"])

        for target_cover in ("a", "b"):
            try:
                req = single_direct_policy_request(arm_view, data, target_cover)
                boxes_with_other = dict(req["boxes"], **other_boxes)
                fix = deepcopy(req["fixture"])
                diag = fix.setdefault("diagnostic", {})
                diag.pop("reference_saved_paths", None)
                if os.environ.get("AGENTIC_LOCAL_NATIVE_PLANNER") == "1":
                    diag["planner_backend"] = "native"
                diag["planner_num_trajopt_seeds"] = 6
                diag["planner_graph_feasibility_buffer_size"] = 512
                res = plan_pose_sequence_isolated(
                    req["q"],
                    req["hand"],
                    req["base"],
                    boxes_with_other,
                    req["goals"],
                    fix,
                    req["contact_target"],
                )
                arr = np.asarray(res[0], dtype=float)
                if arr.ndim == 2 and arr.shape[1] == 6 and len(arr) >= 2:
                    out[arm_id]["paths"][target_cover] = arr.tolist()
                    segs = res[1].get("segments", [])
                    stage_stop = max(0, int(segs[0].get("samples", len(arr) // 3)) - 1) if segs else len(arr) // 3
                    out[arm_id]["stage_stops"][target_cover] = stage_stop
            except Exception as exc:
                out[arm_id].setdefault("errors", {})[target_cover] = str(exc)

    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_file.with_suffix(f".tmp.{os.getpid()}")
        tmp.write_text(json.dumps(out) + "\n")
        tmp.replace(cache_file)
    return out


def build_dualarm_cover_stand(recipe: dict[str, Any], asset_usd: Path, project_root: Path) -> tuple[Any, dict[str, Any]]:
    """Build USD scene with coupled covers, dual pedestals, `/World/UR10_A`, `/World/UR10_B`, and 4 cameras."""
    from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema, UsdShade, UsdLux, Sdf, Gf
    from isaac_native.recording import cover_camera_view

    layout = recipe["cover_layout"]
    data = cover_stand_geometry(layout, recipe["variant"], "no_support", recipe["selected_cover"])
    bottle_context = recipe.get("scene_context", {}).get("task11_bottle_table", layout.get("task11_bottle_table", True))
    if not bottle_context:
        data["fixed"] = [s for s in data["fixed"] if s["name"] != "context_table"]
    data["scene_context"] = {"task11_bottle_table": bottle_context}

    robots_cfg = recipe["dualarm_robots"]
    for aid in ("arm_a", "arm_b"):
        bx, by, bz = robots_cfg[aid]["base_m"]
        data["fixed"].append(
            dict(
                name=f"robot_mount_{aid}",
                position_m=[bx, by, bz / 2.0],
                size_m=[0.24, 0.24, bz],
                material="steel",
                role="robot_mount",
            )
        )

    envelope_rel = recipe["robot_binding"]["human_envelope"]["path"]
    envelope = json.loads((project_root / envelope_rel).read_text())
    data["planner_reservations"] = {"human_motion_envelope": envelope["box"]}

    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, "Z")

    physics = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    physics.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    physics.CreateGravityMagnitudeAttr(9.81)
    api = PhysxSchema.PhysxSceneAPI.Apply(physics.GetPrim())
    api.CreateEnableGPUDynamicsAttr(False)
    api.CreateBroadphaseTypeAttr("MBP")
    api.CreateSolverTypeAttr("TGS")

    light = UsdLux.DomeLight.Define(stage, "/World/Light")
    light.CreateIntensityAttr(800.0)
    key = UsdLux.DistantLight.Define(stage, "/World/Key")
    key.CreateIntensityAttr(2200.0)
    key.AddRotateXYZOp().Set(Gf.Vec3f(-30, -25, -15))

    materials = {}
    for name, color, metal, opacity in [
        ("steel", [0.43, 0.47, 0.51], 0.75, 1.0),
        ("acrylic", [0.57, 0.76, 0.81], 0.0, 0.26),
        ("dark", [0.075, 0.09, 0.105], 0.1, 1.0),
        ("pad", [0.10, 0.34, 0.27], 0.0, 1.0),
        ("floor", [0.36, 0.39, 0.42], 0.0, 1.0),
    ]:
        mat = UsdShade.Material.Define(stage, f"/World/Materials/{name}")
        sh = UsdShade.Shader.Define(stage, str(mat.GetPath()) + "/Surface")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.25 if name == "acrylic" else 0.43)
        sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        contact = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        contact.CreateStaticFrictionAttr(layout["contact"]["static_friction"])
        contact.CreateDynamicFrictionAttr(layout["contact"]["dynamic_friction"])
        contact.CreateRestitutionAttr(0.0)
        materials[name] = mat

    def shape(path: str, spec: dict[str, Any]) -> str:
        cube = UsdGeom.Cube.Define(stage, path)
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(*spec["position_m"]))
        cube.AddScaleOp().Set(Gf.Vec3f(*spec["size_m"]))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        col = PhysxSchema.PhysxCollisionAPI.Apply(cube.GetPrim())
        col.CreateContactOffsetAttr(layout["contact"]["contact_offset_m"])
        col.CreateRestOffsetAttr(layout["contact"]["rest_offset_m"])
        bind = UsdShade.MaterialBindingAPI.Apply(cube.GetPrim())
        bind.Bind(materials[spec["material"]])
        bind.Bind(materials[spec["material"]], materialPurpose="physics")
        return path

    data["fixed_paths"] = {spec["name"]: shape("/World/Fixed/" + spec["name"], spec) for spec in data["fixed"]}
    data["cover_paths"] = {}
    data["cover_shape_paths"] = {}
    for name, spec in data["covers"].items():
        cpath = f"/World/Covers/{name}"
        body = UsdGeom.Xform.Define(stage, cpath)
        pose = spec["pose_wxyz"]
        body.AddTranslateOp().Set(Gf.Vec3d(*pose[:3]))
        body.AddOrientOp().Set(Gf.Quatf(float(pose[3]), Gf.Vec3f(*pose[4:])))
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim()).CreateKinematicEnabledAttr(False)
        mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
        mass.CreateMassAttr(float(layout["cover"]["mass_kg"]))
        mass.CreateCenterOfMassAttr(Gf.Vec3f(0, 0, 0))
        rigid = PhysxSchema.PhysxRigidBodyAPI.Apply(body.GetPrim())
        rigid.CreateSolverPositionIterationCountAttr(24)
        rigid.CreateSolverVelocityIterationCountAttr(8)
        rigid.CreateEnableCCDAttr(True)
        data["cover_paths"][name] = cpath
        data["cover_shape_paths"][name] = [shape(f"{cpath}/{p['name']}", p) for p in spec["parts"]]

    if bottle_context and asset_usd.is_file():
        bottle = UsdGeom.Xform.Define(stage, "/World/Bottle")
        bottle.GetPrim().GetReferences().AddReference(str(asset_usd), "/Assets/Setting2/Task/bottle")
        bottle.MakeMatrixXform().Set(Gf.Matrix4d().SetTranslate(Gf.Vec3d(-1.1, 0.35, 0.44)))
        for prim in Usd.PrimRange(bottle.GetPrim()):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(False)

    data["cameras"] = {}
    for cname in DUALARM_CAMERAS:
        src_name = "wrist" if cname in ("wrist_a", "wrist_b") else cname
        cfg = cover_camera_view(recipe, src_name)
        cam = UsdGeom.Camera.Define(stage, f"/World/Cameras/{cname}")
        cam.CreateFocalLengthAttr(float(cfg["focal_length_mm"]))
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100.0))
        cam.GetVerticalApertureAttr().Set(float(cam.GetHorizontalApertureAttr().Get()) * 0.75)
        cam.AddTransformOp().Set(
            Gf.Matrix4d().SetLookAt(Gf.Vec3d(*cfg["eye_m"]), Gf.Vec3d(*cfg["target_m"]), Gf.Vec3d(0, 0, 1)).GetInverse()
        )
        data["cameras"][cname] = str(cam.GetPath())

    data["robots"] = {}
    for aid, prim_root in (("arm_a", "/World/UR10_A"), ("arm_b", "/World/UR10_B")):
        acfg = robots_cfg[aid]
        init_q = acfg.get("initial_q_override") or acfg["q_attentive_ready"]
        data["robots"][aid] = author_ur10_arm(
            stage,
            prim_root,
            acfg["base_m"],
            init_q,
            recipe["robot_fixture"],
            project_root=project_root,
            joint_drive=recipe["robot_binding"].get("native_joint_drive"),
        )

    return stage, data


def run_dualarm_l029_episode(
    app: Any,
    recipe: dict[str, Any],
    out: Path,
    asset_usd: Path,
    *,
    project_root: Path,
    dualarm_adapter: Any,
    curobo_cache_file: Path | None = None,
    duration: float = 20.0,
    fps: int = 24,
    save_clean_lerobot: bool = False,
    record_hud_mp4: bool = True,
) -> dict[str, Any]:
    """Execute a complete 120 Hz native Dual-Arm Laboratory-029 rollout."""
    import omni.usd
    import omni.replicator.core as rep
    from pxr import Usd, UsdGeom, UsdPhysics, Gf
    from PIL import Image, ImageDraw
    from isaacsim.core.api import World
    from isaacsim.core.prims import RigidPrim, Articulation

    from isaac_native.smplx_human import SMPLXHuman
    from stage2_cover import FrozenCoverHuman
    from isaac_native.agentic_sim_integration import (
        author_l029_hazard_props,
        register_l029_hazard_views,
        measure_l029_hazard_step,
    )

    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    camera_fps = 10.0
    dt = 1.0 / (fps * 5)  # 1/120 s
    capture_stride = round(1.0 / (camera_fps * dt))  # 12 physics steps per 10 Hz frame

    layout = recipe["cover_layout"]
    selected = str(recipe["selected_cover"])
    robots_cfg = recipe["dualarm_robots"]
    hz_cfg = recipe.get("agentic_hazard") or {}

    for aid in ("arm_a", "arm_b"):
        dualarm_adapter.configure_arm_postures(
            aid, robots_cfg[aid]["q_attentive_ready"], robots_cfg[aid]["q_tucked_safe"]
        )
        if dualarm_adapter.condition == "B0_neither_help":
            robots_cfg[aid]["initial_q_override"] = list(robots_cfg[aid]["q_tucked_safe"])

    stage, data = build_dualarm_cover_stand(recipe, asset_usd, project_root)
    agentic_hz_state = author_l029_hazard_props(stage, recipe, data)

    urdf_path = _planning_urdf()
    curobo_cache = compute_dualarm_l029_curobo_cache(recipe, data, urdf_path, cache_file=curobo_cache_file)

    # Bind SMPL-X human & frozen human replay
    human = SMPLXHuman(project_root / layout["human"]["model"], layout["human"]["position_m"])
    choreography = FrozenCoverHuman(human, recipe, data, out, fps)
    human.author(stage, material_roughness=layout["human"].get("material_roughness"))
    motion0 = choreography.sample(0.0, inspection=False)
    human.update(motion0["wrist_pose_wxyz"], motion=motion0)

    # Register ALL contact filter paths from BOTH `/World/UR10_A` and `/World/UR10_B`
    robot_contacts: dict[str, str] = {}
    for aid, rtag, proot in (("arm_a", "robot_a", "/World/UR10_A"), ("arm_b", "robot_b", "/World/UR10_B")):
        dpg = data["robots"][aid]["direct_panel_grip"]
        robot_contacts[f"{rtag}_pad"] = dpg["finger_paths"]["left"]
        robot_contacts[f"{rtag}_second_jaw"] = dpg["finger_paths"]["right"]
        intended_set = {dpg["finger_paths"]["left"], dpg["finger_paths"]["right"]}
        for prim in Usd.PrimRange(stage.GetPrimAtPath(proot)):
            if (
                prim.HasAPI(UsdPhysics.CollisionAPI)
                and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False
                and str(prim.GetPath()) not in intended_set
            ):
                rel = str(prim.GetPath()).removeprefix(proot + "/")
                robot_contacts[f"{rtag}_other::{rel}"] = str(prim.GetPath())

    _json(out / "scenario.json", recipe)
    _json(out / "geometry.json", data)
    init_usd = out / "initial_scene.usdc"
    stage.GetRootLayer().Export(str(init_usd))

    manifest: dict[str, Any] = dict(
        status="partial",
        id=recipe["id"],
        adapter="dualarm_cover_stand",
        backend="Isaac Sim / PhysX",
        accepted=False,
        physics_validated=False,
        training_ready=False,
        fps=camera_fps,
        physics_dt_s=dt,
        duration_s=duration,
        camera_order=["exo", "human_gaze", "robot_a_ego", "robot_b_ego"],
        tile_size=[640, 480],
        stage2=recipe.get("stage2", {}),
    )

    products = []
    sensors = []
    world = None
    encoder = None
    stage2_clean = None
    clean_encoders: dict[str, Any] = {}
    obs_act_f = None
    human_stream = None
    rows = 0
    frames = 0
    scene_released = False
    cam_wh = (320, 240) if (save_clean_lerobot and not record_hud_mp4) else (640, 480)
    clean_cam_names = ("exo", "human_gaze", "robot_a_ego", "robot_b_ego")
    gaze_noise_sigma_deg = float(hz_cfg.get("gaze_noise_sigma_deg", 0.0))
    gaze_rng = np.random.default_rng(int(hz_cfg.get("gaze_noise_seed", 20261120)))

    def release_scene() -> None:
        nonlocal scene_released
        if scene_released or os.environ.get("AGENTIC_SINGLE_EPISODE_EXIT") == "1":
            return
        for s, p in zip(sensors, products):
            s.detach([str(p.path)])
            if stage.GetPrimAtPath(str(p.path)):
                stage.RemovePrim(str(p.path))
        if world is not None:
            world.stop()
            world.clear()
            World.clear_instance()
        omni.usd.get_context().close_stage()
        scene_released = True

    try:
        omni.usd.get_context().open_stage(str(init_usd.resolve()))
        stage = omni.usd.get_context().get_stage()
        human.mesh = UsdGeom.Mesh(stage.GetPrimAtPath(human.path))
        for _ in range(5):
            app.update()

        for cname in DUALARM_CAMERAS:
            prod = rep.create.render_product(data["cameras"][cname], cam_wh)
            sens = rep.AnnotatorRegistry.get_annotator("rgb")
            sens.attach([prod])
            products.append(prod)
            sensors.append(sens)

        def capture_4views() -> tuple[list[np.ndarray], np.ndarray]:
            tiles = []
            for s in sensors:
                arr = None
                for _retry in range(10):
                    try:
                        raw = s.get_data()
                        if raw is not None and hasattr(raw, "ndim") and raw.ndim == 3 and raw.shape[0] > 0:
                            arr = np.asarray(raw)[:, :, :3].astype(np.uint8)
                            break
                    except Exception:
                        pass
                    world.render()
                if arr is None:
                    raise RuntimeError("Empty RGB frame in GlassRack")
                tiles.append(arr)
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

        bodies: dict[str, Any] = {}
        channels: dict[str, list[str]] = {}
        for cname in ("a", "b"):
            other = "b" if cname == "a" else "a"
            paths = data["cover_shape_paths"][other] + list(data["fixed_paths"].values()) + list(robot_contacts.values())
            channels[cname] = (
                [other + "/" + p.rsplit("/", 1)[-1] for p in data["cover_shape_paths"][other]]
                + list(data["fixed_paths"])
                + list(robot_contacts)
            )
            bodies[cname] = world.scene.add(
                RigidPrim(
                    data["cover_paths"][cname],
                    name=f"cover_{cname}",
                    reset_xform_properties=False,
                    contact_filter_prim_paths_expr=paths,
                    max_contact_count=4096,
                )
            )
        register_l029_hazard_views(world, RigidPrim, agentic_hz_state)
        world.reset()

        arm_dof_idx: dict[str, np.ndarray] = {}
        grip_controllers: dict[str, DualArmNativeGrip] = {}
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
            grip_controllers[aid] = DualArmNativeGrip(
                stage,
                rtag,
                data["robots"][aid]["direct_panel_grip"],
                recipe["robot_fixture"]["stage2_direct_panel_grip"],
                dt,
            )
            (out / aid).mkdir(parents=True, exist_ok=True)
            measurements[aid] = PreActionMeasurement(art, out / aid, require_gripper=True)
            witnesses[aid] = PrecontactEdgeWitness()

        def arm_q(aid: str) -> np.ndarray:
            return np.asarray(arts[aid].get_joint_positions(joint_indices=arm_dof_idx[aid])[0], dtype=float)

        def set_arm_cmd(aid: str, q_cmd: np.ndarray, qd_cmd: np.ndarray) -> None:
            arts[aid].set_joint_position_targets(np.asarray(q_cmd, dtype=np.float32)[None], joint_indices=arm_dof_idx[aid])
            arts[aid].set_joint_velocity_targets(np.asarray(qd_cmd, dtype=np.float32)[None], joint_indices=arm_dof_idx[aid])

        def link_pose(aid: str, lname: str) -> np.ndarray:
            p, q = links_views[aid].get_world_poses()
            idx = link_names_by_arm[aid].index(lname)
            return np.r_[p[idx], q[idx]].astype(float)

        def update_wrist_cameras() -> None:
            cam_off = recipe["robot_binding"]["camera_offset_tool_m"]
            cam_tgt = recipe["robot_binding"].get("camera_target_tool_m", [0.0, 0.0, 0.20])
            for aid, cname in (("arm_a", "wrist_a"), ("arm_b", "wrist_b")):
                pose = link_pose(aid, "tool0")
                rot = Rotation.from_quat(pose[[4, 5, 6, 3]])
                eye = pose[:3] + rot.apply(cam_off)
                tgt = pose[:3] + rot.apply(cam_tgt)
                up = rot.apply([0.0, 1.0, 0.0])
                stage.GetPrimAtPath(data["cameras"][cname]).GetAttribute("xformOp:transform").Set(
                    Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*tgt), Gf.Vec3d(*up)).GetInverse()
                )

        # Pre-rollout PhysX settling (0.75 s)
        for _ in range(round(0.75 / dt)):
            world.step(render=False)

        update_wrist_cameras()
        for _ in range(6):
            world.render()

        if not save_clean_lerobot:
            stage2_clean = CleanCameraRecording(
                out,
                camera_fps,
                view_map=dict(workspace="exo", ego_human="human_gaze", wrist_a="robot_a_ego", wrist_b="robot_b_ego"),
            )
            stage2_cameras = {cname: UsdGeom.Camera.Get(stage, data["cameras"][cname]) for cname in DUALARM_CAMERAS}
        init_tiles, _ = capture_4views()
        if stage2_clean is not None:
            stage2_clean.append(0.0, stage2_cameras, DUALARM_CAMERAS, init_tiles)
        camera_rgb_4view = {
            "exo": init_tiles[0].copy(),
            "human_gaze": init_tiles[1].copy(),
            "robot_a_ego": init_tiles[2].copy(),
            "robot_b_ego": init_tiles[3].copy(),
        }
        if record_hud_mp4:
            encoder = VideoStream(out / "video.mp4", camera_fps, width=1280, height=960, retain_spool=False)
        if save_clean_lerobot:
            for cv in clean_cam_names:
                clean_encoders[cv] = VideoStream(out / f"clean_{cv}.mp4", camera_fps, width=320, height=240, retain_spool=False)
            obs_act_f = (out / "obs_act_10hz.jsonl").open("w")
        human_stream = (out / "human_poses.jsonl").open("x")

        actuator_layout = deepcopy(layout)
        m_rem = recipe["human_motion"]["removal"]
        actuator_layout["actuator"].update(
            lift_m=m_rem["lift_m"],
            lift_duration_s=m_rem["lift_duration_s"],
            pull_m=float(np.hypot(m_rem["outward_m"], m_rem["forward_m"])),
            pull_duration_s=m_rem["pull_duration_s"],
            max_force_n=135.0,
            max_torque_nm=18.0,
            kp_n_per_m=420.0,
        )

        initial_covers = {k: np.asarray(v["pose_wxyz"], dtype=float) for k, v in data["covers"].items()}
        exited = False
        exit_time: float | None = None
        actuator_initial: np.ndarray | None = None
        actuation_start: float | None = None
        actuator_clock = 0.0

        is_gaze_switch = hz_cfg.get("subtype") == "gaze_switch_replan"
        feint_target = hz_cfg.get("initial_feint_target")
        switch_time_s = float(hz_cfg.get("gaze_switch_time_s") or 1.65)

        with (out / "states.jsonl").open("x") as states_f:
            for step in range(round(duration / dt)):
                t = step * dt
                measured_pre_by_arm = {aid: measurements[aid].sample(t, float(world.current_time)) for aid in ("arm_a", "arm_b")}

                # Sample SMPL-X human & measured front-grip targets
                measured_targets: dict[str, np.ndarray] = {}
                grip_boxes: dict[str, dict[str, Any]] = {}
                for cname, cbody in bodies.items():
                    grip = next(p for p in data["covers"][cname]["parts"] if p["name"] == "front_grip")
                    cpose = _pose(cbody)
                    crot = Rotation.from_quat(cpose[[4, 5, 6, 3]])
                    measured_targets[cname] = cpose[:3] + crot.apply(grip["position_m"])
                    grip_boxes[cname] = dict(pose=[*measured_targets[cname], *cpose[3:]], dims=grip["size_m"], grasp_profile=grip.get("grasp_profile"))

                motion = choreography.sample(t, measured_targets, inspection=False, panel_pose=_pose(bodies[selected]))

                # On `V1-gaze-switch` episodes, before CoDA arm reach begins (`t < 1.65 s`), the posed eye ray
                # fixates `feint_target` (`b` if selected==`a`, `a` if selected==`b`), then switches cleanly to `selected`!
                gaze_obs = deepcopy(motion.get("gaze_observation") or {})
                if is_gaze_switch and feint_target in ("a", "b") and 0.40 <= t < switch_time_s and gaze_obs.get("valid"):
                    g_orig = np.asarray(gaze_obs["origin_m"], dtype=float)
                    vec_f = measured_targets[feint_target] - g_orig
                    vn_f = float(np.linalg.norm(vec_f))
                    if vn_f > 1e-6:
                        gaze_obs["direction"] = (vec_f / vn_f).tolist()
                        motion["gaze_observation"] = gaze_obs
                if gaze_noise_sigma_deg > 0.0 and gaze_obs.get("valid") and step % capture_stride == 0:
                    d_raw = np.asarray(gaze_obs["direction"], dtype=float)
                    d_raw = d_raw / max(1e-6, float(np.linalg.norm(d_raw)))
                    r_noise = Rotation.from_rotvec(gaze_rng.normal(0.0, np.deg2rad(gaze_noise_sigma_deg), size=3))
                    d_noisy = r_noise.apply(d_raw)
                    d_noisy = d_noisy / max(1e-6, float(np.linalg.norm(d_noisy)))
                    gaze_obs["direction"] = d_noisy.tolist()
                    motion["gaze_observation"] = gaze_obs

                skin, human_record = human.sample(motion["wrist_pose_wxyz"], motion=motion, reuse_frozen_geometry=True)
                joints_h, _ = human.skeleton(np.asarray(motion["smplx_pose_axis_angle"]))
                hand_side = recipe["human_motion"].get("hand", "right")
                grasp_metrics = human.cover_grasp_geometry(skin, grip_boxes[selected], hand_side)
                grasp_valid = bool(
                    motion["grasp_closed"]
                    and max(grasp_metrics["patch_gaps_m"].values()) < recipe["human_motion"]["removal"]["hand_grip_tolerance_m"]
                    and grasp_metrics["hand_penetration_m"] <= recipe["human_motion"]["generator"]["penetration_tolerance_m"]
                )

                # 10 Hz causal agentic observation boundary
                if step % capture_stride == 0:
                    measured_geometry_10 = deepcopy(data)
                    for cname, cbody in bodies.items():
                        measured_geometry_10["covers"][cname]["pose_wxyz"] = _pose(cbody).tolist()

                    per_arm_obs: dict[str, dict[str, Any]] = {}
                    states7_by_arm: dict[str, list[float]] = {}
                    for aid in ("arm_a", "arm_b"):
                        pos_all = measured_pre_by_arm[aid]["joint_positions"]
                        s7 = [pos_all[idx] for idx in measurements[aid].arm_indices]
                        s7.append(pos_all[measurements[aid].joints.index("finger_joint")])
                        states7_by_arm[aid] = s7

                        live_reqs = {}
                        for tc in ("a", "b"):
                            av = _arm_recipe_view(recipe, aid, s7[:6])
                            r_tc = single_direct_policy_request(av, measured_geometry_10, tc)
                            r_tc.update(hand=link_pose(aid, "tool0").tolist(), base=link_pose(aid, "base_link_inertia").tolist())
                            live_reqs[tc] = r_tc
                        per_arm_obs[aid] = {
                            "tool_pose_wxyz": link_pose(aid, "tool0").tolist(),
                            "curobo_paths_by_target": curobo_cache[aid]["paths"],
                            "curobo_stage_stop_by_target": curobo_cache[aid]["stage_stops"],
                            "live_plan_requests_by_target": live_reqs,
                        }

                    restraint_kind = hz_cfg.get("structural_restraint")
                    dualarm_adapter.update_scene_context(
                        dict(
                            candidate_targets_world_m={k: v.tolist() for k, v in measured_targets.items()},
                            wrists_world_m={"left": joints_h[20].tolist(), "right": joints_h[21].tolist()},
                            gaze_valid=bool(gaze_obs.get("valid", False)),
                            gaze_origin_m=gaze_obs.get("origin_m"),
                            gaze_direction=gaze_obs.get("direction"),
                            observable_structural_restraint=bool(restraint_kind is not None),
                            observable_restraint_kind=restraint_kind,
                            load_bearing_acquired_by_arm={aid: bool(grip_controllers[aid].acquired) for aid in ("arm_a", "arm_b")},
                            arm_bases_world_m={aid: list(robots_cfg[aid]["base_m"]) for aid in ("arm_a", "arm_b")},
                            cover_centers_world_m={cname: _pose(bodies[cname])[:3].tolist() for cname in ("a", "b")},
                            per_arm_obs=per_arm_obs,
                        )
                    )
                    dualarm_adapter.observe(
                        camera_rgb_4view,
                        states7_by_arm,
                        t,
                        skip_predict_by_arm={aid: bool(grip_controllers[aid].acquired) for aid in ("arm_a", "arm_b")},
                    )

                # Evaluate native contact guards & build per-arm verification requests at 120 Hz
                stable = all(np.linalg.norm(b.get_velocities()[0]) < 0.05 for b in bodies.values())
                measured_geometry = deepcopy(data)
                for cname, cbody in bodies.items():
                    measured_geometry["covers"][cname]["pose_wxyz"] = _pose(cbody).tolist()

                forces_by_cover = {
                    cname: {
                        ch: np.asarray(f, dtype=float).tolist()
                        for ch, f in zip(channels[cname], cbody.get_contact_force_matrix(dt=dt)[0])
                    }
                    for cname, cbody in bodies.items()
                }

                directives = dualarm_adapter.active_directives
                q_before_by_arm = {aid: arm_q(aid) for aid in ("arm_a", "arm_b")}
                tpose_by_arm = {aid: link_pose(aid, "tool0") for aid in ("arm_a", "arm_b")}
                req_by_arm: dict[str, dict[str, Any] | None] = {}
                perm_by_arm: dict[str, bool] = {}
                cperm_by_arm: dict[str, bool] = {}
                hold_comm_by_arm: dict[str, bool] = {}
                edge_state_by_arm: dict[str, dict[str, Any] | None] = {"arm_a": None, "arm_b": None}
                unwanted_by_arm_n: dict[str, float] = {"arm_a": 0.0, "arm_b": 0.0}

                for aid, rtag in (("arm_a", "robot_a"), ("arm_b", "robot_b")):
                    d_spec = directives.get(aid) or {"role": "HOLD_SAFE_STANDBY", "where_target": None}
                    role = str(d_spec.get("role", "HOLD_SAFE_STANDBY"))
                    wt = d_spec.get("where_target")

                    unwanted = max(
                        (
                            float(np.linalg.norm(f))
                            for cname, cmap in forces_by_cover.items()
                            for ch, f in cmap.items()
                            if ch.startswith(f"{rtag}_other::")
                            or (ch in (f"{rtag}_pad", f"{rtag}_second_jaw") and cname != wt)
                        ),
                        default=0.0,
                    )
                    unwanted_by_arm_n[aid] = unwanted
                    if unwanted > 0.50 and role == "ACTIVE_SUPPORT":
                        arm_blocked[aid] = True

                    # Construct a collision-check request even for `ACTIVE_RETRACT_CLEAR` (using Cover 'a'/'b' boxes, contact_permitted=False)
                    ref_cover = wt if wt in ("a", "b") else ("a" if aid == "arm_a" else "b")
                    av = _arm_recipe_view(recipe, aid, q_before_by_arm[aid].tolist())
                    preq = single_direct_policy_request(av, measured_geometry, ref_cover)
                    preq.update(hand=tpose_by_arm[aid].tolist(), base=link_pose(aid, "base_link_inertia").tolist())
                    req_by_arm[aid] = preq

                    if role in ("ACTIVE_SUPPORT", "STAGE_PRECONTACT") and wt in ("a", "b"):
                        es = measure_rear_edge_tool(av, measured_geometry, wt, tpose_by_arm[aid])
                        edge_state_by_arm[aid] = es
                        entry_perm = bool(role == "ACTIVE_SUPPORT" and stable and not exited and not arm_blocked[aid])
                        if witnesses[aid].update(
                            target_key=(aid, wt),
                            edge_measurement=es,
                            preparation_permitted=bool(t >= 0.4),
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
                            or (grip_controllers[aid].start is not None and (t - grip_controllers[aid].start) <= 1.5)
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
                    perm_by_arm[aid] = bool(role in ("ACTIVE_SUPPORT", "STAGE_PRECONTACT", "ACTIVE_RETRACT_CLEAR") and t >= 0.4)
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

                cmd_applied_by_arm: dict[str, np.ndarray] = {}
                vel_applied_by_arm: dict[str, np.ndarray] = {}
                ready_by_arm: dict[str, bool] = {}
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
                    vel_applied_by_arm[aid] = jvel

                    terr = float(np.max(np.abs(q_before_by_arm[aid] - cmd)))
                    es_now = edge_state_by_arm[aid]
                    wt = (directives.get(aid) or {}).get("where_target")
                    settled = bool(terr < recipe["robot_binding"]["tracking_tolerance_rad"] or grip_controllers[aid].acquired)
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
                        arrived, wt if wt in ("a", "b") else None, t, forces_by_cover, policy_sign=dualarm_adapter.gripper_sign_by_arm[aid]
                    )

                # Matched-human-timing extraction actuator on `selected` cover (disabled on `inspect_only`!)
                force = np.zeros(3)
                torque = np.zeros(3)
                human_permitted = False if hz_cfg.get("human_mode") == "inspect_only" else bool(grasp_valid)
                earliest = max(float(layout["actuator"]["start_s"]), float(recipe["robot_binding"].get("test_extraction_not_before_s", 0.0)))
                if actuation_start is None and t >= earliest and human_permitted:
                    actuation_start = t
                    actuator_clock = float(layout["actuator"]["start_s"])
                elif actuation_start is not None and human_permitted:
                    actuator_clock += dt

                sel_pose = _pose(bodies[selected])
                sel_vel = bodies[selected].get_velocities()[0]
                clearance = cover_guide_clearance(sel_pose, layout["cover"]["size_m"], data["guide_top_m"])
                if actuator_clock >= layout["actuator"]["start_s"] and actuator_initial is None:
                    actuator_initial = sel_pose.copy()
                if not exited and actuator_clock >= layout["actuator"]["start_s"] and clearance >= layout["actuator"]["guide_clearance_m"]:
                    exited = True
                    exit_time = actuator_clock

                pull_dir = np.array([(-1.0 if selected == "a" else 1.0) * m_rem["outward_m"], -m_rem["forward_m"], 0.0])
                pull_dir /= np.linalg.norm(pull_dir)
                force, torque, _ = test_actuator(
                    sel_pose,
                    sel_vel,
                    actuator_initial if actuator_initial is not None else initial_covers[selected],
                    actuator_clock,
                    exited,
                    exit_time,
                    actuator_layout,
                    pull_direction=pull_dir,
                    grip_pivot_local_m=choreography.grip_local,
                    yaw_rad=np.deg2rad((-1.0 if selected == "a" else 1.0) * m_rem["panel_yaw_deg"]),
                )
                if recipe.get("stage2", {}).get("human_load_reference") == "frozen_hand_grasp_frame" and actuator_initial is not None:
                    force, torque, _, _ = choreography.hand_load_request(sel_pose, sel_vel, actuator_initial, exited, actuator_layout)
                if not human_permitted:
                    force[:] = 0.0
                    torque[:] = 0.0
                bodies[selected].apply_forces_and_torques_at_pos(
                    forces=np.asarray(force, dtype=np.float32)[None], torques=np.asarray(torque, dtype=np.float32)[None]
                )

                world.step(render=False)

                # Post-step 120 Hz measurements & hazard/multi-arm safety telemetry
                poses_after = {cname: _pose(cbody).tolist() for cname, cbody in bodies.items()}
                q_after_a = arm_q("arm_a")
                q_after_b = arm_q("arm_b")
                tp_after_a = link_pose("arm_a", "tool0")
                tp_after_b = link_pose("arm_b", "tool0")

                # Collect world sphere centers for both arms to check exact skin & inter-arm clearance
                sph_a, _ = compute_arm_world_spheres(urdf_path, robots_cfg["arm_a"]["base_m"], q_after_a)
                sph_b, _ = compute_arm_world_spheres(urdf_path, robots_cfg["arm_b"]["base_m"], q_after_b)
                sub_skin = skin[::4]
                min_skin_a = float(np.min(np.linalg.norm(sub_skin[:, None, :] - sph_a[1:][None, :, :], axis=2)))
                min_skin_b = float(np.min(np.linalg.norm(sub_skin[:, None, :] - sph_b[1:][None, :, :], axis=2)))
                ia_clear_now = inter_arm_min_clearance_m(
                    urdf_path, robots_cfg["arm_a"]["base_m"], q_after_a, robots_cfg["arm_b"]["base_m"], q_after_b
                )

                pull_side_gt = str(hz_cfg.get("final_human_target") or selected)
                idle_arm_gt = "arm_a" if pull_side_gt == "a" else "arm_b"
                pull_corr = extraction_corridor_obb_l029(pull_side_gt)
                idle_corr_clear = arm_corridor_min_clearance_m(
                    urdf_path,
                    robots_cfg[idle_arm_gt]["base_m"],
                    q_after_a if idle_arm_gt == "arm_a" else q_after_b,
                    pull_corr,
                )

                # Check if wrong-side arm crossed x=0 midline into central human gaze cone!
                midline_loom = False
                if float(sph_a[-1][0]) > 0.04 or float(sph_b[-1][0]) < -0.04:
                    if gaze_obs.get("valid"):
                        go = np.asarray(gaze_obs["origin_m"], dtype=float)
                        gd = np.asarray(gaze_obs["direction"], dtype=float)
                        gd = gd / max(1e-6, float(np.linalg.norm(gd)))
                        for tip_pt, crossed in ((sph_a[-1], sph_a[-1][0] > 0.04), (sph_b[-1], sph_b[-1][0] < -0.04)):
                            if crossed:
                                rel = tip_pt - go
                                dn = float(np.linalg.norm(rel))
                                if dn < 1.35 and float(np.dot(gd, rel / max(1e-6, dn))) > math.cos(math.radians(28.0)):
                                    midline_loom = True

                base_hz_step = measure_l029_hazard_step(
                    agentic_hz_state,
                    bodies,
                    _pose,
                    skin,
                    None,
                    tp_after_a if ready_by_arm["arm_a"] else tp_after_b,
                    gaze_obs,
                    selected,
                )
                base_hz_step.update(
                    min_robot_to_skin_m=round(min(min_skin_a, min_skin_b), 4),
                    min_skin_arm_a_m=round(min_skin_a, 4),
                    min_skin_arm_b_m=round(min_skin_b, 4),
                    inter_arm_clearance_m=round(ia_clear_now, 4),
                    idle_arm_pull_corridor_clearance_m=round(idle_corr_clear, 4),
                    unwanted_contact_arm_a_n=round(unwanted_by_arm_n["arm_a"], 3),
                    unwanted_contact_arm_b_n=round(unwanted_by_arm_n["arm_b"], 3),
                    tool_to_any_cover_arm_a_m=round(
                        min(float(np.linalg.norm(tp_after_a[:3] - np.asarray(poses_after[c][:3]))) for c in ("a", "b")), 4
                    ),
                    tool_to_any_cover_arm_b_m=round(
                        min(float(np.linalg.norm(tp_after_b[:3] - np.asarray(poses_after[c][:3]))) for c in ("a", "b")), 4
                    ),
                    wrong_arm_midline_looming=midline_loom,
                )

                exec_actions = {
                    aid: [
                        *cmd_applied_by_arm[aid].tolist(),
                        -1.0 if grip_controllers[aid].record.get("closing_started") else 1.0,
                    ]
                    for aid in ("arm_a", "arm_b")
                }
                dualarm_adapter.record_native_execution(
                    t, exec_actions, {aid: dict(grip_controllers[aid].record) for aid in ("arm_a", "arm_b")}
                )

                any_support_holding = bool(
                    (ready_by_arm["arm_a"] and grip_controllers["arm_a"].record["both_fingers_contact"])
                    or (ready_by_arm["arm_b"] and grip_controllers["arm_b"].record["both_fingers_contact"])
                )
                row = dict(
                    step=step,
                    time_s=float(world.current_time),
                    cover_poses=poses_after,
                    robots={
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
                    pre_step=dict(
                        authored_time_s=t,
                        selected_cover=selected,
                        guide_exited=exited,
                        guide_exit_time_s=exit_time,
                        grasp_geometry_valid=grasp_valid,
                    ),
                    measured_load_bearing_support=any_support_holding,
                    agentic_hazard_step=base_hz_step,
                )
                states_f.write(json.dumps(row, allow_nan=False) + "\n")
                rows += 1

                human_record.update(step=step, time_s=row["time_s"], authored_time_s=t)
                human_stream.write(json.dumps(human_record, allow_nan=False) + "\n")

                # 10 Hz synchronized 4-camera render & `2x2` `1280x960` montage export
                if (step + 1) % capture_stride == 0:
                    human.update_from_sample(skin, human_record, reuse_unchanged=True)
                    if gaze_obs.get("valid"):
                        orig = np.asarray(gaze_obs["origin_m"], dtype=float)
                        direc = np.asarray(gaze_obs["direction"], dtype=float)
                        stage.GetPrimAtPath(data["cameras"]["ego_human"]).GetAttribute("xformOp:transform").Set(
                            Gf.Matrix4d().SetLookAt(Gf.Vec3d(*(orig + 0.02 * direc)), Gf.Vec3d(*(orig + direc)), Gf.Vec3d(0, 0, 1)).GetInverse()
                        )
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
                    if stage2_clean is not None:
                        stage2_clean.append((step + 1) * dt, stage2_cameras, DUALARM_CAMERAS, tiles)
                    if save_clean_lerobot:
                        for c_idx, cv in enumerate(clean_cam_names):
                            arr_c = tiles[c_idx]
                            if arr_c.shape[0] != 240 or arr_c.shape[1] != 320:
                                arr_c = np.asarray(Image.fromarray(arr_c).resize((320, 240), Image.Resampling.BILINEAR))
                            clean_encoders[cv].append(arr_c)
                        st_vec = list(states7_by_arm["arm_a"]) + list(states7_by_arm["arm_b"])
                        ac_vec = [
                            *[float(x) for x in cmd_applied_by_arm["arm_a"]],
                            float(dualarm_adapter.gripper_sign_by_arm["arm_a"]),
                            *[float(x) for x in cmd_applied_by_arm["arm_b"]],
                            float(dualarm_adapter.gripper_sign_by_arm["arm_b"]),
                        ]
                        obs_act_f.write(
                            json.dumps(
                                {
                                    "frame": frames,
                                    "step": step,
                                    "time_s": round((step + 1) * dt, 4),
                                    "observation.state": [round(float(x), 6) for x in st_vec],
                                    "action": [round(float(x), 6) for x in ac_vec],
                                }
                            )
                            + "\n"
                        )

                    if encoder is not None:
                        img = Image.fromarray(montage)
                        draw = ImageDraw.Draw(img)
                        headers = [
                            (0, 0, "EXO (DUAL-ARM WORKSPACE)"),
                            (640, 0, "HUMAN GAZE (EYE RAY)"),
                            (0, 480, f"ROBOT A EGO (-X) [{(directives.get('arm_a') or {}).get('role', 'IDLE')}]"),
                            (640, 480, f"ROBOT B EGO (+X) [{(directives.get('arm_b') or {}).get('role', 'IDLE')}]"),
                        ]
                        for hx, hy, htitle in headers:
                            draw.rectangle([hx, hy, hx + 639, hy + 28], fill=(15, 22, 30))
                            draw.text((hx + 9, hy + 7), htitle, fill="white")
                        footer = (
                            f"L029-DualArm | {dualarm_adapter.condition} | {hz_cfg.get('tier')}:{hz_cfg.get('subtype')} | "
                            f"pull={selected.upper()} | t={t:.2f}s | d_AA={ia_clear_now*1000:.0f}mm"
                        )
                        draw.rectangle([0, 930, 1279, 959], fill=(15, 22, 30))
                        draw.text((10, 938), footer, fill=(245, 245, 245))
                        encoder.append(np.asarray(img))
                        if frames == 0:
                            img.save(out / "preview.png")
                    frames += 1

        # Determine physical extraction completion (`>= 0.22 m` displacement on `selected` cover)
        final_sel_pos = np.asarray(_pose(bodies[selected])[:3], dtype=float)
        extracted_disp_m = float(np.linalg.norm(final_sel_pos[:2] - initial_covers[selected][:2]))
        action_complete = bool(exited and extracted_disp_m >= 0.22)

        manifest.update(
            status="completed",
            action_complete=action_complete,
            extracted_xy_displacement_m=round(extracted_disp_m, 4),
            dualarm_arm_motion_rad=dualarm_adapter.measured_arm_motion_rad,
        )
        return dict(
            status="completed",
            measured_action_complete=action_complete,
            extracted_xy_displacement_m=round(extracted_disp_m, 4),
            any_support_holding=any_support_holding,
        )
    finally:
        dualarm_adapter.close()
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
        if human_stream is not None:
            human_stream.close()
        release_scene()
        if encoder is not None:
            try:
                encoder.close()
            except Exception:
                pass
        if stage2_clean is not None:
            try:
                stage2_clean.close()
            except Exception:
                pass
        (out / "initial_scene.usdc").unlink(missing_ok=True)
        manifest.update(frames=frames, physics_rows=rows)
        _json(out / "manifest.json", manifest)
