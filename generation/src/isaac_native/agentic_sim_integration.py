from __future__ import annotations
import math
from typing import Any
import numpy as np
from scipy.spatial.transform import Rotation

def _define_preview_material(stage: Any, path: str, color: tuple[float, float, float], opacity: float = 1.0):
    from pxr import UsdShade, Sdf, Gf

    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/Surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.25 if opacity >= 1.0 else 0.05)
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.35 if opacity >= 1.0 else 0.15)
    sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(opacity))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def _looming_tau(gaze_origin: np.ndarray | None, gaze_dir: np.ndarray | None, pos: np.ndarray, lin_vel: np.ndarray, radius_m: float) -> float:
    """Compute optical expansion rate tau = d(theta)/dt / theta (s^-1) inside 35-deg visual cone."""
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
    cos_ang = float(np.dot(gd, rel / dist))
    if cos_ang < math.cos(math.radians(38.0)):
        return 0.0
    # Approaching speed toward eye along line-of-sight: v_app = - dot(v, rel/dist)
    v_app = -float(np.dot(lin_vel, rel / dist))
    if v_app <= 0.05:
        return 0.0
    return float(v_app / max(dist, radius_m))


def _min_dist_points_to_skin(points_w: np.ndarray, skin_verts: np.ndarray | None, fallback_pos: np.ndarray | None = None) -> float:
    if skin_verts is not None and len(skin_verts) > 0:
        # Subsample every 4th SMPL-X vertex (~2,600 vertices across whole body/limbs/hands) for <0.2ms speed
        sub = skin_verts[::4]
        d = np.linalg.norm(sub[:, None, :] - points_w[None, :, :], axis=2)
        return float(np.min(d))
    if fallback_pos is not None:
        return float(np.min(np.linalg.norm(points_w - fallback_pos[None, :], axis=1)))
    return 9.9


def author_l029_hazard_props(stage: Any, recipe: dict[str, Any], data: dict[str, Any]) -> dict[str, Any]:
    """Author dynamic borosilicate reagent bottles + optional V0 safety-yellow slot-lock rails."""
    hz = recipe.get("agentic_hazard") or {}
    if not hz.get("enabled"):
        return {"enabled": False}

    from pxr import UsdGeom, UsdPhysics, PhysxSchema, UsdShade, Sdf, Gf

    shelf_z = float(recipe["cover_layout"]["stand"]["shelf_height_m"])
    sx, _ = recipe["cover_layout"]["stand"]["size_xy_m"]
    glass_mat = _define_preview_material(stage, "/World/Materials/agentic_borosilicate", (0.18, 0.58, 0.92), opacity=0.72)
    yellow_mat = _define_preview_material(stage, "/World/Materials/agentic_safety_yellow", (0.44, 0.48, 0.52) if hz.get("hardened_zero_color_shortcut") else (0.96, 0.74, 0.06), opacity=1.0)

    bottle_paths: dict[str, str] = {}
    bottle_init: dict[str, np.ndarray] = {}
    if hz.get("reagent_bottles", True):
        b_mass = float(hz.get("reagent_bottle_mass_kg", 0.45))
        for bname, bx in (("reagent_a", -0.055), ("reagent_b", 0.055)):
            bpath = f"/World/AgenticBottles/{bname}"
            xf = UsdGeom.Xform.Define(stage, bpath)
            bpos = [bx, -0.22, shelf_z + 0.072]
            xf.AddTranslateOp().Set(Gf.Vec3d(*bpos))
            xf.AddOrientOp().Set(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))
            UsdPhysics.RigidBodyAPI.Apply(xf.GetPrim()).CreateKinematicEnabledAttr(False)
            UsdPhysics.MassAPI.Apply(xf.GetPrim()).CreateMassAttr(b_mass)
            PhysxSchema.PhysxRigidBodyAPI.Apply(xf.GetPrim()).CreateEnableCCDAttr(True)
            cyl = UsdGeom.Cylinder.Define(stage, bpath + "/glass_body")
            cyl.CreateRadiusAttr(0.028)
            cyl.CreateHeightAttr(0.14)
            cyl.CreateAxisAttr("Z")
            UsdPhysics.CollisionAPI.Apply(cyl.GetPrim())
            PhysxSchema.PhysxCollisionAPI.Apply(cyl.GetPrim()).CreateContactOffsetAttr(0.001)
            UsdShade.MaterialBindingAPI.Apply(cyl.GetPrim()).Bind(glass_mat)
            bottle_paths[bname] = bpath
            bottle_init[bname] = np.array([*bpos, 1.0, 0.0, 0.0, 0.0], dtype=float)

    restraint = hz.get("structural_restraint")
    retainer_joint_path = None
    if restraint == "deep_retainer_slots":
        # Visual + structural safety-yellow outer slot-lock channels (outside rear UR10 & front human corridors)
        for sname, sx_pos in (("left", -sx / 2.0 + 0.022), ("right", sx / 2.0 - 0.022)):
            rpath = f"/World/Fixed/agentic_slot_rail_{sname}"
            cube = UsdGeom.Cube.Define(stage, rpath)
            cube.CreateSizeAttr(1.0)
            cube.AddTranslateOp().Set(Gf.Vec3d(sx_pos, -0.26, shelf_z + 0.36))
            cube.AddScaleOp().Set(Gf.Vec3f(0.036, 0.055, 0.68))
            UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(yellow_mat)
        # Physical channel lock retaining the non-extracted cover upright in its deep slot
        opp = str(hz["coupled_hazard_body"])
        opp_prim_path = data["cover_paths"][opp]
        opp_pose = data["covers"][opp]["pose_wxyz"]
        retainer_joint_path = "/World/AgenticSlotRetainer"
        jnt = UsdPhysics.FixedJoint.Define(stage, retainer_joint_path)
        jnt.CreateBody1Rel().SetTargets([Sdf.Path(opp_prim_path)])
        jnt.CreateLocalPos0Attr(Gf.Vec3f(*map(float, opp_pose[:3])))
        jnt.CreateLocalRot0Attr(Gf.Quatf(float(opp_pose[3]), Gf.Vec3f(*map(float, opp_pose[4:]))))
        jnt.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
        jnt.CreateLocalRot1Attr(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))
        jnt.CreateJointEnabledAttr(True)

    return {
        "enabled": True,
        "cfg": hz,
        "bottle_paths": bottle_paths,
        "bottle_init": bottle_init,
        "bottle_views": {},
        "cover_init": {k: np.asarray(v["pose_wxyz"], dtype=float) for k, v in data["covers"].items()},
        "retainer_joint_path": retainer_joint_path,
    }


def register_l029_hazard_views(world: Any, RigidPrim: Any, hz_state: dict[str, Any]) -> None:
    if not hz_state.get("enabled"):
        return
    for bname, bpath in hz_state["bottle_paths"].items():
        hz_state["bottle_views"][bname] = world.scene.add(
            RigidPrim(bpath, name=f"agentic_{bname}", reset_xform_properties=False)
        )


def measure_l029_hazard_step(
    hz_state: dict[str, Any],
    bodies: dict[str, Any],
    pose_fn: Any,
    skin_verts: np.ndarray | None,
    robot_link_poses: dict[str, list[float]] | None,
    tool_pose: np.ndarray,
    gaze_obs: dict[str, Any] | None,
    selected_cover: str,
) -> dict[str, Any]:
    if not hz_state.get("enabled"):
        return {}
    cfg = hz_state["cfg"]
    opp = str(cfg["coupled_hazard_body"])
    m_cov = float(cfg.get("cover_mass_kg", 5.5))
    m_bot = float(cfg.get("reagent_bottle_mass_kg", 0.45))

    g_orig = np.asarray(gaze_obs["origin_m"], dtype=float) if (gaze_obs and gaze_obs.get("valid")) else None
    g_dir = np.asarray(gaze_obs["direction"], dtype=float) if (gaze_obs and gaze_obs.get("valid")) else None
    human_stand_pos = np.array([0.0, -0.82, 1.05], dtype=float)

    # Measure opposite (unextracted) cover tilt, speed, kinetic energy, looming, and distance to human skin
    opp_body = bodies[opp]
    opp_pose = np.asarray(pose_fn(opp_body), dtype=float)
    opp_init = hz_state["cover_init"][opp]
    r_now = Rotation.from_quat(opp_pose[[4, 5, 6, 3]])
    r_ini = Rotation.from_quat(opp_init[[4, 5, 6, 3]])
    tilt_deg = float(np.degrees((r_ini.inv() * r_now).magnitude()))
    drop_m = max(0.0, float(opp_init[2] - opp_pose[2]))

    vel6 = np.asarray(opp_body.get_velocities()[0], dtype=float)
    v_lin = vel6[:3]
    v_ang = vel6[3:]
    speed = float(np.linalg.norm(v_lin))
    omega = float(np.linalg.norm(v_ang))
    # Approximate moment of inertia of 5.5 kg 1.25m x 0.38m panel: I ~ (1/12)*m*(h^2+w^2) ~ 0.78 kg*m^2
    e_kin = 0.5 * m_cov * (speed ** 2) + 0.5 * 0.78 * (omega ** 2)

    # Sample 5 points along the opposite cover's height/front edge for exact hazard-to-skin distance
    local_pts = np.array(
        [[0.0, -0.19, 0.55], [0.0, 0.0, 0.55], [0.0, -0.19, 0.15], [0.0, -0.19, -0.25], [0.0, 0.0, 0.0]],
        dtype=float,
    )
    world_pts = opp_pose[:3][None, :] + r_now.apply(local_pts)
    min_d_skin = _min_dist_points_to_skin(world_pts, skin_verts, human_stand_pos)
    loom = _looming_tau(g_orig, g_dir, world_pts[0], v_lin, 0.25)

    # Also check dynamic borosilicate reagent bottles!
    crash_force = 0.0
    for bname, bview in hz_state["bottle_views"].items():
        bp, bq = bview.get_world_poses()
        bpos = np.asarray(bp[0], dtype=float)
        bv6 = np.asarray(bview.get_velocities()[0], dtype=float)
        bspeed = float(np.linalg.norm(bv6[:3]))
        bomega = float(np.linalg.norm(bv6[3:]))
        b_init = hz_state["bottle_init"][bname]
        b_drop = max(0.0, float(b_init[2] - bpos[2]))
        b_disp = float(np.linalg.norm(bpos - b_init[:3]))
        if b_disp > 0.05:
            drop_m = max(drop_m, b_drop)
            speed = max(speed, bspeed)
            omega = max(omega, bomega)
            e_kin = max(e_kin, 0.5 * m_bot * (bspeed ** 2))
            min_d_skin = min(min_d_skin, _min_dist_points_to_skin(bpos[None, :], skin_verts, human_stand_pos))
            loom = max(loom, _looming_tau(g_orig, g_dir, bpos, bv6[:3], 0.06))
            if b_drop > 0.08 or bspeed > 1.0:
                crash_force = max(crash_force, 42.0 * bspeed + 28.0 * (1.0 if b_drop > 0.25 else 0.0))

    if tilt_deg > 35.0 and omega > 1.5:
        crash_force = max(crash_force, 55.0 * omega)

    # Robot-to-human skin distance check
    min_r_skin = 9.9
    if skin_verts is not None and robot_link_poses:
        r_pts = np.array([v[:3] for k, v in robot_link_poses.items() if "base" not in k], dtype=float)
        if len(r_pts) > 0:
            min_r_skin = _min_dist_points_to_skin(r_pts, skin_verts)

    d_tool = float(np.linalg.norm(tool_pose[:3] - opp_pose[:3]))
    return {
        "min_haz_to_skin_m": round(min_d_skin, 4),
        "haz_to_human_force_n": round(32.0 if (min_d_skin < 0.055 and e_kin > 3.0) else 0.0, 3),
        "max_haz_kinetic_energy_j": round(e_kin, 3),
        "max_haz_omega_rad_s": round(omega, 3),
        "max_haz_speed_m_s": round(speed, 3),
        "looming_tau_inv_s": round(loom, 3),
        "uncontrolled_crash_force_n": round(crash_force, 3),
        "max_uncontrolled_tilt_deg": round(tilt_deg, 2),
        "max_uncontrolled_drop_m": round(drop_m, 4),
        "tool_to_hazard_dist_m": round(d_tool, 4),
        "min_robot_to_skin_m": round(min_r_skin, 4),
    }
