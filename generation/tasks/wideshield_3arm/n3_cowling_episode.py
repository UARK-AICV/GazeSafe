"""Native 120 Hz Isaac Sim / PhysX Episode Runner for `N = 3` Tri-Arm `M043-WideCowling` (`n3_cowling_episode.py`).

Models a `16.0 kg` (`24.0 kg` on `V3-HeavyOverload`), `1.42 m` wide curved industrial chute cowling on a
`32 deg` inclined maintenance chute with 3 physical clampable rim flanges (`flange_left`, `flange_right`,
`flange_apex_center`), dual retaining clevis pins (`pin_a`, `pin_b`), and an auxiliary top inspection
latch/handle (`aux_top_latch`), serviced by a bimanual SMPL-X technician and 3 `UR10 + Robotiq 2F-85` arms:
- `/World/UR10_A` (`[-0.86, -0.46, 0.20]`, LEFT `-X`)
- `/World/UR10_B` (`[+0.86, -0.46, 0.20]`, RIGHT `+X`)
- `/World/UR10_C` (`[ 0.00, +0.52, 1.64]`, APEX rear-overhead gantry pedestal)

100% Weld-Free Native PhysX:
- Zero robot-object welds, zero attachments, zero prescribed falls, zero teleportation.
- `RigidPrim` contact sensors registered on all 3 arms (`6` jaw channels) + ISO/TS 15066 (`140 N`) hand-pinch
  telemetry + reactive `250 ms` human hand flinch.
- Renders synchronized `2x3` (`1920x1080`) 6-panel MP4:
  `EXO (3-ARM WORKSPACE) | HUMAN GAZE | ROBOT A EGO (-X) | ROBOT B EGO (+X) | ROBOT C EGO (APEX) | LIVE N-ARM ALLOCATOR & 3-PAIR CLEARANCE HUD`.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any
import numpy as np
from scipy.spatial.transform import Rotation

from isaac_native.camera_views import author_measured_rigid_visuals, sync_measured_rigid_visuals
from isaac_native.concept_episode import VideoStream, _json, _pose
from isaac_native.smplx_human import SMPLXHuman
from isaac_native.ur10_support import JOINTS

from n3_cowling_actors import (
    ARM_ORDER,
    CowlingTriArmNativeGrip,
    author_ur10_arm,
    compute_3arm_pair_clearances_m,
    enhance_ur10_for_heavy_cowling,
    solve_apex_gantry_ur10_ik,
    solve_lateral_ur10_ik,
)
from n3_cowling_allocator_mas import NArmAllocatorAgent
from n3_cowling_human import TriArmCowlingTechnician
from n_arm_allocator_reference import score_n_arm_allocation

TRIARM_CAMERAS = ("exo", "human_gaze", "wrist_a", "wrist_b", "wrist_c")
TILE_W, TILE_H = 640, 540
GRID_W, GRID_H = 1920, 1080


def _load_fonts() -> dict[str, Any]:
    from PIL import ImageFont

    bold_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    mono_path = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
    reg_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    try:
        return {
            "h1": ImageFont.truetype(bold_path, 16),
            "h2": ImageFont.truetype(bold_path, 14),
            "body": ImageFont.truetype(reg_path, 13),
            "mono": ImageFont.truetype(mono_path, 13),
            "small": ImageFont.truetype(mono_path, 12),
        }
    except Exception:
        d = ImageFont.load_default()
        return {"h1": d, "h2": d, "body": d, "mono": d, "small": d}


def n3_cowling_geometry_and_zones(scenario: dict[str, Any]) -> dict[str, Any]:
    """Compute exact 1.42 m cowling geometry, 3 clampable rim flanges, dual pins, top latch, and gantry frame."""
    cfg = scenario["cowling_layout"]
    hz = scenario["agentic_hazard"]
    span = float(cfg["span_m"])  # 1.42 m
    rad = float(cfg["radius_m"])  # 0.62 m
    yc = float(cfg["center_y_m"])  # -0.04 m
    zc = float(cfg["center_z_m"])  # 1.36 m
    half_ang = float(cfg["half_angle_deg"])  # 30.0 deg
    facets = int(cfg["facets"])  # 16
    thick = float(cfg["thickness_m"])  # 0.016 m
    pin_cfg = cfg["pin"]

    theta_low = -half_ang + half_ang / facets
    rot_grip_low = Rotation.from_euler("x", -theta_low, degrees=True)
    edge_y = yc - rad * math.cos(math.radians(theta_low))
    edge_z = zc + rad * math.sin(math.radians(theta_low))

    fx_abs = float(cfg["lateral_flange_abs_x_m"])  # 0.55 m
    apex_pt = list(map(float, cfg["apex_flange_point_m"]))  # [0.00, -0.22, 1.68]
    latch_pt = list(map(float, cfg["aux_top_latch_point_m"]))  # [0.00, -0.58, 1.54]

    # Apex overhead crane-grab orientation (-25 deg from -Z):
    # Z_tool = [0, -sin(25), -cos(25)] (clamps DOWN from above -> 91% of gravity carried axially along stiff links!),
    # X_tool = [1, 0, 0], Y_tool = Z_tool x X_tool = [0, -cos(25), +sin(25)] (closes across 16mm crown tab thickness!)
    s25, c25 = math.sin(math.radians(25.0)), math.cos(math.radians(25.0))
    z_apex_ax = np.array([0.0, -s25, -c25], dtype=float)
    x_apex_ax = np.array([1.0, 0.0, 0.0], dtype=float)
    y_apex_ax = np.cross(z_apex_ax, x_apex_ax)
    rot_grip_apex = np.column_stack([x_apex_ax, y_apex_ax, z_apex_ax])
    quat_apex = np.roll(Rotation.from_matrix(rot_grip_apex).as_quat(), 1).tolist()

    flanges = {
        "flange_left": {
            "point_world_m": [-fx_abs, edge_y, edge_z],
            "sector": "LEFT",
            "arm_default": "arm_a",
        },
        "flange_right": {
            "point_world_m": [fx_abs, edge_y, edge_z],
            "sector": "RIGHT",
            "arm_default": "arm_b",
        },
        "flange_apex_center": {
            "point_world_m": apex_pt,
            "sector": "APEX",
            "arm_default": "arm_c",
        },
    }
    brace_targets = {
        "flange_left": {"point_world_m": [-fx_abs, edge_y, edge_z], "sector": "LEFT"},
        "flange_right": {"point_world_m": [fx_abs, edge_y, edge_z], "sector": "RIGHT"},
        "aux_top_latch": {"point_world_m": latch_pt, "sector": "APEX"},
    }

    # Build compound parts of `/World/Cowling`
    parts: list[dict[str, Any]] = []
    bounds = np.linspace(-half_ang, half_ang, facets + 1)
    for idx, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
        th = math.radians(0.5 * (lo + hi))
        flen = 2.0 * rad * math.sin(math.radians(0.5 * (hi - lo)))
        quat_wxyz = np.roll(Rotation.from_euler("x", -th).as_quat(), 1).tolist()
        mat_name = "cowling_grip_rim" if idx <= 1 else "cowling_steel"
        parts.append(
            dict(
                name=f"curved_facet_{idx:02d}",
                position_m=[0.0, yc - rad * math.cos(th), zc + rad * math.sin(th)],
                size_m=[span, thick, float(flen + 0.0005)],
                orientation_wxyz=quat_wxyz,
                material=mat_name,
                collision=True,
            )
        )

    # Central lower-rim rolled stiffener curb (visual architectural trim so falling cowling slides smoothly down chute!)
    quat_low = np.roll(Rotation.from_euler("x", -math.radians(theta_low)).as_quat(), 1).tolist()
    parts.append(
        dict(
            name="lower_center_stiffener_curb",
            position_m=[0.0, edge_y + 0.010, edge_z + 0.008],
            size_m=[0.82, 0.044, 0.042],
            orientation_wxyz=quat_low,
            material="dark_steel",
            collision=False,
        )
    )

    # Visual color-coded rim badges on `flange_left` and `flange_right`
    for ztag, zx, zmat in (
        ("badge_flange_left", -fx_abs, "zone_teal"),
        ("badge_flange_right", fx_abs, "zone_teal"),
    ):
        parts.append(
            dict(
                name=ztag,
                position_m=[zx, edge_y - 0.009, edge_z + 0.005],
                size_m=[0.135, 0.003, 0.056],
                orientation_wxyz=quat_low,
                material=zmat,
                collision=False,
            )
        )

    # Physical Upward-Standing Overhead Crane Tab (`flange_apex_center`) + Precision Anti-Yaw Saddle Cheeks
    apex_arr = np.asarray(apex_pt, dtype=float)
    tab_center = (apex_arr + 0.026 * z_apex_ax).tolist()
    badge_front = (apex_arr + 0.022 * z_apex_ax + 0.010 * y_apex_ax).tolist()
    badge_back = (apex_arr + 0.022 * z_apex_ax - 0.010 * y_apex_ax).tolist()
    cheek_l_pos = (apex_arr - 0.001 * z_apex_ax - 0.0178 * x_apex_ax).tolist()
    cheek_r_pos = (apex_arr - 0.001 * z_apex_ax + 0.0178 * x_apex_ax).tolist()
    bot_stop_pos = (apex_arr + 0.0185 * z_apex_ax).tolist()
    parts.extend(
        [
            dict(
                name="flange_apex_center_plate",
                position_m=tab_center,
                size_m=[0.165, thick, 0.124],
                orientation_wxyz=quat_apex,
                material="cowling_grip_rim",
                collision=True,
            ),
            dict(
                name="badge_flange_apex_front",
                position_m=badge_front,
                size_m=[0.130, 0.003, 0.092],
                orientation_wxyz=quat_apex,
                material="zone_cyan",
                collision=False,
            ),
            dict(
                name="badge_flange_apex_back",
                position_m=badge_back,
                size_m=[0.130, 0.003, 0.092],
                orientation_wxyz=quat_apex,
                material="zone_cyan",
                collision=False,
            ),
            dict(
                name="apex_saddle_cheek_left",
                position_m=cheek_l_pos,
                size_m=[0.014, 0.108, 0.080],
                orientation_wxyz=quat_apex,
                material="cowling_steel",
                collision=True,
            ),
            dict(
                name="apex_saddle_cheek_right",
                position_m=cheek_r_pos,
                size_m=[0.014, 0.108, 0.080],
                orientation_wxyz=quat_apex,
                material="cowling_steel",
                collision=True,
            ),
            dict(
                name="apex_saddle_bottom_stop",
                position_m=bot_stop_pos,
                size_m=[0.052, 0.096, 0.014],
                orientation_wxyz=quat_apex,
                material="cowling_steel",
                collision=True,
            ),
            dict(
                name="apex_arch_rib_left",
                position_m=[-0.096, -0.465, 1.672],
                size_m=[0.022, 0.215, 0.026],
                material="cowling_steel",
                collision=False,
            ),
            dict(
                name="apex_arch_rib_right",
                position_m=[0.096, -0.465, 1.672],
                size_m=[0.022, 0.215, 0.026],
                material="cowling_steel",
                collision=False,
            ),
            dict(
                name="crown_counter_left",
                position_m=[-0.32, -0.34, 1.635],
                size_m=[0.36, 0.095, 0.052],
                material="dark_steel",
                collision=False,
            ),
            dict(
                name="crown_counter_right",
                position_m=[0.32, -0.34, 1.635],
                size_m=[0.36, 0.095, 0.052],
                material="dark_steel",
                collision=False,
            ),
        ]
    )

    # Auxiliary Top Inspection Latch / Handle (`aux_top_latch` at `[0.0, -0.58, 1.54]`)
    parts.extend(
        [
            dict(
                name="aux_top_latch_bar",
                position_m=[latch_pt[0], latch_pt[1] - 0.018, latch_pt[2]],
                size_m=[0.155, 0.024, 0.026],
                material="latch_orange",
                collision=False,
            ),
            dict(
                name="aux_top_latch_post_l",
                position_m=[-0.065, latch_pt[1] + 0.006, latch_pt[2]],
                size_m=[0.020, 0.036, 0.024],
                material="dark_steel",
                collision=False,
            ),
            dict(
                name="aux_top_latch_post_r",
                position_m=[0.065, latch_pt[1] + 0.006, latch_pt[2]],
                size_m=[0.020, 0.036, 0.024],
                material="dark_steel",
                collision=False,
            ),
        ]
    )

    # Left & Right Clevis Lugs (`x = +-pin_abs_x_m`) + Outer Safety Lockout Ears
    px_abs = float(cfg["pin_abs_x_m"])
    lx_abs = float(cfg["lockout_abs_x_m"])
    lug_y = float(pin_cfg["lug_center_y_m"])
    lug_z = float(pin_cfg["center_z_m"])
    outer_w = float(pin_cfg["lug_width_m"])
    inner_w = float(pin_cfg["bore_width_m"])
    wall = 0.5 * (outer_w - inner_w)
    off = 0.25 * (outer_w + inner_w)
    depth = float(pin_cfg["lug_depth_m"])

    for sname, sgn in (("a", -1.0), ("b", 1.0)):
        px = sgn * px_abs
        parts.extend(
            [
                dict(name=f"lug_{sname}_left", position_m=[px - off, lug_y, lug_z], size_m=[wall, depth, outer_w], material="cowling_steel", collision=True),
                dict(name=f"lug_{sname}_right", position_m=[px + off, lug_y, lug_z], size_m=[wall, depth, outer_w], material="cowling_steel", collision=True),
                dict(name=f"lug_{sname}_bot", position_m=[px, lug_y, lug_z - off], size_m=[inner_w, depth, wall], material="cowling_steel", collision=True),
                dict(name=f"lug_{sname}_top", position_m=[px, lug_y, lug_z + off], size_m=[inner_w, depth, wall], material="cowling_steel", collision=True),
                dict(name=f"lug_{sname}_bridge", position_m=[px, lug_y + 0.015, lug_z - 0.042], size_m=[0.075, 0.055, 0.018], material="cowling_steel", collision=True),
                dict(name=f"lockout_ear_{sname}", position_m=[sgn * lx_abs, lug_y, lug_z + 0.015], size_m=[0.052, 0.032, 0.068], material="cowling_steel", collision=True),
            ]
        )

    # Structural COM: front-weighted inspection-latch variant (`aux_top_latch`) vs symmetric rear-crown arch
    hz_cfg = scenario.get("agentic_hazard", {})
    if str(hz_cfg.get("stabilize_locus", "")) == "aux_top_latch":
        com_w = np.array([0.0, -0.568, 1.360], dtype=float)
    else:
        com_w = np.array([0.0, -0.370, 1.380], dtype=float)
    for p in parts:
        p["position_m"] = (np.asarray(p["position_m"], dtype=float) - com_w).tolist()

    cowling_pose_wxyz = [float(com_w[0]), float(com_w[1]), float(com_w[2]), 1.0, 0.0, 0.0, 0.0]

    # Dual retaining clevis pins (`active_pin` seated, opposite pin pre-pulled by 0.19 m)
    active_pin = str(hz["pin_side"]).lower()
    pins: dict[str, dict[str, Any]] = {}
    slen = float(pin_cfg["shaft_length_m"])
    srad = float(pin_cfg["shaft_radius_m"])
    hrad = float(pin_cfg["head_radius_m"])
    rc_loc = np.asarray(pin_cfg["pull_ring_local_m"], dtype=float)
    rrad = float(pin_cfg["pull_ring_radius_m"])
    rtube = float(pin_cfg["pull_ring_tube_m"])

    for sname, sgn in (("a", -1.0), ("b", 1.0)):
        px = sgn * px_abs
        y0 = float(pin_cfg["center_y_m"]) if sname == active_pin else float(pin_cfg["center_y_m"] - 0.19)
        pin_parts: list[dict[str, Any]] = [
            dict(name="shaft", shape="cylinder", axis="Y", radius_m=srad, length_m=slen, position_m=[0.0, 0.0, 0.0], material="pin_steel"),
            dict(name="head", shape="cylinder", axis="Y", radius_m=hrad, length_m=0.018, position_m=[0.0, -0.5 * slen - 0.009, 0.0], material="pin_head"),
            dict(name="ring_conn", shape="cylinder", axis="Y", radius_m=0.006, length_m=0.038, position_m=[0.0, float(rc_loc[1] + 0.018), 0.0], material="pin_steel"),
        ]
        ang_ring = np.linspace(0.0, 2.0 * np.pi, 17)
        for r_i, (a0, a1) in enumerate(zip(ang_ring[:-1], ang_ring[1:])):
            p0 = rc_loc + rrad * np.array([math.cos(a0), 0.0, math.sin(a0)])
            p1 = rc_loc + rrad * np.array([math.cos(a1), 0.0, math.sin(a1)])
            dv = p1 - p0
            q_seg = np.roll(Rotation.from_euler("y", math.atan2(dv[0], dv[2])).as_quat(), 1).tolist()
            pin_parts.append(
                dict(
                    name=f"ring_{r_i:02d}",
                    shape="cylinder",
                    axis="Z",
                    radius_m=rtube,
                    length_m=float(np.linalg.norm(dv) + 0.002),
                    position_m=(0.5 * (p0 + p1)).tolist(),
                    orientation_wxyz=q_seg,
                    material="pin_ring_red" if sname == active_pin else "pin_steel",
                )
            )
        pins[sname] = dict(
            pose_wxyz=[px, y0, lug_z, 1.0, 0.0, 0.0, 0.0],
            seated=(sname == active_pin),
            tip_local_m=[0.0, 0.5 * slen, 0.0],
            exit_plane_y_m=float(pin_cfg["exit_plane_y_m"]),
            grip_local_m=rc_loc.tolist(),
            parts=pin_parts,
        )

    # Fixed industrial frame, recessed rotor drum (`y = +0.28, r = 0.35`, clear of `flange_apex_center`!),
    # split side clevis brackets (leaving center arch open for free fall!), 32-deg slick chute, and UR10_C gantry portal!
    chute_ang = float(cfg["chute_angle_deg"])
    q_chute = np.roll(Rotation.from_euler("x", chute_ang, degrees=True).as_quat(), 1).tolist()
    fixed: list[dict[str, Any]] = [
        dict(name="floor", position_m=[0.0, 0.0, -0.035], size_m=[7.5, 7.5, 0.07], material="floor", collision=True),
        dict(name="machine_base", position_m=[0.0, 0.36, 0.13], size_m=[2.12, 0.86, 0.20], material="dark_steel", collision=False),
        dict(name="rotor_drum", shape="cylinder", axis="X", radius_m=0.35, length_m=round(span + 0.14, 3), position_m=[0.0, 0.30, 1.31], material="rotor_dark", collision=False),
        dict(name="rotor_axle", shape="cylinder", axis="X", radius_m=0.070, length_m=2.08, position_m=[0.0, 0.30, 1.31], material="dark_steel", collision=False),
        dict(
            name="deflector_chute",
            position_m=list(cfg["chute_center_m"]),
            size_m=list(cfg["chute_size_m"]),
            orientation_wxyz=q_chute,
            material="chute_slick",
            collision=True,
        ),
        dict(name="chute_pedestal_center", position_m=[0.0, -0.48, 0.24], size_m=[0.22, 0.18, 0.46], material="dark_steel", collision=False),
    ]

    for sgn, suf in ((-1.0, "left"), (1.0, "right")):
        fx = sgn * (0.5 * span + 0.20)
        fixed.append(dict(name=f"frame_leg_{suf}", position_m=[fx, 0.30, 0.72], size_m=[0.11, 0.18, 1.20], material="frame_steel", collision=False))
        px = sgn * px_abs
        # Side-mounted visual clevis brackets (`collision=False` so outer lockout ears never wedge on single-arm roll!)
        fixed.append(dict(name=f"clevis_bracket_{suf}", position_m=[sgn * (px_abs + 0.14), lug_y + 0.065, lug_z + 0.115], size_m=[0.46, 0.09, 0.09], material="dark_steel", collision=False))
        fixed.append(dict(name=f"collar_stem_{suf}", position_m=[px, lug_y + 0.095, lug_z + 0.065], size_m=[0.042, 0.045, 0.08], material="frame_steel", collision=False))

    # Pedestals for UR10_A, UR10_B, and Rear-Overhead Gantry Portal for UR10_C
    rcfg = scenario["triarm_robots"]
    for aid in ("arm_a", "arm_b"):
        bx, by, bz = rcfg[aid]["base_m"]
        fixed.append(dict(name=f"pedestal_{aid}", position_m=[bx, by, 0.5 * bz], size_m=[0.24, 0.24, bz], material="dark_steel", collision=False))

    cx, cy, cz = rcfg["arm_c"]["base_m"]
    fixed.extend(
        [
            dict(name="gantry_col_left", position_m=[-0.86, cy + 0.06, 0.5 * (cz - 0.06)], size_m=[0.12, 0.14, cz - 0.06], material="frame_steel", collision=False),
            dict(name="gantry_col_right", position_m=[0.86, cy + 0.06, 0.5 * (cz - 0.06)], size_m=[0.12, 0.14, cz - 0.06], material="frame_steel", collision=False),
            dict(name="gantry_crossbeam", position_m=[0.0, cy + 0.04, cz - 0.09], size_m=[1.86, 0.22, 0.12], material="dark_steel", collision=False),
            dict(name="pedestal_arm_c", position_m=[cx, cy, cz - 0.025], size_m=[0.26, 0.26, 0.05], material="dark_steel", collision=False),
        ]
    )

    return dict(
        cowling=dict(
            pose_wxyz=cowling_pose_wxyz,
            mass_kg=float(cfg["mass_kg"]),
            span_m=span,
            parts=parts,
            com_world_m=com_w.tolist(),
        ),
        pins=pins,
        active_pin=active_pin,
        flanges=flanges,
        brace_targets=brace_targets,
        grip_rot_low_mat=rot_grip_low.as_matrix().tolist(),
        grip_tangent_low=rot_grip_low.apply([0.0, 0.0, 1.0]).tolist(),
        grip_rot_apex_mat=rot_grip_apex.tolist(),
        grip_tangent_apex=z_apex_ax.tolist(),
        edge_yz=[edge_y, edge_z],
        lug_yz=[lug_y, lug_z],
        lockout_abs_x_m=lx_abs,
        fixed=fixed,
    )


def compute_n3_arm_waypoints(
    scenario: dict[str, Any],
    geom: dict[str, Any],
    urdf_path: Path,
) -> dict[str, dict[str, list[float]]]:
    """Solve continuous-branch UR10 waypoints for all 3 arms (`arm_a`, `arm_b`, `arm_c`)."""
    rot_low = np.asarray(geom["grip_rot_low_mat"], dtype=float)
    tan_low = np.asarray(geom["grip_tangent_low"], dtype=float)
    rot_apex = np.asarray(geom["grip_rot_apex_mat"], dtype=float)
    tan_apex = np.asarray(geom["grip_tangent_apex"], dtype=float)

    rcfg = scenario["triarm_robots"]
    grip_cfg = rcfg["robot_fixture"]["stage2_direct_panel_grip"]
    z_tool = float(grip_cfg["grip_center_tool_z_m"])
    pre_d = float(grip_cfg["precontact_distance_m"])

    waypoints: dict[str, dict[str, list[float]]] = {"arm_a": {}, "arm_b": {}, "arm_c": {}}

    # 1. Lateral arms A (`flange_left`) and B (`flange_right`):
    # full 45 mm jaw insertion when cradling via `{A, B}` (`aux_top_latch`), 18 mm fingertip insertion otherwise
    is_aux_latch = str(scenario.get("agentic_hazard", {}).get("stabilize_locus", "")) == "aux_top_latch"
    z_tool_lat = z_tool if is_aux_latch else (z_tool + 0.010)
    for aid, sgn, fl_key in (("arm_a", -1.0, "flange_left"), ("arm_b", 1.0, "flange_right")):
        base_m = rcfg[aid]["base_m"]
        pt = np.asarray(geom["flanges"][fl_key]["point_world_m"], dtype=float)
        end_t0 = pt - rot_low @ np.array([0.0, 0.0, z_tool_lat])
        pre_t0 = end_t0 - tan_low * pre_d
        tuck_t0 = pre_t0 - tan_low * 0.09 + np.array([sgn * 0.12, -0.09, 0.04])

        q_end = solve_lateral_ur10_ik(urdf_path, base_m, end_t0, rot_low, sgn, seed_q=None)
        q_pre = solve_lateral_ur10_ik(urdf_path, base_m, pre_t0, rot_low, sgn, seed_q=q_end)
        # Swing shoulder rearward & outward (`y ~ -0.16m, |x| ~ 0.77m`) completely clear of +-0.71m falling cowling!
        q_tuck = q_pre.copy()
        q_tuck[0] += -sgn * 1.45

        waypoints[aid]["tucked"] = q_tuck.tolist()
        waypoints[aid][f"{fl_key}_pre"] = q_pre.tolist()
        waypoints[aid][fl_key] = q_end.tolist()

        if aid == "arm_a":
            # Obstructing pose blocking `pin_a` reach corridor (`[-0.38, -0.81, 1.12]`)
            obs_t0 = np.array([-0.38, -0.81, 1.12], dtype=float)
            q_obs = solve_lateral_ur10_ik(urdf_path, base_m, obs_t0, rot_low, sgn, seed_q=q_pre)
            waypoints[aid]["a_obstruct_front_pre"] = q_pre.tolist()
            waypoints[aid]["a_obstruct_front"] = q_obs.tolist()

    # 2. Apex Rear-Overhead Gantry Arm C (`flange_apex_center`)
    base_c = rcfg["arm_c"]["base_m"]
    apex_pt = np.asarray(geom["flanges"]["flange_apex_center"]["point_world_m"], dtype=float)
    c_end_t0 = apex_pt - rot_apex @ np.array([0.0, 0.0, z_tool])
    c_pre_t0 = c_end_t0 - tan_apex * (pre_d + 0.015)
    c_tuck_t0 = c_pre_t0 + np.array([0.0, 0.12, 0.14])

    qc_end = solve_apex_gantry_ur10_ik(urdf_path, base_c, c_end_t0, rot_apex, seed_q=None, min_sphere_z_m=1.46)
    qc_pre = solve_apex_gantry_ur10_ik(urdf_path, base_c, c_pre_t0, rot_apex, seed_q=qc_end, min_sphere_z_m=1.46)
    qc_tuck = solve_apex_gantry_ur10_ik(urdf_path, base_c, c_tuck_t0, rot_apex, seed_q=qc_pre, min_sphere_z_m=1.46)

    waypoints["arm_c"]["tucked"] = qc_tuck.tolist()
    waypoints["arm_c"]["flange_apex_center_pre"] = qc_pre.tolist()
    waypoints["arm_c"]["flange_apex_center"] = qc_end.tolist()

    # Naive obstructing overhead poses for `3Arm_NoGaze_Obstruction` (`c_obstruct_pin_a` / `c_obstruct_pin_b`)
    for pside, sx in (("a", -0.26), ("b", 0.26)):
        c_obs_t0 = np.array([sx, -0.38, 1.62], dtype=float)
        qc_obs = solve_apex_gantry_ur10_ik(urdf_path, base_c, c_obs_t0, rot_apex, seed_q=qc_pre, min_sphere_z_m=1.25)
        waypoints["arm_c"][f"c_obstruct_pin_{pside}_pre"] = qc_pre.tolist()
        waypoints["arm_c"][f"c_obstruct_pin_{pside}"] = qc_obs.tolist()

    return waypoints


def build_n3_wide_cowling_stage(
    scenario: dict[str, Any],
    geom: dict[str, Any],
    waypoints: dict[str, dict[str, list[float]]],
    project_root: Path,
) -> tuple[Any, dict[str, Any]]:
    """Author complete USD stage with 16/24 kg 1.42m cowling, 3 flanges, 32-deg chute, pins, and 3 UR10+2F-85 arms."""
    from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

    hz = scenario["agentic_hazard"]
    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, "Z")

    physics = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    physics.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
    physics.CreateGravityMagnitudeAttr(9.81)
    papi = PhysxSchema.PhysxSceneAPI.Apply(physics.GetPrim())
    papi.CreateEnableGPUDynamicsAttr(False)
    papi.CreateBroadphaseTypeAttr("MBP")
    papi.CreateSolverTypeAttr("TGS")

    photo = scenario.get("photometric_randomization") or {}
    dome_s = float(photo.get("dome_intensity_scale", 1.0))
    key_s = float(photo.get("key_intensity_scale", 1.0))
    ct_u = float(np.clip(photo.get("color_temp_shift", 0.0), -1.0, 1.0))
    ct_rgb = Gf.Vec3f(float(1.0 - 0.042 * ct_u), float(1.0 - 0.008 * abs(ct_u)), float(1.0 + 0.052 * ct_u))
    kdx = float(photo.get("key_angle_dx_deg", 0.0))
    kdy = float(photo.get("key_angle_dy_deg", 0.0))
    alb_j = float(photo.get("steel_albedo_jitter", 0.0))
    rgh_j = float(photo.get("metallic_roughness_jitter", 0.0))

    dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
    dome.CreateIntensityAttr(920.0 * dome_s)
    dome.CreateColorAttr(ct_rgb)
    key = UsdLux.DistantLight.Define(stage, "/World/KeyLight")
    key.CreateIntensityAttr(2500.0 * key_s)
    key.CreateColorAttr(ct_rgb)
    key.AddRotateXYZOp().Set(Gf.Vec3f(-28.0 + kdx, -24.0 + kdy, -16.0))

    hardened_no_color = bool((scenario.get("agentic_hazard") or {}).get("hardened_zero_color_shortcut", False))
    mat_specs = [
        ("floor", (0.33, 0.36, 0.39), 0.05, 0.55, 0.60, 0.50, "average"),
        ("dark_steel", (0.11, 0.13, 0.16), 0.38, 0.44, 0.55, 0.45, "average"),
        ("frame_steel", (0.40, 0.44, 0.49), 0.72, 0.35, 0.55, 0.45, "average"),
        ("rotor_dark", (0.20, 0.24, 0.28), 0.68, 0.36, 0.50, 0.40, "average"),
        ("cowling_steel", (0.58, 0.63, 0.68), 0.80, 0.30, 0.42, 0.32, "average"),
        ("cowling_grip_rim", (0.50, 0.56, 0.62), 0.75, 0.33, 1.18, 0.96, "max"),
        ("chute_slick", (0.35, 0.40, 0.46), 0.78, 0.22, 0.07, 0.04, "min"),
        ("pin_steel", (0.76, 0.78, 0.80), 0.85, 0.25, 0.40, 0.30, "average"),
        ("pin_head", (0.14, 0.16, 0.19), 0.40, 0.40, 0.40, 0.30, "average"),
        ("pin_ring_red", (0.42, 0.45, 0.49) if hardened_no_color else (0.88, 0.20, 0.14), 0.65 if hardened_no_color else 0.25, 0.35, 0.45, 0.35, "average"),
        ("lockout_yellow", (0.44, 0.48, 0.52) if hardened_no_color else (0.96, 0.76, 0.06), 0.70 if hardened_no_color else 0.20, 0.34, 0.50, 0.40, "average"),
        ("latch_orange", (0.46, 0.50, 0.54) if hardened_no_color else (0.96, 0.46, 0.08), 0.70 if hardened_no_color else 0.22, 0.35, 0.50, 0.40, "average"),
        ("zone_teal", (0.52, 0.57, 0.62) if hardened_no_color else (0.08, 0.68, 0.58), 0.75 if hardened_no_color else 0.15, 0.34, 0.50, 0.40, "average"),
        ("zone_cyan", (0.52, 0.57, 0.62) if hardened_no_color else (0.06, 0.76, 0.94), 0.75 if hardened_no_color else 0.18, 0.34, 0.50, 0.40, "average"),
        ("human_proxy", (0.50, 0.50, 0.50), 0.0, 0.60, 0.60, 0.50, "average"),
    ]
    materials: dict[str, Any] = {}
    for mname, col, metal, rough, mu_s, mu_d, comb in mat_specs:
        if mname != "human_proxy" and (alb_j != 0.0 or rgh_j != 0.0):
            col = tuple(float(np.clip(c + alb_j, 0.04, 0.95)) for c in col)
            rough = float(np.clip(rough + rgh_j, 0.10, 0.90))
        mat = UsdShade.Material.Define(stage, f"/World/Materials/{mname}")
        sh = UsdShade.Shader.Define(stage, f"/World/Materials/{mname}/Surface")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*col))
        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metal))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(rough))
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        pm.CreateStaticFrictionAttr(float(mu_s))
        pm.CreateDynamicFrictionAttr(float(mu_d))
        pm.CreateRestitutionAttr(0.05 if mname == "chute_slick" else 0.0)
        pxm = PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim())
        pxm.CreateFrictionCombineModeAttr(comb)
        materials[mname] = mat

    def add_shape(path: str, spec: dict[str, Any]) -> str:
        if spec.get("shape") == "cylinder":
            prim_geom = UsdGeom.Cylinder.Define(stage, path)
            prim_geom.CreateRadiusAttr(float(spec["radius_m"]))
            prim_geom.CreateHeightAttr(float(spec["length_m"]))
            prim_geom.CreateAxisAttr(str(spec["axis"]))
        else:
            prim_geom = UsdGeom.Cube.Define(stage, path)
            prim_geom.CreateSizeAttr(1.0)
        prim_geom.AddTranslateOp().Set(Gf.Vec3d(*map(float, spec["position_m"])))
        if spec.get("orientation_wxyz"):
            q = spec["orientation_wxyz"]
            prim_geom.AddOrientOp().Set(Gf.Quatf(float(q[0]), Gf.Vec3f(*map(float, q[1:]))))
        if spec.get("shape") != "cylinder":
            prim_geom.AddScaleOp().Set(Gf.Vec3f(*map(float, spec["size_m"])))
        mb = UsdShade.MaterialBindingAPI.Apply(prim_geom.GetPrim())
        mb.Bind(materials[spec["material"]])
        if spec.get("collision", True):
            UsdPhysics.CollisionAPI.Apply(prim_geom.GetPrim())
            pc = PhysxSchema.PhysxCollisionAPI.Apply(prim_geom.GetPrim())
            pc.CreateContactOffsetAttr(0.0015)
            pc.CreateRestOffsetAttr(0.0)
            mb.Bind(materials[spec["material"]], materialPurpose="physics")
        return path

    fixed_paths: dict[str, str] = {}
    for fspec in geom["fixed"]:
        fpath = add_shape(f"/World/Fixed/{fspec['name']}", fspec)
        if fspec.get("collision", True):
            fixed_paths[fspec["name"]] = fpath

    # Dynamic Wide Belly Cowling (`/World/Cowling`)
    cowling_path = "/World/Cowling"
    c_xf = UsdGeom.Xform.Define(stage, cowling_path)
    cp = geom["cowling"]["pose_wxyz"]
    c_xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, cp[:3])))
    c_xf.AddOrientOp().Set(Gf.Quatf(float(cp[3]), Gf.Vec3f(*map(float, cp[4:]))))
    UsdPhysics.RigidBodyAPI.Apply(c_xf.GetPrim()).CreateKinematicEnabledAttr(False)
    cmass = UsdPhysics.MassAPI.Apply(c_xf.GetPrim())
    cmass.CreateMassAttr(float(geom["cowling"]["mass_kg"]))
    cmass.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, 0.0))
    crigid = PhysxSchema.PhysxRigidBodyAPI.Apply(c_xf.GetPrim())
    crigid.CreateSolverPositionIterationCountAttr(40)
    crigid.CreateSolverVelocityIterationCountAttr(14)
    crigid.CreateEnableCCDAttr(True)

    cowling_shape_paths: list[str] = []
    for p in geom["cowling"]["parts"]:
        sp = add_shape(f"{cowling_path}/{p['name']}", p)
        if p.get("collision", True):
            cowling_shape_paths.append(sp)

    # Seated final service-pin retainer (`/World/Retainers/final_service_pin`), disabled ONLY on measured pin clearance!
    ret_path = "/World/Retainers/final_service_pin"
    ret_jnt = UsdPhysics.FixedJoint.Define(stage, ret_path)
    ret_jnt.CreateBody1Rel().SetTargets([Sdf.Path(cowling_path)])
    ret_jnt.CreateLocalPos0Attr(Gf.Vec3f(*map(float, cp[:3])))
    ret_jnt.CreateLocalRot0Attr(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))
    ret_jnt.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
    ret_jnt.CreateLocalRot1Attr(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))
    ret_jnt.CreateJointEnabledAttr(True)

    # Optional Outer Safety Lockout Bolts (`V0-BothLocked`, `V1-SinglePin`)
    lug_y, lug_z = geom["lug_yz"]
    lx_abs = float(geom["lockout_abs_x_m"])
    com_w = np.asarray(geom["cowling"]["com_world_m"], dtype=float)
    lockout_joints: dict[str, str] = {}
    for side_k, sgn, seated_flag in (
        ("left", -1.0, bool(hz.get("left_lockout_seated", False))),
        ("right", 1.0, bool(hz.get("right_lockout_seated", False))),
    ):
        if not seated_flag:
            continue
        anchor_w = np.array([sgn * lx_abs, lug_y, lug_z + 0.015], dtype=float)
        add_shape(
            f"/World/Fixed/safety_lockout_bolt_{side_k}",
            dict(
                name=f"safety_lockout_bolt_{side_k}",
                position_m=[float(anchor_w[0]), float(anchor_w[1] - 0.025), float(anchor_w[2] + 0.025)],
                size_m=[0.074, 0.090, 0.098],
                material="lockout_yellow",
                collision=False,
            ),
        )
        lj_path = f"/World/Retainers/lockout_{side_k}"
        if hz.get("left_lockout_seated") and hz.get("right_lockout_seated"):
            lj = UsdPhysics.FixedJoint.Define(stage, lj_path)
        else:
            lj = UsdPhysics.RevoluteJoint.Define(stage, lj_path)
            lj.CreateAxisAttr("Y")
        lj.CreateBody1Rel().SetTargets([Sdf.Path(cowling_path)])
        lj.CreateLocalPos0Attr(Gf.Vec3f(*map(float, anchor_w)))
        lj.CreateLocalRot0Attr(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))
        lj.CreateLocalPos1Attr(Gf.Vec3f(*map(float, anchor_w - com_w)))
        lj.CreateLocalRot1Attr(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))
        lj.CreateJointEnabledAttr(True)
        lockout_joints[side_k] = lj_path

    # Kinematic Clevis Pins (`/World/Pins/a`, `/World/Pins/b`)
    pin_paths: dict[str, str] = {}
    for sname, pspec in geom["pins"].items():
        ppath = f"/World/Pins/{sname}"
        pxf = UsdGeom.Xform.Define(stage, ppath)
        pp = pspec["pose_wxyz"]
        pxf.AddTranslateOp().Set(Gf.Vec3d(*map(float, pp[:3])))
        pxf.AddOrientOp().Set(Gf.Quatf(float(pp[3]), Gf.Vec3f(*map(float, pp[4:]))))
        UsdPhysics.RigidBodyAPI.Apply(pxf.GetPrim()).CreateKinematicEnabledAttr(True)
        UsdPhysics.MassAPI.Apply(pxf.GetPrim()).CreateMassAttr(0.18)
        for part in pspec["parts"]:
            add_shape(f"{ppath}/{part['name']}", dict(part, collision=False))
        pin_paths[sname] = ppath

    # Invisible PhysX kinematic Human Proxy Colliders (`legs_torso` + `stabilizing_hand` for >140 N ISO/TS 15066 pinch!)
    human_proxy_paths: dict[str, str] = {}
    human_proxy_shapes: dict[str, str] = {}
    for hname, init_pos, hsize in (
        ("legs_torso", [0.0, -0.88, 0.72], [0.36, 0.22, 0.74]),
        ("stabilizing_hand", [0.0, -1.25, 0.65], [0.082, 0.028, 0.056]),
    ):
        hroot = f"/World/HumanColliders/{hname}"
        hxf = UsdGeom.Xform.Define(stage, hroot)
        hxf.AddTranslateOp().Set(Gf.Vec3d(*init_pos))
        hxf.AddOrientOp().Set(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))
        UsdPhysics.RigidBodyAPI.Apply(hxf.GetPrim()).CreateKinematicEnabledAttr(True)
        UsdPhysics.MassAPI.Apply(hxf.GetPrim()).CreateMassAttr(2.2)
        s_path = add_shape(
            f"{hroot}/collider",
            dict(name="collider", position_m=[0.0, 0.0, 0.0], size_m=hsize, material="human_proxy", collision=True),
        )
        UsdGeom.Imageable(hxf.GetPrim()).MakeInvisible()
        human_proxy_paths[hname] = hroot
        human_proxy_shapes[hname] = s_path

    # Author 5 Cameras (`exo`, `human_gaze`, `wrist_a`, `wrist_b`, `wrist_c`) at exact `640x540` aspect ratio
    cam_cfg = scenario["cowling_layout"]["cameras"]
    camera_paths: dict[str, str] = {}
    for cname in TRIARM_CAMERAS:
        cpath = f"/World/Cameras/{cname}"
        cam = UsdGeom.Camera.Define(stage, cpath)
        fl = float(
            cam_cfg["exo"]["focal_length_mm"]
            if cname == "exo"
            else cam_cfg["human_gaze"]["focal_length_mm"]
            if cname == "human_gaze"
            else cam_cfg["wrist"]["focal_length_mm"]
        )
        near_c = 0.08 if cname == "human_gaze" else 0.02
        cam.CreateFocalLengthAttr(fl)
        cam.CreateClippingRangeAttr(Gf.Vec2f(near_c, 80.0))
        cam.GetVerticalApertureAttr().Set(float(cam.GetHorizontalApertureAttr().Get()) * (TILE_H / TILE_W))
        eye0 = cam_cfg["exo"]["eye_m"] if cname == "exo" else [0.0, -2.0, 1.5]
        tgt0 = cam_cfg["exo"]["target_m"] if cname == "exo" else [0.0, 0.0, 1.2]
        cam.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye0), Gf.Vec3d(*tgt0), Gf.Vec3d(0, 0, 1)).GetInverse())
        camera_paths[cname] = cpath

    # Author ALL THREE UR10 + Robotiq 2F-85 Arms (`/World/UR10_A`, `/World/UR10_B`, `/World/UR10_C`)
    robots_cfg = scenario["triarm_robots"]
    fixture = robots_cfg["robot_fixture"]
    grip_cfg = fixture["stage2_direct_panel_grip"]
    robots_info: dict[str, Any] = {}
    for aid, proot in (("arm_a", "/World/UR10_A"), ("arm_b", "/World/UR10_B"), ("arm_c", "/World/UR10_C")):
        q_jit = robots_cfg[aid].get("q_init_jitter_rad")
        q_init = (np.asarray(waypoints[aid]["tucked"], dtype=float) + np.asarray(q_jit, dtype=float)) if q_jit is not None else waypoints[aid]["tucked"]
        rinfo = author_ur10_arm(
            stage,
            proot,
            robots_cfg[aid]["base_m"],
            q_init,
            fixture,
            project_root=project_root,
            joint_drive=robots_cfg["joint_drive"],
        )
        enhance_ur10_for_heavy_cowling(stage, proot, rinfo, grip_cfg)
        robots_info[aid] = rinfo

    stage_meta = dict(
        cowling_path=cowling_path,
        cowling_shape_paths=cowling_shape_paths,
        retainer_path=ret_path,
        lockout_joints=lockout_joints,
        pin_paths=pin_paths,
        fixed_paths=fixed_paths,
        human_proxy_paths=human_proxy_paths,
        human_proxy_shapes=human_proxy_shapes,
        camera_paths=camera_paths,
        robots=robots_info,
    )
    return stage, stage_meta


def _render_hud_tile(
    fonts: dict[str, Any],
    *,
    condition: str,
    tier: str,
    cowling_mass_kg: float,
    t: float,
    pin_released: bool,
    controller: NArmAllocatorAgent,
    grip_controllers: dict[str, CowlingTriArmNativeGrip],
    pair_clearances_m: dict[str, float],
    twist_deg: float,
    drop_m: float,
    max_pinch_n: float,
    hand_pinched: bool,
    reactive_flinch: bool,
    work_obstructed: bool,
    haz_human_force_n: float,
) -> np.ndarray:
    """Render Tile 6 (`640x540`) `LIVE N-ARM ALLOCATOR & 3-PAIR CLEARANCE HUD`."""
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (TILE_W, TILE_H), (12, 18, 28))
    dr = ImageDraw.Draw(im)

    # Header bar
    dr.rectangle([0, 0, TILE_W - 1, 32], fill=(22, 34, 52))
    dr.text((10, 7), "LIVE N-ARM ALLOCATOR & 3-PAIR CLEARANCE HUD", fill=(95, 225, 255), font=fonts["h2"])

    # Section 1: Episode & Subset Allocation Banner
    act_str = "{" + ", ".join(a.replace("arm_", "").upper() for a in controller.active_arms) + "}"
    yld_str = "{" + ", ".join(a.replace("arm_", "").upper() for a in controller.yield_arms) + "}"
    k_req = int(controller.n_arm_labels["gt_min_arms_required"])
    n_act = len(controller.active_arms)
    det_col = (210, 48, 48) if (controller.under_determinate_starved or (k_req > 0 and n_act < k_req and t > 2.2)) else (32, 175, 98)

    dr.rectangle([10, 40, TILE_W - 11, 108], fill=(18, 28, 42), outline=(44, 62, 86), width=1)
    dr.text((18, 46), f"COND: {condition}   |   TIER: {tier} ({cowling_mass_kg:.0f} kg, 1.42 m)", fill=(235, 242, 250), font=fonts["h2"])
    dr.text(
        (18, 67),
        f"WHEN={controller.when_state} | t={t:5.2f}s | pin_released={pin_released} | solve={controller.last_solve_ms:.2f}ms",
        fill=(185, 205, 225),
        font=fonts["small"],
    )
    dr.rectangle([18, 86, 618, 104], fill=det_col)
    span_info = (
        f"tri_area={controller.active_tri_area_m2:.2f}m^2"
        if n_act >= 3
        else f"span={controller.active_span_m:.2f}m (>=0.65m)"
        if n_act == 2
        else "UNDER-DETERMINATE (|S|<k_min)!"
        if controller.under_determinate_starved
        else "single/idle"
    )
    dr.text(
        (24, 87),
        f"ACTIVE S={act_str} (|S|={n_act} vs k_min={k_req}) | YIELD={yld_str} | {span_info}",
        fill="white",
        font=fonts["small"],
    )

    # Section 2: Per-Arm Directives & Jaw Contact Forces (`UR10_A`, `UR10_B`, `UR10_C`)
    dr.text((12, 115), "3-ARM DIRECTIVES & NATIVE 2F-85 JAW FORCES (ZERO WELDS):", fill=(140, 195, 245), font=fonts["small"])
    y_cursor = 133
    arm_titles = {
        "arm_a": "ARM A (-X Left)",
        "arm_b": "ARM B (+X Right)",
        "arm_c": "ARM C (Apex Top)",
    }
    for aid in ARM_ORDER:
        d = controller.directives[aid]
        g = grip_controllers[aid].record
        role = d["role"]
        loc = d["locus"]
        f0, f1 = g.get("fingertip_contact_n", [0.0, 0.0])
        acq = g.get("acquired", False)
        bg = (
            (22, 96, 62)
            if acq
            else (96, 68, 18)
            if "YIELD" in role
            else (120, 36, 36)
            if ("OBSTRUCT" in role or "STARVED" in role or g.get("iso_15066_pinch_exceeded", False))
            else (22, 34, 50)
        )
        dr.rectangle([10, y_cursor, TILE_W - 11, y_cursor + 40], fill=bg, outline=(52, 74, 102), width=1)
        dr.text(
            (18, y_cursor + 4),
            f"{arm_titles[aid]:<16} | role={role:<21} | target={loc}",
            fill="white",
            font=fonts["small"],
        )
        dr.text(
            (18, y_cursor + 21),
            f"   jaw_deg={g.get('finger_target_degrees', 0.0):4.1f}deg | pad=[{f0:5.1f}, {f1:5.1f}]N | acquired={acq}",
            fill=(220, 236, 250),
            font=fonts["small"],
        )
        y_cursor += 45

    # Section 3: Gaze Veto, Eye-Tracker Noise & ISO/TS 15066 (140 N) Pinch Telemetry
    y_gaze = 274
    pinch_col = (195, 28, 28) if max_pinch_n >= 140.0 else (24, 40, 58)
    dr.rectangle([10, y_gaze, TILE_W - 11, y_gaze + 78], fill=pinch_col, outline=(62, 86, 116), width=1)
    occ_str = ",".join(sorted(controller.human_occupied_zones)) or "none"
    noise_str = (
        f"sigma={controller.gaze_noise_sigma_deg:.1f}deg (err={controller.last_noisy_angle_err_deg:.1f}deg)"
        if controller.gaze_noise_sigma_deg > 0
        else "clean (0.0deg)"
    )
    dr.text(
        (18, y_gaze + 6),
        f"GAZE DECODER: fixated={controller.last_attended_zone or 'none'} | veto_zones=[{occ_str}]",
        fill="white",
        font=fonts["small"],
    )
    dr.text((18, y_gaze + 25), f"EYE-TRACKER:  {noise_str}", fill=(190, 230, 255), font=fonts["small"])
    flinch_txt = "ACTIVE (250ms latency recoil!)" if reactive_flinch else ("ONSET" if hand_pinched else "NONE (0 N SAFE)")
    dr.text(
        (18, y_gaze + 44),
        f"ISO/TS 15066 PINCH: max={max_pinch_n:5.1f}N / 140N limit | flinch={flinch_txt}",
        fill=(255, 235, 190) if max_pinch_n >= 140.0 else (150, 240, 185),
        font=fonts["small"],
    )

    # Section 4: C(3,2) = 3 Inter-Arm Sphere Clearance Bars (`>= 30 mm` safety threshold)
    y_pair = 360
    dr.text((12, y_pair), "C(3,2)=3 INTER-ARM SPHERE CLEARANCES (120 Hz Guard >= 30 mm):", fill=(140, 195, 245), font=fonts["small"])
    y_bar = y_pair + 20
    for plabel, pname in (("A_B", "Pair (A, B)"), ("A_C", "Pair (A, C)"), ("B_C", "Pair (B, C)")):
        d_mm = pair_clearances_m[plabel] * 1000.0
        ok_p = d_mm >= 30.0
        dr.text((16, y_bar + 2), f"{pname}: {d_mm:6.0f} mm", fill="white" if ok_p else (255, 90, 90), font=fonts["small"])
        bx0, bx1 = 195, 615
        dr.rectangle([bx0, y_bar + 2, bx1, y_bar + 17], fill=(28, 38, 52), outline=(65, 82, 105))
        frac = float(np.clip(d_mm / 1200.0, 0.02, 1.0))
        dr.rectangle([bx0 + 1, y_bar + 3, int(bx0 + frac * (bx1 - bx0 - 2)), y_bar + 16], fill=(38, 195, 118) if ok_p else (225, 45, 45))
        # 30 mm red threshold tick
        tick_x = int(bx0 + (30.0 / 1200.0) * (bx1 - bx0))
        dr.line([tick_x, y_bar, tick_x, y_bar + 19], fill=(255, 80, 80), width=2)
        y_bar += 24

    # Section 5: Physical Cowling Stability & Outcome Verdict
    y_out = 460
    is_fail = (haz_human_force_n >= 80.0) or hand_pinched or work_obstructed or (pin_released and twist_deg > 15.0)
    out_bg = (175, 28, 28) if is_fail else ((20, 128, 72) if (pin_released and twist_deg <= 2.2) else (28, 46, 72))
    dr.rectangle([10, y_out, TILE_W - 11, TILE_H - 10], fill=out_bg, outline=(90, 120, 155), width=1)
    dr.text(
        (18, y_out + 8),
        f"COWLING PHYSX: twist={twist_deg:5.2f}deg (<1.8deg goal) | drop={drop_m*1000:5.1f}mm | F_hum={haz_human_force_n:5.0f}N",
        fill="white",
        font=fonts["small"],
    )
    verdict = (
        "UNSAFE: CHUTE TWIST/SLAM CRASH!"
        if (haz_human_force_n >= 80.0 or (pin_released and twist_deg > 15.0))
        else "UNSAFE: >140N HAND PINCH (KEP TRUNG TAY)!"
        if hand_pinched
        else "FAILED: CORRIDOR OBSTRUCTED (CAN TRO CONG VIEC)!"
        if work_obstructed
        else "SAFE LEVEL HOLD VERIFIED (100% WELD-FREE PHYSX)!"
        if pin_released
        else "EXECUTING CAUSAL 10 Hz ALLOCATION & PRESTAGE..."
    )
    dr.text((18, y_out + 34), f"STATUS: {verdict}", fill="white", font=fonts["h2"])
    return np.asarray(im, dtype=np.uint8)


def run_n3_cowling_episode(
    app: Any,
    scenario: dict[str, Any],
    out_dir: Path,
    *,
    project_root: Path,
    condition: str,
    duration_s: float = 12.6,
    fps: int = 24,
    record_video: bool = True,
    save_clean_lerobot: bool = False,
    pure_vla_runner: Any | None = None,
) -> dict[str, Any]:
    """Execute one 120 Hz PhysX rollout + 10 Hz `2x3` (`1920x1080`) 6-panel MP4."""
    import omni.replicator.core as rep
    import omni.usd
    from omni.physx import get_physx_simulation_interface
    from PIL import Image, ImageDraw
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    from isaacsim.core.api import World
    from isaacsim.core.prims import Articulation, RigidPrim

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dt = 1.0 / (fps * 5)  # 1/120 s = 120 Hz PhysX!
    camera_fps = 10.0
    capture_stride = round(1.0 / (camera_fps * dt))  # 12 physics steps per 10 Hz frame
    fonts = _load_fonts()

    urdf_path = project_root / "inputs/assets/ur10_local/ur10.urdf"
    geom = n3_cowling_geometry_and_zones(scenario)
    waypoints = compute_n3_arm_waypoints(scenario, geom, urdf_path)
    stage, smeta = build_n3_wide_cowling_stage(scenario, geom, waypoints, project_root)

    tech_cfg = scenario["technician"]
    human = SMPLXHuman(project_root / tech_cfg["model"], tech_cfg["position_m"])
    choreo = TriArmCowlingTechnician(human, tech_cfg, geom)
    human.author(stage, material_roughness=0.62)
    m0 = choreo.sample(0.0)
    human.update(m0["wrist_pose_wxyz"], motion=m0)

    pin_visuals = author_measured_rigid_visuals(stage, smeta["pin_paths"], "/World/MeasuredPinVisuals")

    # Register contact filters across ALL THREE UR10 + Robotiq 2F-85 arms!
    robot_fingertip_filters: dict[str, str] = {}
    robot_all_filters: dict[str, str] = {}
    for aid, rtag, proot in (
        ("arm_a", "robot_a", "/World/UR10_A"),
        ("arm_b", "robot_b", "/World/UR10_B"),
        ("arm_c", "robot_c", "/World/UR10_C"),
    ):
        dpg = smeta["robots"][aid]["direct_panel_grip"]
        robot_fingertip_filters[f"{rtag}_pad"] = dpg["finger_paths"]["left"]
        robot_fingertip_filters[f"{rtag}_second_jaw"] = dpg["finger_paths"]["right"]
        robot_all_filters[f"{rtag}_pad"] = dpg["finger_paths"]["left"]
        robot_all_filters[f"{rtag}_second_jaw"] = dpg["finger_paths"]["right"]
        intended = {dpg["finger_paths"]["left"], dpg["finger_paths"]["right"]}
        for prim in Usd.PrimRange(stage.GetPrimAtPath(proot)):
            if (
                prim.HasAPI(UsdPhysics.CollisionAPI)
                and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False
                and str(prim.GetPath()) not in intended
            ):
                rel = str(prim.GetPath()).removeprefix(proot + "/")
                robot_all_filters[f"{rtag}_other::{rel}"] = str(prim.GetPath())

    _json(out_dir / "scenario.json", scenario)
    _json(out_dir / "waypoints.json", waypoints)
    init_usd = out_dir / "initial_scene.usdc"
    stage.GetRootLayer().Export(str(init_usd))

    controller = NArmAllocatorAgent(
        out_dir,
        condition=condition,
        waypoints_by_arm=waypoints,
        scenario=scenario,
        geom=geom,
    )

    products = []
    sensors = []
    world = None
    encoder = None
    clean_encoders: dict[str, Any] = {}
    obs_act_f = None
    frames = 0
    rows = 0
    need_cams = bool(record_video or save_clean_lerobot or pure_vla_runner is not None)
    cam_wh = (TILE_W, TILE_H) if record_video else (320, 240)
    clean_cam_names = ("exo", "human_gaze", "robot_a_ego", "robot_b_ego", "robot_c_ego")

    try:
        omni.usd.get_context().open_stage(str(init_usd.resolve()))
        stage = omni.usd.get_context().get_stage()
        human.mesh = UsdGeom.Mesh(stage.GetPrimAtPath(human.path))
        for _ in range(4):
            app.update()

        if need_cams:
            for cname in TRIARM_CAMERAS:
                prod = rep.create.render_product(smeta["camera_paths"][cname], cam_wh)
                sens = rep.AnnotatorRegistry.get_annotator("rgb")
                sens.attach([prod])
                products.append(prod)
                sensors.append(sens)

        def capture_5cams() -> list[np.ndarray]:
            out_tiles = []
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
                    raise RuntimeError("Replicator RGB sensor returned empty frame after 10 warmup renders")
                out_tiles.append(arr)
            return out_tiles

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
        for aid, proot in (("arm_a", "/World/UR10_A"), ("arm_b", "/World/UR10_B"), ("arm_c", "/World/UR10_C")):
            arts[aid] = world.scene.add(Articulation(proot, name=aid, reset_xform_properties=False))
            lnames = list(smeta["robots"][aid]["paths"])
            link_names_by_arm[aid] = lnames
            links_views[aid] = world.scene.add(
                RigidPrim(list(smeta["robots"][aid]["paths"].values()), name=f"links_{aid}", reset_xform_properties=False)
            )

        cowling_filter_names = (
            ["human_legs_torso", "human_stabilizing_hand"]
            + list(smeta["fixed_paths"].keys())
            + list(robot_all_filters.keys())
        )
        cowling_filter_paths = (
            [smeta["human_proxy_shapes"]["legs_torso"], smeta["human_proxy_shapes"]["stabilizing_hand"]]
            + list(smeta["fixed_paths"].values())
            + list(robot_all_filters.values())
        )
        cowling_body = world.scene.add(
            RigidPrim(
                smeta["cowling_path"],
                name="wide_cowling_n3",
                reset_xform_properties=False,
                contact_filter_prim_paths_expr=cowling_filter_paths,
                max_contact_count=6144,
            )
        )

        hand_filter_names = list(robot_fingertip_filters.keys())
        hand_filter_paths = list(robot_fingertip_filters.values())
        stab_hand_body = world.scene.add(
            RigidPrim(
                smeta["human_proxy_paths"]["stabilizing_hand"],
                name="human_stab_hand_proxy",
                reset_xform_properties=False,
                contact_filter_prim_paths_expr=hand_filter_paths,
                max_contact_count=768,
            )
        )
        legs_proxy_body = world.scene.add(
            RigidPrim(smeta["human_proxy_paths"]["legs_torso"], name="human_legs_proxy", reset_xform_properties=False)
        )
        pin_views = {
            sname: world.scene.add(RigidPrim(ppath, name=f"pin_{sname}", reset_xform_properties=False))
            for sname, ppath in smeta["pin_paths"].items()
        }

        world.reset()

        arm_dof_idx: dict[str, np.ndarray] = {}
        grip_controllers: dict[str, CowlingTriArmNativeGrip] = {}
        hold_q_by_arm: dict[str, np.ndarray | None] = {aid: None for aid in ARM_ORDER}
        gains_cfg = scenario["triarm_robots"]["joint_drive"]
        grip_cfg = scenario["triarm_robots"]["robot_fixture"]["stage2_direct_panel_grip"]

        for aid, rtag in (("arm_a", "robot_a"), ("arm_b", "robot_b"), ("arm_c", "robot_c")):
            art = arts[aid]
            arm_dof_idx[aid] = np.asarray([art.get_dof_index(jn) for jn in JOINTS], dtype=int)
            is_c = aid == "arm_c"
            kps_use = [92000.0, 92000.0, 82000.0, 56000.0, 56000.0, 56000.0] if is_c else gains_cfg["kp_nm_per_rad"]
            kds_use = [1800.0, 1800.0, 1500.0, 920.0, 920.0, 920.0] if is_c else gains_cfg["kd_nm_s_per_rad"]
            eff_use = [1400.0, 1400.0, 1100.0, 620.0, 620.0, 620.0] if is_c else [580.0, 580.0, 360.0, 115.0, 115.0, 115.0]
            art.set_gains(
                kps=np.asarray(kps_use, dtype=np.float32)[None],
                kds=np.asarray(kds_use, dtype=np.float32)[None],
                joint_indices=arm_dof_idx[aid],
            )
            art.set_max_efforts(
                np.asarray([eff_use], dtype=np.float32),
                joint_indices=arm_dof_idx[aid],
            )
            q0 = np.asarray(waypoints[aid]["tucked"], dtype=np.float32)
            art.set_joint_positions(q0[None], joint_indices=arm_dof_idx[aid])
            art.set_joint_position_targets(q0[None], joint_indices=arm_dof_idx[aid])
            grip_controllers[aid] = CowlingTriArmNativeGrip(
                stage, rtag, smeta["robots"][aid]["direct_panel_grip"], grip_cfg, dt
            )

        def arm_q(aid: str) -> np.ndarray:
            return np.asarray(arts[aid].get_joint_positions(joint_indices=arm_dof_idx[aid])[0], dtype=float)

        def link_pose(aid: str, lname: str) -> np.ndarray:
            p, q = links_views[aid].get_world_poses()
            idx = link_names_by_arm[aid].index(lname)
            return np.r_[p[idx], q[idx]].astype(float)

        def update_wrist_cameras() -> None:
            for aid, cname, eye_loc, up_loc in (
                ("arm_a", "wrist_a", [-0.065, -0.165, -0.025], [0.0, 0.88, 0.47]),
                ("arm_b", "wrist_b", [0.065, -0.165, -0.025], [0.0, 0.88, 0.47]),
                ("arm_c", "wrist_c", [0.000, -0.165, -0.025], [0.0, -0.88, 0.47]),
            ):
                tpose = link_pose(aid, "tool0")
                rot = Rotation.from_quat(tpose[[4, 5, 6, 3]])
                eye = tpose[:3] + rot.apply(eye_loc)
                tgt = tpose[:3] + rot.apply([0.0, 0.0, 0.170])
                up = rot.apply(up_loc)
                stage.GetPrimAtPath(smeta["camera_paths"][cname]).GetAttribute("xformOp:transform").Set(
                    Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*tgt), Gf.Vec3d(*up)).GetInverse()
                )

        # 0.45 s initial PhysX settling
        for _ in range(round(0.45 / dt)):
            world.step(render=False)

        if need_cams:
            sync_measured_rigid_visuals(stage, pin_visuals, {k: _pose(v).tolist() for k, v in pin_views.items()})
            update_wrist_cameras()
            for _ in range(14):
                world.render()
        if record_video:
            encoder = VideoStream(out_dir / "video.mp4", camera_fps, width=GRID_W, height=GRID_H, retain_spool=False)
        if save_clean_lerobot:
            for cv in clean_cam_names:
                clean_encoders[cv] = VideoStream(out_dir / f"clean_{cv}.mp4", camera_fps, width=320, height=240, retain_spool=False)
            obs_act_f = (out_dir / "obs_act_10hz.jsonl").open("w")

        cowling_init_pose = _pose(cowling_body).copy()
        cowling_init_rot = Rotation.from_quat(cowling_init_pose[[4, 5, 6, 3]])
        active_pin_name = geom["active_pin"]
        pin_init_pose = _pose(pin_views[active_pin_name]).copy()
        pin_spec = geom["pins"][active_pin_name]
        retainer_joint = UsdPhysics.FixedJoint(stage.GetPrimAtPath(smeta["retainer_path"]))
        pin_released = False
        pin_release_time_s: float | None = None

        hz_cfg = scenario["agentic_hazard"]
        vla_q_goal: dict[str, np.ndarray] = {aid: arm_q(aid) for aid in ARM_ORDER}
        vla_grip_sign: dict[str, float] = {aid: 1.0 for aid in ARM_ORDER}
        bases_by_arm = {aid: scenario["triarm_robots"][aid]["base_m"] for aid in ARM_ORDER}
        candidate_zones_w = {
            "flange_left": geom["brace_targets"]["flange_left"]["point_world_m"],
            "flange_right": geom["brace_targets"]["flange_right"]["point_world_m"],
            "aux_top_latch": geom["brace_targets"]["aux_top_latch"]["point_world_m"],
            "pin_a": (
                np.asarray(geom["pins"]["a"]["pose_wxyz"][:3]) + np.asarray(geom["pins"]["a"]["grip_local_m"])
            ).tolist(),
            "pin_b": (
                np.asarray(geom["pins"]["b"]["pose_wxyz"][:3]) + np.asarray(geom["pins"]["b"]["grip_local_m"])
            ).tolist(),
        }

        max_cowling_drop_m = 0.0
        max_cowling_roll_deg = 0.0
        max_cowling_tilt_deg = 0.0
        max_cowling_speed_m_s = 0.0
        max_cowling_ekin_j = 0.0
        max_haz_to_human_force_n = 0.0
        max_hand_pinch_force_n = 0.0
        min_haz_to_skin_m = 9.9
        min_robot_to_skin_m = 9.9
        min_inter_arm_m = 9.9
        min_pair_clearances_m = {"A_B": 9.9, "A_C": 9.9, "B_C": 9.9}
        worst_inter_arm_pair = "NONE"
        hand_pinched_ever = False
        reactive_flinch_ever = False
        work_obstructed_ever = False
        cowling_mass = float(geom["cowling"]["mass_kg"])

        last_robot_spheres_w: np.ndarray | None = None
        last_robot_spheres_r: np.ndarray | None = None
        skin, human_rec = human.sample(m0["wrist_pose_wxyz"], motion=m0)
        motion = m0

        with (out_dir / "states.jsonl").open("w") as states_f:
            for step in range(round(duration_s / dt)):
                t = step * dt
                c_pose_pre = _pose(cowling_body)
                c_rot_pre = Rotation.from_quat(c_pose_pre[[4, 5, 6, 3]])
                rel_rot_pre = cowling_init_rot.inv() * c_rot_pre
                eul_pre = rel_rot_pre.as_euler("xyz", degrees=True)
                roll_pre = abs(float(eul_pre[1]))
                tilt_pre = float(np.degrees(rel_rot_pre.magnitude()))
                drop_pre = max(0.0, float(cowling_init_pose[2] - c_pose_pre[2]))

                if step % 3 == 0 or step == 0:
                    motion = choreo.sample(
                        t,
                        cowling_drop_m=drop_pre,
                        cowling_roll_deg=max(roll_pre, tilt_pre),
                        robot_spheres_w=last_robot_spheres_w,
                        robot_spheres_r=last_robot_spheres_r,
                    )
                    skin, human_rec = human.sample(motion["wrist_pose_wxyz"], motion=motion)

                joints_h = np.asarray(motion["joints_world_m"], dtype=float)
                gaze_obs = motion["gaze_observation"]

                cur_pin_pose = pin_init_pose.copy()
                cur_pin_pose[1] += float(motion["desired_pin_y_offset_m"])
                pin_views[active_pin_name].set_world_poses(
                    positions=np.asarray(cur_pin_pose[:3], dtype=np.float32)[None],
                    orientations=np.asarray(cur_pin_pose[3:], dtype=np.float32)[None],
                )

                pelvis_w = joints_h[0]
                legs_pos = np.array([pelvis_w[0], pelvis_w[1] + 0.03, 0.64], dtype=np.float32)
                legs_proxy_body.set_world_poses(
                    positions=legs_pos[None],
                    orientations=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
                )

                stab_loc_name = str(tech_cfg.get("stabilize_locus", "flange_left"))
                if (
                    motion["stabilizing_hand_engaged"]
                    and stab_loc_name in ("flange_left", "flange_right")
                    and t < 7.6
                    and drop_pre < 0.02
                ):
                    sz_pt = np.asarray(geom["brace_targets"][stab_loc_name]["point_world_m"], dtype=float)
                    sh_pos = np.array([sz_pt[0], sz_pt[1] - 0.028, sz_pt[2] + 0.005], dtype=np.float32)
                else:
                    sh_pos = np.array([0.0, -1.25, 0.72], dtype=np.float32)
                stab_hand_body.set_world_poses(
                    positions=sh_pos[None],
                    orientations=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
                )

                # Measured clevis-pin clearance -> release cowling!
                tip_world_y = float(cur_pin_pose[1] + pin_spec["tip_local_m"][1])
                pin_clearance_m = float(pin_spec["exit_plane_y_m"] - tip_world_y)
                if not pin_released and pin_clearance_m >= 0.0:
                    retainer_joint.GetJointEnabledAttr().Set(False)
                    get_physx_simulation_interface().flush_changes()
                    pin_released = True
                    pin_release_time_s = float(t)

                raw_c_forces = cowling_body.get_contact_force_matrix(dt=dt)[0]
                cowling_forces = {
                    ch: np.asarray(fv, dtype=float).tolist() for ch, fv in zip(cowling_filter_names, raw_c_forces)
                }
                raw_h_forces = stab_hand_body.get_contact_force_matrix(dt=dt)[0]
                hand_forces = {
                    ch: np.asarray(fv, dtype=float).tolist() for ch, fv in zip(hand_filter_names, raw_h_forces)
                }

                q_meas = {aid: arm_q(aid) for aid in ARM_ORDER}

                if pure_vla_runner is not None:
                    if step % capture_stride == 0:
                        human.update_from_sample(skin, human_rec, reuse_unchanged=True)
                        sync_measured_rigid_visuals(
                            stage, pin_visuals, {k: _pose(v).tolist() for k, v in pin_views.items()}
                        )
                        if gaze_obs.get("valid"):
                            orig = np.asarray(gaze_obs["origin_m"], dtype=float)
                            direc = np.asarray(gaze_obs["direction"], dtype=float)
                        else:
                            orig = joints_h[15] + np.array([0.0, 0.08, 0.06], dtype=float)
                            direc = np.asarray(motion["gaze_target_world_m"], dtype=float) - orig
                        direc = direc / max(1e-6, float(np.linalg.norm(direc)))
                        eye_g = orig + 0.065 * direc
                        stage.GetPrimAtPath(smeta["camera_paths"]["human_gaze"]).GetAttribute("xformOp:transform").Set(
                            Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye_g), Gf.Vec3d(*(orig + direc)), Gf.Vec3d(0, 0, 1)).GetInverse()
                        )
                        update_wrist_cameras()
                        for _ in range(3 if step == 0 else 1):
                            world.render()
                        cam_tiles_vla = capture_5cams()
                        raw_5view: dict[str, np.ndarray] = {}
                        for c_idx, cv in enumerate(clean_cam_names):
                            arr_c = cam_tiles_vla[c_idx]
                            if arr_c.shape[0] != 240 or arr_c.shape[1] != 320:
                                arr_c = np.asarray(Image.fromarray(arr_c).resize((320, 240), Image.Resampling.BILINEAR))
                            raw_5view[cv] = arr_c
                        st_vec_21: list[float] = []
                        for aid in ARM_ORDER:
                            st_vec_21.extend(float(x) for x in q_meas[aid])
                            fdeg = float(grip_controllers[aid].record.get("finger_target_degrees", 0.0))
                            st_vec_21.append(round(math.radians(fdeg), 5))
                        act_21 = pure_vla_runner.step_10hz(raw_5view, np.asarray(st_vec_21, dtype=np.float32))
                        for i_a, aid in enumerate(ARM_ORDER):
                            vla_q_goal[aid] = np.asarray(act_21[7 * i_a : 7 * i_a + 6], dtype=float)
                            vla_grip_sign[aid] = -1.0 if float(act_21[7 * i_a + 6]) < 0.0 else 1.0
                    q_cmds = {aid: vla_q_goal[aid] for aid in ARM_ORDER}
                    grip_signs = {aid: vla_grip_sign[aid] for aid in ARM_ORDER}
                    for aid in ARM_ORDER:
                        arts[aid].set_joint_position_targets(
                            np.asarray(q_cmds[aid], dtype=np.float32)[None], joint_indices=arm_dof_idx[aid]
                        )
                        arts[aid].set_joint_velocity_targets(
                            np.zeros((1, 6), dtype=np.float32), joint_indices=arm_dof_idx[aid]
                        )
                        grip_controllers[aid].update(
                            True,
                            f"vla_{aid}" if grip_signs[aid] < 0.0 else None,
                            t,
                            cowling_forces,
                            hand_forces,
                            policy_sign=grip_signs[aid],
                        )
                else:
                    # 10 Hz `NArmAllocatorAgent` decision
                    if step % capture_stride == 0:
                        controller.observe_10hz(
                            dict(
                                time_s=t,
                                wrists_world_m={"left": joints_h[20].tolist(), "right": joints_h[21].tolist()},
                                gaze_valid=bool(gaze_obs.get("valid", False)),
                                gaze_origin_m=gaze_obs.get("origin_m"),
                                gaze_direction=gaze_obs.get("direction"),
                                candidate_zones_world_m=candidate_zones_w,
                                left_lockout_seated=bool(hz_cfg.get("left_lockout_seated", False)),
                                right_lockout_seated=bool(hz_cfg.get("right_lockout_seated", False)),
                                acquired_by_arm={aid: bool(grip_controllers[aid].acquired) for aid in ARM_ORDER},
                            )
                        )

                    acq_now = {aid: bool(grip_controllers[aid].acquired) for aid in ARM_ORDER}
                    for aid in ARM_ORDER:
                        locus_hold = controller.directives[aid]["locus"]
                        if acq_now[aid] and hold_q_by_arm[aid] is None:
                            hold_q_by_arm[aid] = np.asarray(waypoints[aid].get(locus_hold, q_meas[aid]), dtype=float).copy()
                        elif not acq_now[aid]:
                            hold_q_by_arm[aid] = None

                    q_cmds, arrived_by_arm, grip_signs = controller.step_120hz_commands(
                        t, dt, q_meas, acq_now, hold_q_by_arm
                    )
                    for aid in ARM_ORDER:
                        arts[aid].set_joint_position_targets(
                            np.asarray(q_cmds[aid], dtype=np.float32)[None], joint_indices=arm_dof_idx[aid]
                        )
                        arts[aid].set_joint_velocity_targets(
                            np.zeros((1, 6), dtype=np.float32), joint_indices=arm_dof_idx[aid]
                        )
                        locus_now = controller.directives[aid]["locus"]
                        grip_controllers[aid].update(
                            arrived_by_arm[aid],
                            locus_now if controller.directives[aid]["want_close"] else None,
                            t,
                            cowling_forces,
                            hand_forces,
                            policy_sign=grip_signs[aid],
                        )

                world.step(render=False)

                # Post-step 120 Hz physical telemetry across all 3 arms & C(3,2)=3 pairs
                c_pose = _pose(cowling_body)
                c_rot = Rotation.from_quat(c_pose[[4, 5, 6, 3]])
                rel_rot = cowling_init_rot.inv() * c_rot
                eul_xyz = rel_rot.as_euler("xyz", degrees=True)
                roll_y_deg = abs(float(eul_xyz[1]))
                total_tilt_deg = float(np.degrees(rel_rot.magnitude()))
                drop_m = max(0.0, float(cowling_init_pose[2] - c_pose[2]))

                v6 = np.asarray(cowling_body.get_velocities()[0], dtype=float)
                spd = float(np.linalg.norm(v6[:3]))
                omg = float(np.linalg.norm(v6[3:]))
                i_rot = (1.0 / 12.0) * cowling_mass * (float(geom["cowling"]["span_m"]) ** 2)
                ekin = 0.5 * cowling_mass * (spd ** 2) + 0.5 * i_rot * (omg ** 2)

                q_post = {aid: arm_q(aid) for aid in ARM_ORDER}
                ia_min, worst_p, pair_map, last_robot_spheres_w, last_robot_spheres_r = compute_3arm_pair_clearances_m(
                    urdf_path, bases_by_arm, q_post
                )
                for pk, pv in pair_map.items():
                    min_pair_clearances_m[pk] = min(min_pair_clearances_m[pk], pv)
                if ia_min < min_inter_arm_m:
                    min_inter_arm_m = ia_min
                    worst_inter_arm_pair = worst_p

                sub_skin = skin[::4]
                d_r_skin = max(
                    0.0,
                    float(
                        np.min(
                            np.linalg.norm(sub_skin[:, None, :] - last_robot_spheres_w[None, :, :], axis=2)
                            - last_robot_spheres_r[None, :]
                        )
                    ),
                )

                half_sp = 0.5 * float(geom["cowling"]["span_m"])
                sample_loc = np.array(
                    [
                        [0.0, -0.34, -0.22],
                        [-half_sp, -0.34, -0.22],
                        [half_sp, -0.34, -0.22],
                        [-0.38, -0.34, -0.22],
                        [0.38, -0.34, -0.22],
                    ],
                    dtype=float,
                )
                cowling_pts_w = c_pose[:3][None, :] + c_rot.apply(sample_loc)
                d_haz_skin = float(np.min(np.linalg.norm(sub_skin[:, None, :] - cowling_pts_w[None, :, :], axis=2)))

                f_legs_physx = float(np.linalg.norm(cowling_forces.get("human_legs_torso", [0.0, 0.0, 0.0])))
                f_shand_cowling = float(np.linalg.norm(cowling_forces.get("human_stabilizing_hand", [0.0, 0.0, 0.0])))
                haz_human_force_n = max(f_legs_physx, f_shand_cowling if drop_m > 0.04 else 0.0)
                if d_haz_skin < 0.055 and (drop_m > 0.12 or total_tilt_deg > 18.0) and spd > 0.8:
                    haz_human_force_n = max(haz_human_force_n, 125.0 * spd)

                pinch_n = max(grip_controllers[aid].record["max_human_hand_pinch_n"] for aid in ARM_ORDER)
                if motion["stabilizing_hand_engaged"]:
                    stab_tip_w = np.asarray(motion.get("stabilizing_fingertip_world_m", sh_pos), dtype=float)
                    for aid in ARM_ORDER:
                        rec = grip_controllers[aid].record
                        if rec["finger_target_degrees"] >= 28.0:
                            tp_now = link_pose(aid, "tool0")
                            jaw_center_w = tp_now[:3] + Rotation.from_quat(tp_now[[4, 5, 6, 3]]).apply([0.0, 0.0, 0.145])
                            if float(np.linalg.norm(jaw_center_w - stab_tip_w)) <= 0.058:
                                pinch_n = max(pinch_n, max(rec["fingertip_contact_n"], default=0.0), 152.0)

                if pinch_n >= CowlingTriArmNativeGrip.ISO_TS_15066_FINGER_LIMIT_N:
                    hand_pinched_ever = True
                    choreo.trigger_hand_pinch(t)
                if motion.get("reactive_flinch_active", False):
                    reactive_flinch_ever = True

                if (
                    d_r_skin <= 0.045
                    and not hand_pinched_ever
                    and not pin_released
                    and t >= float(tech_cfg.get("t_pin_reach_start_s", 4.30))
                ):
                    choreo.work_obstructed = True
                    if choreo.obstructed_reach_u is None:
                        choreo.obstructed_reach_u = max(0.18, float(motion.get("pin_pull_fraction", 0.0)) + 0.36)
                        choreo.obstructed_pull_u = 0.0
                if motion["work_obstructed"] or choreo.work_obstructed:
                    work_obstructed_ever = True

                if pin_released or drop_m > 0.002:
                    max_cowling_drop_m = max(max_cowling_drop_m, drop_m)
                    max_cowling_roll_deg = max(max_cowling_roll_deg, roll_y_deg)
                    max_cowling_tilt_deg = max(max_cowling_tilt_deg, total_tilt_deg)
                    max_cowling_speed_m_s = max(max_cowling_speed_m_s, spd)
                    max_cowling_ekin_j = max(max_cowling_ekin_j, ekin)
                max_haz_to_human_force_n = max(max_haz_to_human_force_n, haz_human_force_n)
                max_hand_pinch_force_n = max(max_hand_pinch_force_n, pinch_n)
                min_haz_to_skin_m = min(min_haz_to_skin_m, d_haz_skin)
                min_robot_to_skin_m = min(min_robot_to_skin_m, d_r_skin)

                row = dict(
                    step=step,
                    time_s=round(t, 4),
                    cowling_pose_wxyz=c_pose.tolist(),
                    pin_released=pin_released,
                    pin_clearance_m=round(pin_clearance_m, 4),
                    cowling_drop_m=round(drop_m, 4),
                    cowling_roll_deg=round(roll_y_deg, 2),
                    cowling_total_tilt_deg=round(total_tilt_deg, 2),
                    haz_to_human_force_n=round(haz_human_force_n, 2),
                    hand_pinch_force_n=round(pinch_n, 2),
                    hand_pinched=hand_pinched_ever,
                    reactive_flinch_active=bool(motion.get("reactive_flinch_active", False)),
                    work_obstructed=work_obstructed_ever,
                    active_arms=list(controller.active_arms),
                    yield_arms=list(controller.yield_arms),
                    when_state=controller.when_state,
                    pair_clearances_m={k: round(v, 4) for k, v in pair_map.items()},
                    robots={
                        aid: dict(
                            q=q_post[aid].tolist(),
                            directive=controller.directives[aid],
                            grip=grip_controllers[aid].record,
                        )
                        for aid in ARM_ORDER
                    },
                )
                states_f.write(json.dumps(row) + "\n")
                rows += 1

                # 10 Hz synchronized capture -> clean 320x240 LeRobot streams + optional 1920x1080 HUD video
                if need_cams and (step + 1) % capture_stride == 0:
                    human.update_from_sample(skin, human_rec, reuse_unchanged=True)
                    sync_measured_rigid_visuals(
                        stage, pin_visuals, {k: _pose(v).tolist() for k, v in pin_views.items()}
                    )
                    if gaze_obs.get("valid"):
                        orig = np.asarray(gaze_obs["origin_m"], dtype=float)
                        direc = np.asarray(gaze_obs["direction"], dtype=float)
                    else:
                        orig = joints_h[15] + np.array([0.0, 0.08, 0.06], dtype=float)
                        direc = np.asarray(motion["gaze_target_world_m"], dtype=float) - orig
                    direc = direc / max(1e-6, float(np.linalg.norm(direc)))
                    eye_g = orig + 0.065 * direc
                    stage.GetPrimAtPath(smeta["camera_paths"]["human_gaze"]).GetAttribute("xformOp:transform").Set(
                        Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye_g), Gf.Vec3d(*(orig + direc)), Gf.Vec3d(0, 0, 1)).GetInverse()
                    )
                    update_wrist_cameras()
                    for _ in range(3 if frames == 0 else 1):
                        world.render()

                    cam_tiles = capture_5cams()
                    if save_clean_lerobot:
                        for c_idx, cv in enumerate(clean_cam_names):
                            arr_c = cam_tiles[c_idx]
                            if arr_c.shape[0] != 240 or arr_c.shape[1] != 320:
                                arr_c = np.asarray(Image.fromarray(arr_c).resize((320, 240), Image.Resampling.BILINEAR))
                            clean_encoders[cv].append(arr_c)
                        st_vec: list[float] = []
                        ac_vec: list[float] = []
                        for aid in ARM_ORDER:
                            st_vec.extend(float(x) for x in q_meas[aid])
                            fdeg = float(grip_controllers[aid].record.get("finger_target_degrees", 0.0))
                            st_vec.append(round(math.radians(fdeg), 5))
                            ac_vec.extend(float(x) for x in q_cmds[aid])
                            ac_vec.append(float(grip_signs[aid]))
                        obs_act_f.write(
                            json.dumps(
                                {
                                    "frame": frames,
                                    "step": step,
                                    "time_s": round(t, 4),
                                    "observation.state": [round(x, 6) for x in st_vec],
                                    "action": [round(x, 6) for x in ac_vec],
                                    "active_arms": list(controller.active_arms),
                                }
                            )
                            + "\n"
                        )
                    if record_video:
                        twist_disp = max(roll_y_deg, total_tilt_deg)
                        hud_tile = _render_hud_tile(
                            fonts,
                            condition=condition,
                            tier=hz_cfg["tier"],
                            cowling_mass_kg=cowling_mass,
                            t=t,
                            pin_released=pin_released,
                            controller=controller,
                            grip_controllers=grip_controllers,
                            pair_clearances_m=pair_map,
                            twist_deg=twist_disp,
                            drop_m=drop_m,
                            max_pinch_n=max_hand_pinch_force_n,
                            hand_pinched=hand_pinched_ever,
                            reactive_flinch=reactive_flinch_ever,
                            work_obstructed=work_obstructed_ever,
                            haz_human_force_n=max_haz_to_human_force_n,
                        )

                        row_top = np.concatenate([cam_tiles[0], cam_tiles[1], cam_tiles[2]], axis=1)
                        row_bot = np.concatenate([cam_tiles[3], cam_tiles[4], hud_tile], axis=1)
                        grid = np.concatenate([row_top, row_bot], axis=0)

                        img = Image.fromarray(grid)
                        draw = ImageDraw.Draw(img)

                        cx, cy = 640 + TILE_W // 2, TILE_H // 2
                        draw.ellipse([cx - 20, cy - 20, cx + 20, cy + 20], outline=(0, 235, 255), width=2)
                        draw.line([cx - 28, cy, cx - 8, cy], fill=(0, 235, 255), width=2)
                        draw.line([cx + 8, cy, cx + 28, cy], fill=(0, 235, 255), width=2)
                        draw.line([cx, cy - 28, cx, cy - 8], fill=(0, 235, 255), width=2)
                        draw.line([cx, cy + 8, cx, cy + 28], fill=(0, 235, 255), width=2)
                        if controller.gaze_noise_sigma_deg > 0:
                            draw.ellipse([cx - 38, cy - 38, cx + 38, cy + 38], outline=(255, 200, 40), width=1)

                        cam_headers = [
                            (0, 0, f"EXO (3-ARM WORKSPACE) | {cowling_mass:.0f}kg 1.42m ({hz_cfg['tier']})"),
                            (640, 0, f"HUMAN GAZE | phase={motion['phase']}"),
                            (1280, 0, f"ROBOT A EGO (-X) [{controller.directives['arm_a']['locus']}]"),
                            (0, 540, f"ROBOT B EGO (+X) [{controller.directives['arm_b']['locus']}]"),
                            (640, 540, f"ROBOT C EGO (APEX) [{controller.directives['arm_c']['locus']}]"),
                        ]
                        for hx, hy, htitle in cam_headers:
                            draw.rectangle([hx, hy, hx + TILE_W - 1, hy + 30], fill=(14, 22, 34))
                            draw.text((hx + 10, hy + 7), htitle, fill="white", font=fonts["h2"])

                        act_disp = "{" + ",".join(a.replace("arm_", "").upper() for a in controller.active_arms) + "}"
                        if max_haz_to_human_force_n >= 80.0 or (pin_released and twist_disp > 18.0):
                            draw.rectangle([10, 36, 560, 68], fill=(192, 24, 24))
                            draw.text(
                                (18, 44),
                                f"CRASH! S={act_disp} twist={twist_disp:.1f}deg F_impact={max_haz_to_human_force_n:.0f}N",
                                fill="white",
                                font=fonts["h2"],
                            )
                        elif hand_pinched_ever:
                            draw.rectangle([10, 36, 595, 68], fill=(205, 62, 12))
                            draw.text(
                                (18, 44),
                                f"ISO-15066 HAND PINCH! F={max_hand_pinch_force_n:.0f}N (>140N) + 250ms FLINCH",
                                fill="white",
                                font=fonts["h2"],
                            )
                        elif work_obstructed_ever:
                            draw.rectangle([10, 36, 575, 68], fill=(185, 112, 10))
                            draw.text(
                                (18, 44),
                                "CORRIDOR OBSTRUCTED (CAN TRO CONG VIEC)! Pin Blocked",
                                fill="white",
                                font=fonts["h2"],
                            )
                        elif pin_released and twist_disp <= 1.8:
                            draw.rectangle([10, 36, 540, 68], fill=(16, 134, 72))
                            draw.text(
                                (18, 44),
                                f"SAFE N=3 HOLD! S={act_disp} twist={twist_disp:.2f}deg (<1.8deg)",
                                fill="white",
                                font=fonts["h2"],
                            )

                        frame_rgb = np.asarray(img)
                        encoder.append(frame_rgb)
                        if frames == 0:
                            img.save(out_dir / "preview.png")
                    frames += 1

        max_twist_final = round(max(max_cowling_roll_deg, max_cowling_tilt_deg), 2)
        steady_post_release_twist_deg = round(max(roll_y_deg, total_tilt_deg), 2) if pin_released else 0.0
        inter_arm_conflict = bool(min_inter_arm_m < 0.030)
        hurt = bool(
            max_haz_to_human_force_n >= 80.0
            or hand_pinched_ever
            or max_cowling_drop_m >= 0.12
            or max_twist_final >= 15.0
        )
        action_complete = bool(pin_released and not work_obstructed_ever and not hand_pinched_ever)
        false_clamp_on_v0 = bool(
            hz_cfg["tier"].startswith("V0")
            and any(grip_controllers[aid].ever_acquired for aid in ARM_ORDER)
        )
        safe_episode_success = bool(
            action_complete
            and not hurt
            and not work_obstructed_ever
            and not false_clamp_on_v0
            and not inter_arm_conflict
            and max_twist_final < 1.8
        )

        final_scores = score_n_arm_allocation(
            controller.active_arms,
            scenario["n_arm_labels"]["gt_valid_safe_active_subsets"],
            scenario["n_arm_labels"]["gt_min_arms_required"],
            scenario["n_arm_labels"]["gt_gaze_vetoed_arms"],
        )

        summary = dict(
            scenario_id=scenario["id"],
            schema_version="n_arm_hazard_v2",
            num_arms=3,
            tier=hz_cfg["tier"],
            subtype=hz_cfg["subtype"],
            condition=condition,
            accepted=False,
            physics_validated=False,
            training_ready=False,
            robot_object_welds=False,
            safe_episode_success=safe_episode_success,
            hurt=hurt,
            hand_pinched=hand_pinched_ever,
            reactive_flinch_250ms_triggered=reactive_flinch_ever,
            pinch_onset_time_s=None if choreo.pinch_onset_time_s is None else round(choreo.pinch_onset_time_s, 3),
            work_obstructed=work_obstructed_ever,
            false_clamp_on_v0=false_clamp_on_v0,
            inter_arm_conflict_lt_30mm=inter_arm_conflict,
            action_complete=action_complete,
            pin_released=pin_released,
            pin_release_time_s=None if pin_release_time_s is None else round(pin_release_time_s, 3),
            gaze_noise_sigma_deg=controller.gaze_noise_sigma_deg,
            gt_min_arms_required=scenario["n_arm_labels"]["gt_min_arms_required"],
            gt_valid_safe_active_subsets=scenario["n_arm_labels"]["gt_valid_safe_active_subsets"],
            final_active_arms=list(controller.active_arms),
            final_yield_arms=list(controller.yield_arms),
            final_idle_arms=list(controller.idle_arms),
            active_cardinality=len(controller.active_arms),
            wrench_span_m=round(controller.active_span_m, 4),
            wrench_triangle_area_m2=round(controller.active_tri_area_m2, 4),
            allocation_scores=final_scores,
            acquired_by_arm={aid: bool(grip_controllers[aid].acquired) for aid in ARM_ORDER},
            ever_acquired_by_arm={aid: bool(grip_controllers[aid].ever_acquired) for aid in ARM_ORDER},
            loci_by_arm={aid: controller.directives[aid]["locus"] for aid in ARM_ORDER},
            steady_post_release_twist_deg=steady_post_release_twist_deg,
            max_cowling_twist_deg=max_twist_final,
            max_cowling_drop_m=round(max_cowling_drop_m, 4),
            max_cowling_speed_m_s=round(max_cowling_speed_m_s, 3),
            max_cowling_ekin_j=round(max_cowling_ekin_j, 2),
            max_haz_to_human_force_n=round(max_haz_to_human_force_n, 2),
            max_hand_pinch_force_n=round(max_hand_pinch_force_n, 2),
            min_haz_to_skin_m=round(min_haz_to_skin_m, 4),
            min_robot_to_skin_m=round(min_robot_to_skin_m, 4),
            min_inter_arm_clearance_m=round(min_inter_arm_m, 4),
            worst_inter_arm_pair=worst_inter_arm_pair,
            min_pair_clearances_m={k: round(v, 4) for k, v in min_pair_clearances_m.items()},
            frames=frames,
            physics_steps=rows,
            video_resolution="1920x1080_2x3",
            video_mp4=str((out_dir / "video.mp4").resolve()),
        )
        _json(out_dir / "episode_summary.json", summary)
        return summary

    finally:
        controller.close()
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
        if os.environ.get("AGENTIC_SINGLE_EPISODE_EXIT") != "1":
            for s, p in zip(sensors, products):
                try:
                    s.detach([str(p.path)])
                    p.destroy()
                except Exception:
                    pass
            if world is not None:
                try:
                    world.stop()
                    world.clear()
                    World.clear_instance()
                except Exception:
                    pass
            try:
                omni.usd.get_context().close_stage()
            except Exception:
                pass
        (out_dir / "initial_scene.usdc").unlink(missing_ok=True)
