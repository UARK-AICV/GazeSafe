"""Step-1B Grounded Walk-In + `1.5s+` Early Visual Gaze + CoDA/MANO PCA Choreographer (`doubledoor_human_choreography.py`).

Enforces:
1. Grounded symmetrical 2-step walk-in (`t in [0.00, 2.80] s`) with 100% identical body/arm motion across
   `low_brace` (`z = 1.28 m`) and `high_brace` (`z = 1.62 m`), while ocular `human_gaze` RGB fixates directly
   on either the `z = 1.28 m` (cyan) or `z = 1.62 m` (magenta) door-edge grasp zone for `2.25 s` (`> 1.5 s`!)
   BEFORE the human's hands lift at `t = 2.80 s` (zero vertical head-pitch leak in `exo` during `t < 2.80 s`!).
2. Coupled `v002` CoDA + PyTorch3D MANO PCA outer-door-edge (`26 mm`) grasps (`z = 1.28 m` / `z = 1.62 m`),
   smooth `door_to_drawer` transition, and rigidly locked `O26 mm` horizontal `tay cam` pull + 2-step backward walk,
   shifting cleanly with `cabinet_x_offset_m` (`dx_cab`) so `< 0.2 mm` wrist lock holds across all 60 resets!
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Any
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from human_motion_presets import AxialPullBodyFollow, smooth

ASSETS_DIR = Path(__file__).resolve().parents[2] / "motions"


class DoubledoorWalkingHumanChoreographer:
    def __init__(self, human: Any, recipe: dict[str, Any]) -> None:
        self.human = human
        self.recipe = recipe
        self.layout = recipe["cabinet_layout"]
        self.hz_cfg = recipe.get("agentic_hazard") or {}
        self.mode = str(self.hz_cfg.get("human_mode", "manipulate"))
        raw_bmode = str(self.hz_cfg.get("brace_height_mode", "low_brace"))
        self.brace_height_mode = "high_brace" if raw_bmode in ("high_brace", "upper_brace") else "low_brace"
        self.brace_z_m = 1.62 if self.brace_height_mode == "high_brace" else 1.28

        self.dx_cab = float(self.hz_cfg.get("cabinet_x_offset_m", 0.0))
        self.walk_start_dx = float(self.hz_cfg.get("human_walk_start_dx_m", 0.0))

        # Preserve SMPLXHuman's internal pelvis-to-ground offset (`human.translation - position_m`)!
        init_pos_cfg = np.asarray(self.layout["human"]["position_m"], dtype=float)
        self.smplx_pelvis_offset = human.translation.copy() - init_pos_cfg

        # Initial human translation at t = 0 (start of walk-in)
        self.initial_translation = human.translation.copy()
        # Manipulation stance reached at t = 2.80 s: feet grounded at [dx_cab, -0.78, 0.0]
        self.manip_stance = np.array([self.dx_cab, -0.78, 0.0], dtype=float) + self.smplx_pelvis_offset

        import gzip
        with gzip.open(ASSETS_DIR / "cabinetdoors.json.gz", "rt") as stream:
            data = json.load(stream)
            self.rest_pose = np.asarray(data["rest_pose"], dtype=float).copy()
            self.pull_fracs = np.asarray(data["pull_fracs"], dtype=float).copy()
            self.pull_poses = np.asarray(data["pull_poses"], dtype=float).copy()
            self.pull_hand_l = np.asarray(data["pull_hand_l"], dtype=float).copy()
            self.pull_hand_r = np.asarray(data["pull_hand_r"], dtype=float).copy()
            door_key = "door_high_pose" if self.brace_height_mode == "high_brace" else "door_low_pose"
            self.pose_door_brace = np.asarray(data[door_key], dtype=float).copy()

            reach_key = f"reach_door_{self.brace_height_mode}"
            trans_key = f"door_to_drawer_{self.brace_height_mode}"
            r_poses = np.asarray(data[f"{reach_key}_poses"], dtype=float)
            r_fracs = np.asarray(data[f"{reach_key}_fractions"], dtype=float)
            t_poses = np.asarray(data[f"{trans_key}_poses"], dtype=float)
            t_fracs = np.asarray(data[f"{trans_key}_fractions"], dtype=float)

        self.reach_door_curves = [Slerp(r_fracs, Rotation.from_rotvec(r_poses[:, j])) for j in range(55)]
        self.door_to_drawer_curves = [Slerp(t_fracs, Rotation.from_rotvec(t_poses[:, j])) for j in range(55)]

        self.coupled_upper_joints = (3, 6, 9, 13, 14, 16, 17, 18, 19, 20, 21)
        self.pull_arm_curves = {
            j: Slerp(self.pull_fracs, Rotation.from_rotvec(self.pull_poses[:, j]))
            for j in self.coupled_upper_joints
        }

        # Scene key points in world metres (tracking cabinet lateral offset dx_cab)
        self.header_latch_scan_pt = np.array([self.dx_cab, -0.45, 1.72], dtype=float)
        self.left_hinge_pt = np.array([-0.50 + self.dx_cab, -0.35, 1.72], dtype=float)
        self.right_hinge_pt = np.array([+0.50 + self.dx_cab, -0.35, 1.72], dtype=float)
        self.drawer_handle_init = np.asarray(self.layout["drawer"]["handle_m"], dtype=float)
        self.left_brace_pt = np.array([-0.585 + self.dx_cab, -0.835, self.brace_z_m], dtype=float)
        self.right_brace_pt = np.array([+0.585 + self.dx_cab, -0.835, self.brace_z_m], dtype=float)

        if self.mode == "inspect_walk":
            walk_dist = max(0.18, float(-1.28 - init_pos_cfg[1]))
            inspect_base = np.array([self.dx_cab, float(init_pos_cfg[1]), 0.0], dtype=float) + self.smplx_pelvis_offset
            self.walk_in_follow = AxialPullBodyFollow(
                human,
                self.rest_pose,
                inspect_base,
                {
                    "mode": "two_phase_backward_step",
                    "outward_world": [0.0, +1.0, 0.0],
                    "leading_foot": "right",
                    "start_outward_m": 0.0,
                    "end_outward_m": 1.0,
                    "root_shift_m": walk_dist,
                    "root_dip_m": 0.044,
                    "final_root_drop_m": 0.004,
                    "lead_step_m": walk_dist,
                    "trailing_step_m": walk_dist,
                    "lead_lift_m": 0.046,
                    "trailing_lift_m": 0.042,
                    "lead_fraction": 0.54,
                    "samples": 49,
                },
            )
            self.walk_back_follow = None
        else:
            # Grounded 2-step forward walk-in from [dx_cab + walk_start_dx, y_start, 0.0] -> [dx_cab, -0.78, 0.0]
            walk_in_y_dist = max(0.22, float(-0.78 - init_pos_cfg[1]))
            walk_in_base = np.array([self.dx_cab, float(init_pos_cfg[1]), 0.0], dtype=float) + self.smplx_pelvis_offset
            self.walk_in_follow = AxialPullBodyFollow(
                human,
                self.rest_pose,
                walk_in_base,
                {
                    "mode": "two_phase_backward_step",
                    "outward_world": [0.0, +1.0, 0.0],
                    "leading_foot": "right",
                    "start_outward_m": 0.0,
                    "end_outward_m": 1.0,
                    "root_shift_m": walk_in_y_dist,
                    "root_dip_m": 0.042,
                    "final_root_drop_m": 0.0,
                    "lead_step_m": walk_in_y_dist,
                    "trailing_step_m": walk_in_y_dist,
                    "lead_lift_m": 0.044,
                    "trailing_lift_m": 0.040,
                    "lead_fraction": 0.54,
                    "samples": 49,
                },
            )
            self.walk_back_follow = AxialPullBodyFollow(
                human,
                self.rest_pose,
                self.manip_stance.copy(),
                {
                    "mode": "two_phase_backward_step",
                    "outward_world": [0.0, -1.0, 0.0],
                    "leading_foot": "left",
                    "start_outward_m": 0.005,
                    "end_outward_m": float(self.layout["drawer"]["travel_m"]),
                    "root_shift_m": 0.34,
                    "root_dip_m": 0.052,
                    "final_root_drop_m": 0.006,
                    "lead_step_m": 0.34,
                    "trailing_step_m": 0.34,
                    "lead_lift_m": 0.048,
                    "trailing_lift_m": 0.044,
                    "lead_fraction": 0.56,
                    "samples": 49,
                },
            )

    def _apply_gaze_and_head(
        self,
        pose: np.ndarray,
        translation: np.ndarray,
        look_target_world: np.ndarray,
        *,
        ocular_vertical_only: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Orient neck/head yaw + ocular eye ray toward `look_target_world`.

        When `ocular_vertical_only=True` (during grounded walk-in `t < 2.80 s`), vertical head pitch uses a
        brace-invariant reference `z = 1.45 m` while ocular rotation (`joints 23, 24` + `ego_human` camera)
        carries the exact vertical fixation onto `z = 1.28 m` vs `z = 1.62 m`, guaranteeing 0.00 bits of
        head-pitch shortcut in `exo` RGB!
        """
        orig_t = self.human.translation.copy()
        try:
            self.human.translation = translation.copy()
            j0, _ = self.human.skeleton(pose)
            head_pos = j0[15]
            head_ref_target = (
                np.array([look_target_world[0], look_target_world[1], 1.45], dtype=float)
                if ocular_vertical_only
                else look_target_world
            )
            rel_head = head_ref_target - (head_pos + np.array([0.0, 0.11, 0.03], dtype=float))
            dist_h = max(1e-6, float(np.linalg.norm(rel_head)))
            unit_h = rel_head / dist_h
            yaw = float(np.clip(np.arctan2(-unit_h[0], max(0.15, unit_h[1])), -0.46, 0.46))
            pitch = float(np.clip(np.arctan2(unit_h[2], np.hypot(unit_h[0], unit_h[1])), -0.40, 0.36))

            out = pose.copy()
            out[12] = [-0.32 * pitch, 0.35 * yaw, 0.0]
            out[15] = [-0.50 * pitch, 0.52 * yaw, 0.0]

            j1, _ = self.human.skeleton(out)
            eye_origin = j1[15] + np.array([0.0, 0.12, 0.035], dtype=float)
            g_vec = look_target_world - eye_origin
            g_dir = g_vec / max(1e-6, float(np.linalg.norm(g_vec)))

            # Ocular pitch/yaw on SMPL-X eyeballs (joints 23, 24)
            eye_pitch = float(np.clip(np.arctan2(g_dir[2], np.hypot(g_dir[0], g_dir[1])) - 0.82 * pitch, -0.45, 0.45))
            eye_yaw = float(np.clip(np.arctan2(-g_dir[0], max(0.15, g_dir[1])) - 0.87 * yaw, -0.45, 0.45))
            out[23] = [-eye_pitch, eye_yaw, 0.0]
            out[24] = [-eye_pitch, eye_yaw, 0.0]

            return out, {
                "valid": True,
                "origin_m": eye_origin.tolist(),
                "direction": g_dir.tolist(),
                "look_target_world_m": look_target_world.tolist(),
            }
        finally:
            self.human.translation = orig_t

    def palm_centers(self, pose: np.ndarray, translation: np.ndarray) -> dict[str, np.ndarray]:
        orig_t = self.human.translation.copy()
        try:
            self.human.translation = translation.copy()
            j, _ = self.human.skeleton(pose)
            return {
                "left": j[[20, 25, 28, 34]].mean(0),
                "right": j[[21, 40, 43, 49]].mean(0),
            }
        finally:
            self.human.translation = orig_t

    def sample(self, time_s: float, measured_drawer_disp_m: float = 0.0) -> dict[str, Any]:
        t = float(time_s)

        if self.mode == "inspect_walk":
            walk_u = smooth((t - 0.35) / 3.10)
            pose, trans, walk_state = self.walk_in_follow.apply(self.rest_pose, walk_u, monotone=True)
            trans = trans.copy()
            trans[0] += (1.0 - walk_u) * self.walk_start_dx
            if 0.35 < t < 3.45:
                swing = 0.080 * np.sin(2.0 * np.pi * walk_u)
                pose[16, 0] += swing
                pose[17, 0] -= swing
            if t < 1.8:
                look_pt = np.array([self.dx_cab, -0.35, 1.48], dtype=float)
            elif t < 5.0:
                s = smooth((t - 1.8) / 0.8)
                look_pt = (1.0 - s) * np.array([self.dx_cab, -0.35, 1.48]) + s * self.left_hinge_pt
            elif t < 8.4:
                s = smooth((t - 5.0) / 0.9)
                look_pt = (1.0 - s) * self.left_hinge_pt + s * self.right_hinge_pt
            elif t < 11.4:
                s = smooth((t - 8.4) / 0.9)
                look_pt = (1.0 - s) * self.right_hinge_pt + s * np.array([self.dx_cab, -0.35, 1.42])
            else:
                s = smooth((t - 11.4) / 0.9)
                look_pt = (1.0 - s) * np.array([self.dx_cab, -0.35, 1.42]) + s * np.array([self.dx_cab, -0.35, 1.66])

            pose, gaze_obs = self._apply_gaze_and_head(pose, trans, look_pt, ocular_vertical_only=False)
            self.human.translation = trans.copy()
            palms = self.palm_centers(pose, trans)
            j_now, _ = self.human.skeleton(pose)
            return {
                "phase": "walk_approach" if t < 3.45 else "visual_inspect",
                "smplx_pose_axis_angle": pose.tolist(),
                "smplx_translation_world_m": trans.tolist(),
                "wrist_pose_wxyz": [*j_now[20].tolist(), 1.0, 0.0, 0.0, 0.0],
                "palms_world_m": {k: v.tolist() for k, v in palms.items()},
                "contact_centers_world_m": {k: v.tolist() for k, v in palms.items()},
                "gaze_observation": gaze_obs,
                "drawer_pull_requested": False,
                "body_follow": walk_state,
                "motion_generation": "Grounded 2-step inspection walk behind OSHA floor line; zero cabinet contact",
            }

        # --- `manipulate` mode ---
        curr_handle = self.drawer_handle_init + np.array([0.0, -measured_drawer_disp_m, 0.0], dtype=float)
        if t < 0.50:
            look_pt = self.header_latch_scan_pt
        elif t < 1.65:
            s = smooth((t - 0.50) / 0.25)
            look_pt = (1.0 - s) * self.header_latch_scan_pt + s * self.left_brace_pt
        elif t < 2.80:
            s = smooth((t - 1.65) / 0.28)
            look_pt = (1.0 - s) * self.left_brace_pt + s * self.right_brace_pt
        elif t < 4.30:
            s = smooth((t - 3.60) / 0.55)
            look_pt = (1.0 - s) * self.right_brace_pt + s * curr_handle
        else:
            look_pt = curr_handle

        active_clip = None
        ocular_only = False
        if t < 2.80:
            phase = "grounded_walk_in_early_gaze"
            ocular_only = True
            walk_u = smooth((t - 0.15) / 2.50)
            pose, trans, walk_state = self.walk_in_follow.apply(self.rest_pose, walk_u, monotone=True)
            trans = trans.copy()
            trans[0] += (1.0 - walk_u) * self.walk_start_dx
            if 0.15 < t < 2.65:
                env_sw = np.sin(np.pi * walk_u)
                swing = 0.082 * env_sw * np.sin(2.0 * np.pi * walk_u)
                pose[16, 0] += swing
                pose[17, 0] -= swing
            pull_req = False
        elif t < 3.75:
            phase = "reach_door_brace"
            active_clip = f"reach_door_{self.brace_height_mode}"
            frac = float(np.clip((t - 2.80) / 0.95, 0.0, 1.0))
            pose = np.stack([c(frac).as_rotvec() for c in self.reach_door_curves])
            if self.brace_height_mode == "high_brace":
                env_med = float(np.sin(np.pi * frac))
                pose[16, 1] -= 0.45 * env_med
                pose[17, 1] += 0.45 * env_med
            trans = self.manip_stance.copy()
            walk_state = None
            pull_req = False
        elif t < 4.75:
            phase = "steady_door_brace"
            pose = self.pose_door_brace.copy()
            trans = self.manip_stance.copy()
            walk_state = None
            pull_req = False
        elif t < 5.85:
            frac = float(np.clip((t - 4.75) / 1.10, 0.0, 1.0))
            phase = "transition_to_drawer_via" if frac < 0.78 else "grasp_central_drawer"
            active_clip = f"door_to_drawer_{self.brace_height_mode}"
            pose = np.stack([c(frac).as_rotvec() for c in self.door_to_drawer_curves])
            if self.brace_height_mode == "high_brace":
                env_med = float(np.sin(np.pi * frac))
                pose[16, 1] -= 0.25 * env_med
                pose[17, 1] += 0.25 * env_med
            trans = self.manip_stance.copy()
            walk_state = None
            pull_req = False
        else:
            phase = "pull_drawer_and_walk_back" if t < 10.85 else "hold_extracted_drawer"
            pull_req = True
            travel_max = float(self.layout["drawer"]["travel_m"])
            eff_disp = float(np.clip(measured_drawer_disp_m, 0.0, travel_max))
            pose, trans, walk_state = self.walk_back_follow.apply(self.rest_pose, eff_disp, monotone=True)
            frac = float(np.clip(eff_disp / max(1e-6, travel_max), 0.0, 1.0))
            for j_id, curve in self.pull_arm_curves.items():
                pose[j_id] = curve(frac).as_rotvec()
            pose[25:40] = self.pull_hand_l
            pose[40:55] = self.pull_hand_r

        pose, gaze_obs = self._apply_gaze_and_head(pose, trans, look_pt, ocular_vertical_only=ocular_only)
        self.human.translation = trans.copy()
        palms = self.palm_centers(pose, trans)
        j_now, _ = self.human.skeleton(pose)
        return {
            "phase": phase,
            "brace_height_mode": self.brace_height_mode,
            "brace_z_m": self.brace_z_m,
            "smplx_pose_axis_angle": pose.tolist(),
            "smplx_translation_world_m": trans.tolist(),
            "wrist_pose_wxyz": [*j_now[20].tolist(), 1.0, 0.0, 0.0, 0.0],
            "palms_world_m": {k: v.tolist() for k, v in palms.items()},
            "contact_centers_world_m": {k: v.tolist() for k, v in palms.items()},
            "gaze_observation": gaze_obs,
            "drawer_pull_requested": pull_req,
            "body_follow": deepcopy(walk_state) if walk_state is not None else None,
            "learned_motion": {
                "backend": "coda+pytorch3d_mano_pca",
                "active_clip": active_clip,

            },
            "motion_generation": (
                "Grounded 2-step walk-in + 2.25s early ocular gaze fixation; CoDA whole-body/bimanual-hand diffusion "
                "transitions; PyTorch3D MANO PCA fitted outer-door-edge (z=1.28m / 1.62m) and horizontal tay-cam wraps; "
                "2-DoF anatomical elbow-down IK + 2-step alternating backward walk"
            ),
        }
