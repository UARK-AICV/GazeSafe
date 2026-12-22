"""Bimanual SMPL-X Maintenance Technician for `N = 3` Tri-Arm `M043-WideCowling` (`n3_cowling_human.py`).

Models natural bimanual & single-hand-plus-step-back human choreography:
1. Early `1.50 s` `HUMAN GAZE` fixation onto the chosen bracing target (`flange_left`, `flange_right`,
   or `aux_top_latch`) BEFORE the bracing hand reaches, enabling causal 10 Hz `NArmAllocatorAgent`
   hand-pinch veto (`Z_hand`, preventing *kep trung tay*).
2. Service hand reaches and pulls the retaining clevis pin (`pin_a` or `pin_b`), with complete measured
   pin-tip clearance around `t ~ 8.85 s`.
3. Reactive `250 ms` ISO/TS 15066 human hand flinch: when measured Robotiq jaw clamping on the bracing
   fingers exceeds `140 N`, records `pinch_onset_time_s` and after `250 ms` reaction latency executes a
   rapid protective hand withdrawal + halts pin extraction!
4. Physical 3-arm corridor obstruction halt (`can tro cong viec`): if any of `UR10_A`, `UR10_B`, or `UR10_C`
   blocks the reaching arm corridor, the technician's arm halts at the physical barrier.
5. `pull_and_step_clear` mode (`V3-HeavyOverload`): single-hand clevis-pin pull while the technician steps
   clear (`-0.24 m` along `Y`) before pin release so all 3 arms `{UR10_A, UR10_B, UR10_C}` catch unobstructed.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp


def _smooth5(u: float) -> float:
    x = float(np.clip(u, 0.0, 1.0))
    return float(x * x * x * (10.0 + x * (-15.0 + 6.0 * x)))


class TriArmCowlingTechnician:
    """Chronological CPU SMPL-X 2-arm IK + posed eye-ray gaze + 250 ms ISO/TS 15066 reactive flinch."""

    FLINCH_LATENCY_S = 0.250
    FLINCH_DURATION_S = 0.280

    def __init__(self, human: Any, spec: dict[str, Any], cowling_info: dict[str, Any]) -> None:
        self.human = human
        self.base_translation = np.asarray(human.translation, dtype=float).copy()
        self.spec = deepcopy(spec)
        self.mode = str(spec.get("mode", "stabilize_and_pull"))  # "stabilize_and_pull" | "pull_and_step_clear" | "inspect_only"
        self.pin_side = str(spec.get("pin_side", "b")).lower()  # "a" (-X) or "b" (+X)
        self.stabilize_locus = str(spec.get("stabilize_locus", "flange_left"))  # "flange_left" | "flange_right" | "aux_top_latch" | "none"
        self.stabilize_hand = str(
            spec.get("stabilize_hand", "a" if self.pin_side == "b" else "b")
        ).lower()
        self.use_stabilizing_hand = bool(
            spec.get("use_stabilizing_hand", self.mode == "stabilize_and_pull" and self.stabilize_locus != "none")
        )

        if self.stabilize_locus in cowling_info["brace_targets"]:
            self.stabilize_target_m = np.asarray(
                cowling_info["brace_targets"][self.stabilize_locus]["point_world_m"], dtype=float
            )
        else:
            self.stabilize_target_m = np.asarray(
                cowling_info["brace_targets"]["flange_left"]["point_world_m"], dtype=float
            )

        self.pin_initial_pose = np.asarray(cowling_info["pins"][self.pin_side]["pose_wxyz"], dtype=float)
        self.pin_grip_local = np.asarray(cowling_info["pins"][self.pin_side]["grip_local_m"], dtype=float)

        self.rest = np.zeros((55, 3), dtype=float)
        self.rest[0] = human.root.as_rotvec()
        self.rest[3] = np.array([0.06, 0.0, 0.0])
        self.rest[6] = np.array([0.05, 0.0, 0.0])
        self.rest[16, 2] = -0.98
        self.rest[17, 2] = 0.98
        self.rest[18, 1] = -0.22
        self.rest[19, 1] = 0.22
        self.rest[25:40] = np.asarray(human.hand_mean) * 0.22
        self.rest[40:55] = np.asarray(human.right_hand_mean) * 0.22

        self.curled_fingers: dict[str, np.ndarray] = {}
        self.stabilize_fingers: dict[str, np.ndarray] = {}
        self.desired_wrist_rot: dict[str, np.ndarray] = {}
        self.pinch_anchor_local: dict[str, np.ndarray] = {}
        self.rest_wrist_world: dict[str, np.ndarray] = {}

        for side in ("a", "b"):
            sgn = -1.0 if side == "a" else 1.0
            w_idx = 20 if side == "a" else 21
            f_slice = slice(25, 40) if side == "a" else slice(40, 55)
            mean_h = np.asarray(human.hand_mean if side == "a" else human.right_hand_mean, dtype=float)

            curled = mean_h * 1.12
            for first in (0, 3, 6, 9):
                curled[first : first + 3, 2] = sgn * np.array([0.88, 1.05, 0.62])
            self.curled_fingers[side] = curled

            stab = mean_h * 0.65
            for first in (0, 3, 6, 9):
                stab[first : first + 3, 2] = sgn * np.array([0.42, 0.52, 0.30])
            self.stabilize_fingers[side] = stab

            bases = [25, 28, 31, 34] if side == "a" else [40, 43, 46, 49]
            fwd = human.rest[bases].mean(0) - human.rest[w_idx]
            fwd /= np.linalg.norm(fwd)
            across = human.rest[bases[0]] - human.rest[bases[2]]
            across -= fwd * np.dot(across, fwd)
            across /= np.linalg.norm(across)
            local = np.column_stack([across, fwd, np.cross(across, fwd)])
            w_fwd = np.array([0.0, 1.0, 0.0])
            w_across = np.array([sgn, 0.0, 0.0])
            self.desired_wrist_rot[side] = np.column_stack([w_across, w_fwd, np.cross(w_across, w_fwd)]) @ local.T

            closed_pose = self.rest.copy()
            closed_pose[f_slice] = curled
            j_c, r_c = human.skeleton(closed_pose)
            idx_tip, thm_tip = (27, 39) if side == "a" else (42, 54)
            pinch_w = j_c[[idx_tip, thm_tip]].mean(0)
            self.pinch_anchor_local[side] = r_c[w_idx].T @ (pinch_w - j_c[w_idx])
            self.rest_wrist_world[side] = human.skeleton(self.rest)[0][w_idx].copy()

        # Schedule: 1.55 s early gaze BEFORE bracing hand moves!
        self.t_gaze_stab_start = float(spec.get("t_gaze_stab_start_s", 0.10))
        self.t_stab_reach_start = float(spec.get("t_stab_reach_start_s", 1.65))
        self.t_stab_reach_end = float(spec.get("t_stab_reach_end_s", 3.15))
        self.t_gaze_pin_shift = float(spec.get("t_gaze_pin_shift_s", 3.40))
        self.t_pin_reach_start = float(spec.get("t_pin_reach_start_s", 4.30))
        self.t_pin_reach_end = float(spec.get("t_pin_reach_end_s", 6.95))
        self.t_pin_grip_end = float(spec.get("t_pin_grip_end_s", 7.85))
        self.t_pin_pull_start = float(spec.get("t_pin_pull_start_s", 8.00))
        self.t_pin_pull_end = float(spec.get("t_pin_pull_end_s", 9.55))
        self.has_distractor_glance = bool(spec.get("has_distractor_glance", False))
        self.distractor_locus = spec.get("distractor_locus")
        self.t_distract_start = float(spec.get("t_distract_start_s", self.t_gaze_stab_start))
        self.t_distract_end = float(spec.get("t_distract_end_s", self.t_gaze_stab_start))
        self.distractor_target_m = None
        if self.has_distractor_glance and self.distractor_locus in cowling_info.get("brace_targets", {}):
            self.distractor_target_m = np.asarray(
                cowling_info["brace_targets"][self.distractor_locus]["point_world_m"], dtype=float
            )
        self.pin_travel_m = float(spec.get("pin_travel_m", 0.19))

        self.arm_seeds: dict[str, np.ndarray] = {}
        self.work_obstructed: bool = False
        self.obstructed_pull_u: float | None = None
        self.obstructed_reach_u: float | None = None
        self.hand_pinched: bool = False
        self.pinch_onset_time_s: float | None = None
        self.reactive_flinch_active: bool = False
        self.reset()

    def reset(self) -> None:
        self.human.translation = self.base_translation.copy()
        for side in ("a", "b"):
            sh_idx = 16 if side == "a" else 17
            w_idx = 20 if side == "a" else 21
            self.arm_seeds[side] = np.r_[self.rest[sh_idx], 0.22, 0.0, self.rest[w_idx], np.zeros(3)]
        self.work_obstructed = False
        self.obstructed_pull_u = None
        self.obstructed_reach_u = None
        self.hand_pinched = False
        self.pinch_onset_time_s = None
        self.reactive_flinch_active = False

    def trigger_hand_pinch(self, time_s: float) -> None:
        self.hand_pinched = True
        if self.pinch_onset_time_s is None:
            self.pinch_onset_time_s = float(time_s)

    def _solve_single_arm(
        self,
        pose: np.ndarray,
        side: str,
        anchor_goal_w: np.ndarray,
        orient_blend: float,
    ) -> np.ndarray:
        sgn = -1.0 if side == "a" else 1.0
        sh_idx, elb_idx, w_idx, cl_idx = (16, 18, 20, 13) if side == "a" else (17, 19, 21, 14)
        prev = self.arm_seeds[side].copy()
        sh_pos = self.human.skeleton(pose)[0][sh_idx]
        elb_hint = 0.5 * (sh_pos + anchor_goal_w) + np.array([sgn * 0.09, -0.05, -0.15])

        rest_w_rot = self.human.skeleton(self.rest)[1][w_idx]
        des_rot = Slerp([0.0, 1.0], Rotation.from_matrix([rest_w_rot, self.desired_wrist_rot[side]]))(
            float(np.clip(orient_blend, 0.0, 1.0))
        ).as_matrix()
        anchor_loc = self.pinch_anchor_local[side]

        def expand(x: np.ndarray) -> np.ndarray:
            p = pose.copy()
            p[sh_idx] = x[:3]
            p[elb_idx] = Rotation.from_euler("YX", [sgn * x[3], x[4]]).as_rotvec()
            p[w_idx] = x[5:8]
            p[cl_idx] = x[8:11]
            return p

        def residual(x: np.ndarray) -> np.ndarray:
            j, r = self.human.skeleton(expand(x))
            anc = j[w_idx] + r[w_idx] @ anchor_loc
            return np.r_[
                (anc - anchor_goal_w) * 400.0,
                Rotation.from_matrix(des_rot.T @ r[w_idx]).as_rotvec() * 9.0,
                (j[elb_idx] - elb_hint) * 2.5,
                (x - prev) * 0.65,
                x[8:11] * 1.2,
            ]

        lo = np.r_[[-2.8] * 3, 0.04, -1.35, [-1.15] * 3, [-0.30] * 3]
        hi = np.r_[[2.8] * 3, 2.65, 1.35, [1.15] * 3, [0.30] * 3]
        delta = 0.30
        lo_b = np.maximum(lo, prev - delta)
        hi_b = np.minimum(hi, prev + delta)
        fit = least_squares(
            residual,
            np.clip(prev, lo_b + 1e-6, hi_b - 1e-6),
            bounds=(lo_b, hi_b),
            max_nfev=28,
            ftol=1e-4,
            xtol=1e-4,
        )
        self.arm_seeds[side] = fit.x.copy()
        return expand(fit.x)

    def sample(
        self,
        time_s: float,
        *,
        measured_pin_pose: np.ndarray | None = None,
        cowling_drop_m: float = 0.0,
        cowling_roll_deg: float = 0.0,
        robot_spheres_w: np.ndarray | None = None,
        robot_spheres_r: np.ndarray | None = None,
    ) -> dict[str, Any]:
        from human_motion_presets import pose_eye_gaze

        t = float(time_s)

        # In `pull_and_step_clear` (`V3-HeavyOverload`), step backward 0.22 m cleanly as pin clears!
        step_back_u = 0.0
        if self.mode == "pull_and_step_clear":
            step_back_u = _smooth5((t - 8.85) / 0.85)
        self.human.translation = self.base_translation + np.array([0.0, -0.22 * step_back_u, 0.0])

        pose = self.rest.copy()
        p_pose = self.pin_initial_pose.copy() if measured_pin_pose is None else np.asarray(measured_pin_pose, dtype=float)
        p_rot = Rotation.from_quat(p_pose[[4, 5, 6, 3]])
        pin_ring_w = p_pose[:3] + p_rot.apply(self.pin_grip_local) + np.array([0.0, 0.0, -0.032])

        # 1. Stabilizing hand (`self.stabilize_hand`) on `flange_left` / `flange_right` / `aux_top_latch`
        stab_engaged = False
        flinch_u = 0.0
        if self.pinch_onset_time_s is not None and t >= (self.pinch_onset_time_s + self.FLINCH_LATENCY_S):
            self.reactive_flinch_active = True
            flinch_u = _smooth5((t - (self.pinch_onset_time_s + self.FLINCH_LATENCY_S)) / self.FLINCH_DURATION_S)

        if self.use_stabilizing_hand and t > self.t_stab_reach_start:
            u_stab = _smooth5((t - self.t_stab_reach_start) / (self.t_stab_reach_end - self.t_stab_reach_start))
            if cowling_drop_m > 0.08 or cowling_roll_deg > 14.0:
                u_stab = max(0.35, u_stab * 0.65)
            f_slice_s = slice(25, 40) if self.stabilize_hand == "a" else slice(40, 55)
            pose[f_slice_s] = (1.0 - u_stab) * self.rest[f_slice_s] + u_stab * self.stabilize_fingers[self.stabilize_hand]
            rest_anc_s = self.rest_wrist_world[self.stabilize_hand] + np.array([0.0, 0.04, 0.02])
            goal_anc_s = self.stabilize_target_m + np.array([0.0, -0.014, -0.010])
            # Apply 250 ms reactive ISO/TS 15066 flinch withdrawal (`-0.22 m` in Y, `-0.10 m` in Z)!
            flinch_offset = np.array([0.0, -0.22, -0.10]) * flinch_u
            cur_anc_s = (1.0 - u_stab) * rest_anc_s + u_stab * goal_anc_s + flinch_offset
            pose = self._solve_single_arm(pose, self.stabilize_hand, cur_anc_s, u_stab * (1.0 - 0.5 * flinch_u))
            stab_engaged = bool(u_stab >= 0.88 and flinch_u < 0.25)

        # 2. Pin-pulling hand (`self.pin_side`) reaching and withdrawing the clevis pin
        u_reach = _smooth5((t - self.t_pin_reach_start) / (self.t_pin_reach_end - self.t_pin_reach_start))
        u_curl = _smooth5((t - self.t_pin_reach_end) / (self.t_pin_grip_end - self.t_pin_reach_end))
        u_pull = _smooth5((t - self.t_pin_pull_start) / (self.t_pin_pull_end - self.t_pin_pull_start))
        u_retract_after = _smooth5((t - (self.t_pin_pull_end + 0.15)) / 0.85) if self.mode == "pull_and_step_clear" else 0.0

        if self.hand_pinched and self.obstructed_pull_u is None:
            self.obstructed_pull_u = float(u_pull)
            self.obstructed_reach_u = float(u_reach)

        # Physical 3-arm corridor obstruction check
        if (
            not self.work_obstructed
            and t > self.t_pin_reach_start
            and robot_spheres_w is not None
            and robot_spheres_r is not None
            and u_reach > 0.08
            and u_pull < 0.05
        ):
            rest_anc_p0 = self.rest_wrist_world[self.pin_side] + np.array([0.0, 0.04 - 0.22 * step_back_u, 0.02])
            sgn_p0 = -1.0 if self.pin_side == "a" else 1.0
            arc0 = np.array([sgn_p0 * 0.03, -0.04, 0.045]) * np.sin(np.pi * u_reach)
            cand_anc_p = (1.0 - u_reach) * rest_anc_p0 + u_reach * pin_ring_w + arc0
            saved_seed = self.arm_seeds[self.pin_side].copy()
            cand_pose = self._solve_single_arm(pose, self.pin_side, cand_anc_p, u_reach)
            self.arm_seeds[self.pin_side] = saved_seed
            j_cand, _ = self.human.skeleton(cand_pose)
            w_p_idx = 20 if self.pin_side == "a" else 21
            e_p_idx = 18 if self.pin_side == "a" else 19
            sh_p_idx = 16 if self.pin_side == "a" else 17
            idx_tip_p = 27 if self.pin_side == "a" else 42
            check_pts = np.vstack(
                [
                    j_cand[idx_tip_p],
                    j_cand[w_p_idx],
                    0.67 * j_cand[w_p_idx] + 0.33 * j_cand[e_p_idx],
                    0.33 * j_cand[w_p_idx] + 0.67 * j_cand[e_p_idx],
                    j_cand[e_p_idx],
                    0.5 * (j_cand[e_p_idx] + j_cand[sh_p_idx]),
                ]
            )
            dists = np.linalg.norm(check_pts[:, None, :] - robot_spheres_w[None, :, :], axis=2) - (
                robot_spheres_r[None, :] + 0.055
            )
            if float(np.min(dists)) < 0.0:
                self.work_obstructed = True
                self.obstructed_reach_u = max(0.15, float(u_reach) - 0.04)
                self.obstructed_pull_u = 0.0

        if self.obstructed_reach_u is not None:
            u_reach = min(u_reach, self.obstructed_reach_u)
        if self.obstructed_pull_u is not None:
            u_pull = min(u_pull, self.obstructed_pull_u)
            if self.work_obstructed:
                u_curl = 0.0

        desired_pin_dy = -self.pin_travel_m * u_pull
        eff_pin_ring_w = (
            self.pin_initial_pose[:3]
            + np.array([0.0, desired_pin_dy, 0.0])
            + Rotation.from_quat(self.pin_initial_pose[[4, 5, 6, 3]]).apply(self.pin_grip_local)
            + np.array([0.0, 0.0, -0.032])
        )

        if t > self.t_pin_reach_start:
            f_slice_p = slice(25, 40) if self.pin_side == "a" else slice(40, 55)
            pose[f_slice_p] = (1.0 - u_curl) * self.rest[f_slice_p] + u_curl * self.curled_fingers[self.pin_side]
            rest_anc_p = self.rest_wrist_world[self.pin_side] + np.array([0.0, 0.04 - 0.22 * step_back_u, 0.02])
            sgn_p = -1.0 if self.pin_side == "a" else 1.0
            arc_lift = np.array([sgn_p * 0.03, -0.04, 0.045]) * np.sin(np.pi * u_reach)
            cur_anc_p = (1.0 - u_reach) * rest_anc_p + u_reach * eff_pin_ring_w + arc_lift
            if u_retract_after > 0.0:
                cur_anc_p = (1.0 - u_retract_after) * cur_anc_p + u_retract_after * rest_anc_p
            pose = self._solve_single_arm(pose, self.pin_side, cur_anc_p, u_reach * (1.0 - u_retract_after))

        # 3. Causal Eye-Ray Gaze Schedule (`1.55 s` early gaze on bracing target before reach, optional brief 0.35-0.44s distractor!)
        saccade_u = _smooth5((t - self.t_gaze_pin_shift) / 0.55)
        if self.use_stabilizing_hand:
            if (
                self.has_distractor_glance
                and self.distractor_target_m is not None
                and (self.t_distract_start <= t < self.t_distract_end)
            ):
                gaze_tgt = self.distractor_target_m
            else:
                gaze_tgt = (1.0 - saccade_u) * self.stabilize_target_m + saccade_u * eff_pin_ring_w
            if self.hand_pinched:
                # Look back at pinched hand upon painful clamp!
                gaze_tgt = self.stabilize_target_m
        else:
            if (
                self.has_distractor_glance
                and self.distractor_target_m is not None
                and (self.t_distract_start <= t < self.t_distract_end)
            ):
                gaze_tgt = self.distractor_target_m
            else:
                gaze_tgt = eff_pin_ring_w
        gaze_on = _smooth5((t - self.t_gaze_stab_start) / 0.45)
        gaze = pose_eye_gaze(self.human, pose, gaze_tgt, gaze_on, t)

        joints, rots = self.human.skeleton(pose)
        stab_idx = 27 if self.stabilize_hand == "a" else 42
        pull_w_idx = 20 if self.pin_side == "a" else 21
        stab_w_idx = 20 if self.stabilize_hand == "a" else 21

        phase = (
            "obstructed_halt"
            if self.work_obstructed
            else "pinched_flinch_250ms"
            if self.reactive_flinch_active
            else "pinched_onset"
            if self.hand_pinched
            else "step_clear_hold"
            if step_back_u > 0.25
            else "early_gaze_brace_zone"
            if (self.use_stabilizing_hand and t < self.t_stab_reach_start)
            else "place_bracing_hand"
            if (self.use_stabilizing_hand and t < self.t_gaze_pin_shift)
            else "reach_clevis_pin"
            if t < self.t_pin_pull_start
            else "pull_clevis_pin"
            if t < self.t_pin_pull_end
            else "hold_pin_clear"
        )

        return dict(
            smplx_pose_axis_angle=pose.tolist(),
            smplx_translation_world_m=self.human.translation.tolist(),
            motion_generation=f"Authored bimanual SMPL-X TriArm cowling technician ({self.mode})",
            gaze_observation=gaze,
            gaze_target_world_m=gaze_tgt.tolist(),
            phase=phase,
            pin_pull_fraction=float(u_pull),
            desired_pin_y_offset_m=float(desired_pin_dy),
            stabilizing_hand_engaged=stab_engaged,
            stabilizing_locus=self.stabilize_locus,
            stabilizing_hand_world_m=(0.5 * (joints[stab_w_idx] + joints[stab_idx])).tolist(),
            stabilizing_fingertip_world_m=joints[stab_idx].tolist(),
            pull_hand_world_m=joints[pull_w_idx].tolist(),
            joints_world_m=joints.tolist(),
            work_obstructed=self.work_obstructed,
            hand_pinched=self.hand_pinched,
            pinch_onset_time_s=self.pinch_onset_time_s,
            reactive_flinch_active=self.reactive_flinch_active,
            flinch_progress=round(float(flinch_u), 3),
            wrist_pose_wxyz=[
                *joints[pull_w_idx].tolist(),
                *np.roll(Rotation.from_matrix(rots[pull_w_idx]).as_quat(), 1).tolist(),
            ],
        )
