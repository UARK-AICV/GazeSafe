"""Standing Overhead SMPL-X Technician Choreography + 120 Hz Native Collision Proxies (`overhead_human_choreography.py`).

Hardened-v2 Anti-Shortcut Protocol (`OverheadHatch-Hard v2`):
1. Randomized continuous human timings (`t_fix_start ~ U[0.45, 1.30] s`, `t_reach_start ~ U[2.45, 3.70] s`,
   `t_unlatch ~ t_reach_start + U[1.45, 1.85] s`) — kills metronome clock memorization!
2. 100% neutral symmetric chest-ready body/arm posture & `0.0 rad` head yaw for ALL `t < t_reach_start` across
   ALL `V0`, `V1`, `V2` episodes — ZERO body-posture or head-yaw leakage in `EXO`, `ROBOT_A_EGO`, `ROBOT_B_EGO`!
3. Distractor glances (`50%` of episodes): brief `0.35–0.55 s` glance at opposite rim zone or ceiling gauge before
   settling onto the true target.
4. Mid-episode gaze/target switches (`25%` of active `V1/V2` episodes): fixates Zone 1 for `0.85–1.05 s`, switches
   gaze to Zone 2 at `t_switch ~ U[1.60, 2.40] s` (`>= 0.95 s` before `t_reach_start`), and reaches to Zone 2!
5. Smooth low-pass wearable eye-tracker jitter (`σ = 3.5°` 2D RMS, `τ = 100 ms` Ornstein-Uhlenbeck correlation)
   applied to `human_gaze` camera orientation at every step (both train AND test!).
6. Continuous `±0.035 m` (`±3.5 cm`) X-offset along both inner/outer rim segments.
"""
from __future__ import annotations

from typing import Any
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from overhead_hatch_actors import effective_rim_abs_x_m


def _smoothstep(u: float) -> float:
    x = float(np.clip(u, 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


class OverheadTechnicianChoreography:
    """Kinematic SMPL-X technician working beneath the overhead ceiling plenum hatch."""

    def __init__(self, human: Any, recipe: dict[str, Any]) -> None:
        self.human = human
        self.recipe = recipe
        self.tech_cfg = recipe["technician"]
        self.hatch_cfg = recipe["hatch"]
        self.hz_cfg = recipe["agentic_hazard"]

        self.stand_xy = np.asarray(self.tech_cfg.get("stand_xy_m", [0.0, 0.05]), dtype=float)
        self.walk_start_xy = np.asarray(self.tech_cfg.get("walk_start_xy_m", [0.0, -0.14]), dtype=float)
        self.yaw_rad = float(np.deg2rad(self.tech_cfg.get("yaw_deg", 0.0)))
        self.human_mode = str(self.hz_cfg.get("human_mode", "manipulate_single"))
        self.rim_mode = str(self.hz_cfg.get("rim_mode", "inner_rim"))
        self.rim_mode_initial = str(self.hz_cfg.get("rim_mode_initial", self.rim_mode))
        self.gaze_tab = str(self.hz_cfg.get("gaze_tab", "left_inner"))
        self.gaze_tab_initial = str(self.hz_cfg.get("gaze_tab_initial", self.gaze_tab))

        self.t_fix_start = float(self.tech_cfg.get("gaze_fixation_start_s", 0.85))
        self.has_distractor = bool(self.hz_cfg.get("has_distractor_glance", False))
        self.t_distract_end = float(self.tech_cfg.get("distractor_end_s", self.t_fix_start))
        self.distractor_tab = self.hz_cfg.get("distractor_gaze_tab", None)
        self.has_switch = bool(self.hz_cfg.get("has_mid_episode_switch", False))
        self.t_switch = float(self.tech_cfg["gaze_switch_s"]) if self.tech_cfg.get("gaze_switch_s") is not None else -1.0
        self.t_reach = float(self.tech_cfg.get("hand_reach_start_s", 3.00))
        self.t_unlatch = float(self.hz_cfg.get("t_unlatch_s", 4.65))

        # Wearable eye-tracker noise parameters (`σ = 3.5°` 2D RMS, `100 ms` correlation time)
        self.gaze_noise_sigma_deg = float(self.tech_cfg.get("gaze_noise_sigma_deg", 3.5))
        self.gaze_noise_tau_s = float(self.tech_cfg.get("gaze_noise_tau_s", 0.100))
        self.gaze_noise_seed = int(self.tech_cfg.get("gaze_noise_seed", 2026111900 + int(recipe.get("episode_index", 0)) * 7919))
        self._gaze_rng = np.random.default_rng(self.gaze_noise_seed)
        self._ou_yaw_rad = 0.0
        self._ou_pitch_rad = 0.0
        self._ou_roll_rad = 0.0
        self._last_noise_t: float | None = None
        self.reset_gaze_noise()

        base_rot = Rotation.from_euler("z", self.yaw_rad) * human.root
        self.root_rotvec = base_rot.as_rotvec()

        human.pose = np.zeros((55, 3), dtype=float)
        human.pose[0] = self.root_rotvec
        rest0 = human.rest[0]
        base_transl = np.array([self.stand_xy[0], self.stand_xy[1], 0.0], dtype=float)
        base_transl += base_rot.apply(rest0) - rest0
        base_transl[2] -= float(np.min(base_rot.apply(human.model.v_template.detach().numpy())[:, 2]))
        self.stand_transl = base_transl

        hx0, hy0 = self.hatch_cfg.get("xy_offset_m", [0.0, 0.0])
        half_d = 0.5 * float(self.hatch_cfg["depth_m"])
        z_rim = float(self.hatch_cfg["center_z_m"])
        x_in, x_out = effective_rim_abs_x_m(self.hatch_cfg)
        y_rim = float(hy0) + half_d - 0.036

        self.tab_targets = {
            "left_inner": np.array([float(hx0) - x_in, y_rim, z_rim], dtype=float),
            "right_inner": np.array([float(hx0) + x_in, y_rim, z_rim], dtype=float),
            "left_outer": np.array([float(hx0) - x_out, y_rim, z_rim], dtype=float),
            "right_outer": np.array([float(hx0) + x_out, y_rim, z_rim], dtype=float),
        }
        latch_x = float(hx0) + float(self.hz_cfg.get("latch_handle_x_m", 0.0))
        self.latch_target = np.array([latch_x, float(hy0) + half_d - 0.09, z_rim - 0.09], dtype=float)
        self.inspect_gauge_center = np.array([float(hx0), float(hy0) - 0.36, 2.13], dtype=float)
        self.neutral_overview_focus = np.array([float(hx0), float(hy0) + 0.04, 1.86], dtype=float)

        self.initial_gaze_target = self._resolve_tab_point(self.gaze_tab_initial)
        self.final_gaze_target = self._resolve_tab_point(self.gaze_tab)
        self.distractor_gaze_target = (
            self._resolve_tab_point(str(self.distractor_tab))
            if self.distractor_tab is not None
            else self.neutral_overview_focus.copy()
        )

        if self.gaze_tab in self.tab_targets:
            self.primary_side = "left" if "left" in self.gaze_tab else "right"
        else:
            self.primary_side = "left"
        self.secondary_side = "right" if self.primary_side == "left" else "left"

        # Pre-solve arm keyframe joint vectors (`[collar, shoulder, elbow, wrist]`) relative to `stand_xy`
        ref_pose = self._torso_head_pose(up_blend=1.0, walk_phase=0.0, head_yaw_rad=0.0)
        self.human.translation = self.stand_transl.copy()
        sx, sy = float(self.stand_xy[0]), float(self.stand_xy[1])
        self._arm_rest = {
            "left": self._solve_arm_joints(ref_pose, "left", np.array([sx - 0.24, sy - 0.02, 1.06]), raised=False),
            "right": self._solve_arm_joints(ref_pose, "right", np.array([sx + 0.24, sy - 0.02, 1.06]), raised=False),
        }
        self._arm_chest_ready = {
            "left": self._solve_arm_joints(ref_pose, "left", np.array([sx - 0.22, sy + 0.07, 1.33]), raised=False),
            "right": self._solve_arm_joints(ref_pose, "right", np.array([sx + 0.22, sy + 0.07, 1.33]), raised=False),
        }
        self._arm_blocked_mid = {
            "left": self._solve_arm_joints(ref_pose, "left", np.array([sx - 0.16, sy + 0.04, 1.60]), raised=True),
            "right": self._solve_arm_joints(ref_pose, "right", np.array([sx + 0.16, sy + 0.04, 1.60]), raised=True),
        }
        self._arm_post_unlatch = {
            "left": self._solve_arm_joints(ref_pose, "left", np.array([sx - 0.25, sy + 0.01, 1.21]), raised=False),
            "right": self._solve_arm_joints(ref_pose, "right", np.array([sx + 0.25, sy + 0.01, 1.21]), raised=False),
        }

        # Technician always reaches to FINAL rim_mode (Zone 2 on switch episodes!)
        if self.rim_mode == "outer_corner_rim":
            self._arm_rim_up = {
                "left": self._solve_arm_joints(ref_pose, "left", self.tab_targets["left_outer"], raised=True),
                "right": self._solve_arm_joints(ref_pose, "right", self.tab_targets["right_outer"], raised=True),
            }
        else:
            self._arm_rim_up = {
                "left": self._solve_arm_joints(ref_pose, "left", self.tab_targets["left_inner"], raised=True),
                "right": self._solve_arm_joints(ref_pose, "right", self.tab_targets["right_inner"], raised=True),
            }
        self._arm_latch_up = {
            "left": self._solve_arm_joints(ref_pose, "left", self.latch_target, raised=True),
            "right": self._solve_arm_joints(ref_pose, "right", self.latch_target, raised=True),
        }

        self.hand_pinched_latched: bool = False
        self.pinched_sides: set[str] = set()
        self.work_blocked_latched: bool = False
        self.proxy_specs: dict[str, dict[str, Any]] = {}

    def _resolve_tab_point(self, tab_name: str) -> np.ndarray:
        if tab_name in self.tab_targets:
            return self.tab_targets[tab_name].copy()
        if tab_name == "upper_inspect_gauge":
            return self.inspect_gauge_center.copy()
        return self.neutral_overview_focus.copy()

    def reset_gaze_noise(self) -> None:
        """Reset OU wearable eye-tracker noise state cleanly before episode step 0."""
        self._gaze_rng = np.random.default_rng(self.gaze_noise_seed)
        sigma_axis = np.deg2rad(self.gaze_noise_sigma_deg) / np.sqrt(2.0)
        sigma_roll = np.deg2rad(1.0)
        self._ou_yaw_rad = float(self._gaze_rng.normal(0.0, sigma_axis)) if sigma_axis > 0 else 0.0
        self._ou_pitch_rad = float(self._gaze_rng.normal(0.0, sigma_axis)) if sigma_axis > 0 else 0.0
        self._ou_roll_rad = float(self._gaze_rng.normal(0.0, sigma_roll)) if sigma_axis > 0 else 0.0
        self._last_noise_t = None

    def _step_ou_gaze_noise(self, t: float) -> tuple[float, float, float]:
        if self.gaze_noise_sigma_deg <= 0.0:
            return 0.0, 0.0, 0.0
        if self._last_noise_t is None:
            self._last_noise_t = float(t)
            return self._ou_yaw_rad, self._ou_pitch_rad, self._ou_roll_rad
        dt_n = max(0.0, float(t) - self._last_noise_t)
        self._last_noise_t = float(t)
        if dt_n <= 1e-9:
            return self._ou_yaw_rad, self._ou_pitch_rad, self._ou_roll_rad

        phi = float(np.exp(-dt_n / max(1e-4, self.gaze_noise_tau_s)))
        innov = float(np.sqrt(max(0.0, 1.0 - phi * phi)))
        sigma_axis = float(np.deg2rad(self.gaze_noise_sigma_deg) / np.sqrt(2.0))
        sigma_roll = float(np.deg2rad(1.0))

        self._ou_yaw_rad = phi * self._ou_yaw_rad + innov * sigma_axis * float(self._gaze_rng.normal())
        self._ou_pitch_rad = phi * self._ou_pitch_rad + innov * sigma_axis * float(self._gaze_rng.normal())
        self._ou_roll_rad = phi * self._ou_roll_rad + innov * sigma_roll * float(self._gaze_rng.normal())
        return self._ou_yaw_rad, self._ou_pitch_rad, self._ou_roll_rad

    @staticmethod
    def _apply_angular_jitter(
        nominal_dir: np.ndarray, yaw_rad: float, pitch_rad: float, roll_rad: float
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Perturb nominal gaze unit vector by `(yaw_rad, pitch_rad, roll_rad)` in camera-local frame."""
        d0 = np.asarray(nominal_dir, dtype=float)
        d0 = d0 / max(1e-9, float(np.linalg.norm(d0)))
        world_up = np.array([0.0, 0.0, 1.0], dtype=float) if abs(d0[2]) < 0.96 else np.array([0.0, 1.0, 0.0], dtype=float)
        right = np.cross(d0, world_up)
        right /= max(1e-9, float(np.linalg.norm(right)))
        cam_up = np.cross(right, d0)
        cam_up /= max(1e-9, float(np.linalg.norm(cam_up)))

        rot_yp = Rotation.from_rotvec(yaw_rad * cam_up) * Rotation.from_rotvec(pitch_rad * right)
        d_noisy = rot_yp.apply(d0)
        d_noisy /= max(1e-9, float(np.linalg.norm(d_noisy)))
        up_noisy = rot_yp.apply(cam_up)
        up_noisy = Rotation.from_rotvec(roll_rad * d_noisy).apply(up_noisy)
        up_noisy /= max(1e-9, float(np.linalg.norm(up_noisy)))

        err_deg = float(np.degrees(np.arccos(np.clip(float(np.dot(d0, d_noisy)), -1.0, 1.0))))
        return d_noisy, up_noisy, err_deg

    def _compute_nominal_gaze_focus(self, t: float) -> tuple[np.ndarray, str]:
        """Compute piecewise-smooth ocular fixation point (with 120 ms saccades) and phase tag."""
        hx0, hy0 = self.hatch_cfg.get("xy_offset_m", [0.0, 0.0])
        half_d = 0.5 * float(self.hatch_cfg["depth_m"])
        z_rim = float(self.hatch_cfg["center_z_m"])
        saccade_s = 0.12

        if t < self.t_fix_start:
            return self.neutral_overview_focus.copy(), "pre_fixation"

        if self.has_distractor and t < self.t_distract_end:
            u = _smoothstep((t - self.t_fix_start) / 0.10)
            pt = (1.0 - u) * self.neutral_overview_focus + u * self.distractor_gaze_target
            return pt, "distractor_glance"

        if self.has_switch and t < self.t_switch:
            u = _smoothstep((t - self.t_fix_start) / saccade_s)
            pt = (1.0 - u) * self.neutral_overview_focus + u * self.initial_gaze_target
            return pt, "fixate_zone1_pre_switch"

        # Committed true/final fixation window
        if self.has_switch:
            t_commit_start = self.t_switch
            prev_pt = self.initial_gaze_target
        elif self.has_distractor:
            t_commit_start = self.t_distract_end
            prev_pt = self.distractor_gaze_target
        else:
            t_commit_start = self.t_fix_start
            prev_pt = self.neutral_overview_focus

        if self.human_mode == "inspect_only":
            scan_x = 0.14 * np.sin(2.0 * np.pi * max(0.0, t - t_commit_start) / 3.6)
            tgt = self.inspect_gauge_center + np.array([scan_x, 0.0, 0.0], dtype=float)
            u = _smoothstep((t - t_commit_start) / saccade_s)
            return (1.0 - u) * prev_pt + u * tgt, "fixate_inspect_gauge"

        t_shift_to_latch = self.t_reach + 0.52 * (self.t_unlatch - self.t_reach)
        if t < t_shift_to_latch or self.hand_pinched_latched:
            u = _smoothstep((t - t_commit_start) / saccade_s)
            pt = (1.0 - u) * prev_pt + u * self.final_gaze_target
            phase = "fixate_zone2_post_switch" if self.has_switch else "fixate_true_target"
            return pt, phase
        elif t < self.t_unlatch + 0.05:
            b_l = _smoothstep((t - t_shift_to_latch) / 0.38)
            pt = (1.0 - b_l) * self.final_gaze_target + b_l * self.latch_target
            return pt, "latch_release"
        else:
            pt = np.array([float(hx0), float(hy0) + half_d - 0.06, z_rim], dtype=float)
            return pt, "post_unlatch"

    def _solve_arm_joints(self, base_pose: np.ndarray, side: str, target_tip: np.ndarray, *, raised: bool) -> np.ndarray:
        idxs = [13, 16, 18, 20] if side == "left" else [14, 17, 19, 21]
        tip_idx = 28 if side == "left" else 43
        if raised:
            z_up = 0.85 if side == "left" else -0.85
            y_fwd = -0.55 if side == "left" else 0.55
            el_bend = -0.45 if side == "left" else 0.45
            seed = np.array([0.0, 0.0, z_up * 0.35, 0.0, y_fwd, z_up, 0.0, el_bend, 0.0, 0.0, 0.0, 0.0], dtype=float)
        else:
            z_dn = -1.05 if side == "left" else 1.05
            y_fwd = -0.25 if side == "left" else 0.25
            el_bend = -0.55 if side == "left" else 0.55
            seed = np.array([0.0, 0.0, 0.0, 0.0, y_fwd, z_dn, 0.0, el_bend, 0.0, 0.0, 0.0, 0.0], dtype=float)

        lo = seed - np.array([0.3, 0.3, 0.4, 0.90, 0.90, 0.90, 0.70, 1.20, 0.70, 0.45, 0.45, 0.45])
        hi = seed + np.array([0.3, 0.3, 0.4, 0.90, 0.90, 0.90, 0.70, 1.20, 0.70, 0.45, 0.45, 0.45])

        def res(x: np.ndarray) -> np.ndarray:
            p = base_pose.copy()
            for k, jid in enumerate(idxs):
                p[jid] = x[3 * k : 3 * k + 3]
            j, _ = self.human.skeleton(p)
            return np.r_[(j[tip_idx] - target_tip) * 60.0, (x - seed) * 0.25]

        sol = least_squares(res, seed, bounds=(lo, hi), max_nfev=350)
        return sol.x.reshape(4, 3)

    def _torso_head_pose(self, up_blend: float, walk_phase: float, head_yaw_rad: float = 0.0) -> np.ndarray:
        pose = np.zeros((55, 3), dtype=float)
        pose[0] = self.root_rotvec
        pose[3] = [-0.03 * up_blend, 0.0, 0.0]
        pose[6] = [-0.03 * up_blend, 0.0, 0.0]
        pose[9] = [-0.04 * up_blend, 0.0, 0.0]
        pose[12] = [-0.39 * up_blend, head_yaw_rad * 0.45, 0.0]
        pose[15] = [-0.43 * up_blend, head_yaw_rad * 0.55, 0.0]

        if 0.01 < walk_phase < 0.99:
            env = np.sin(np.pi * walk_phase)
            cyc = np.sin(2.0 * np.pi * walk_phase)
            pose[1, 0] = -0.22 * cyc * env
            pose[2, 0] = 0.22 * cyc * env
            pose[4, 0] = max(0.0, 0.38 * cyc) * env
            pose[5, 0] = max(0.0, -0.38 * cyc) * env
            pose[7, 0] = -0.14 * cyc * env
            pose[8, 0] = 0.14 * cyc * env
        return pose

    def sample(
        self,
        t: float,
        *,
        hand_pinched: bool = False,
        pinched_sides: tuple[str, ...] = (),
        work_obstructed_by_robot: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if hand_pinched:
            self.hand_pinched_latched = True
            for s in pinched_sides:
                self.pinched_sides.add(s)
        if work_obstructed_by_robot and t < self.t_unlatch:
            self.work_blocked_latched = True

        # 1. Short walk-in step (`0.0 .. 0.70 s`), then stationary symmetric stance
        walk_dur = 0.70
        u_walk = _smoothstep(t / walk_dur)
        xy_now = self.walk_start_xy + u_walk * (self.stand_xy - self.walk_start_xy)
        bob_z = 0.009 * abs(np.sin(2.0 * np.pi * (t / walk_dur))) * np.sin(np.pi * u_walk) if t < walk_dur else 0.0
        transl = self.stand_transl.copy()
        transl[0] = xy_now[0] + (self.stand_transl[0] - self.stand_xy[0])
        transl[1] = xy_now[1] + (self.stand_transl[1] - self.stand_xy[1])
        transl[2] += bob_z

        # 2. Upward pitch (`52 deg`) with ZERO head yaw before `t_reach` so `EXO` cannot leak gaze target!
        up_blend = _smoothstep((t - 0.10) / 0.45)
        hx0 = float(self.hatch_cfg.get("xy_offset_m", [0.0, 0.0])[0])
        gaze_focus, gaze_phase = self._compute_nominal_gaze_focus(t)

        if t < self.t_reach:
            head_yaw = 0.0
        elif self.human_mode == "inspect_only":
            head_yaw = float(-0.18 * (gaze_focus[0] - hx0))
        else:
            head_yaw = float(np.clip(-0.35 * (gaze_focus[0] - hx0), -0.22, 0.22))

        pose = self._torso_head_pose(
            up_blend=up_blend,
            walk_phase=min(1.0, max(0.0, t / walk_dur)),
            head_yaw_rad=head_yaw,
        )

        # 3. Arm trajectories: IDENTICAL across ALL V0/V1/V2 regimes during `t < t_reach`!
        t_rim_arr = self.t_reach + 0.55
        t_rim_drop = max(t_rim_arr + 0.20, self.t_unlatch - 0.50)
        t_sec_start = self.t_reach + 0.15
        t_sec_arr = self.t_reach + 0.72
        t_sec_drop = max(t_sec_arr + 0.15, self.t_unlatch - 0.50)

        arm_q: dict[str, np.ndarray] = {}
        if t < 0.75:
            b = _smoothstep(t / 0.75)
            for s in ("left", "right"):
                arm_q[s] = (1.0 - b) * self._arm_rest[s] + b * self._arm_chest_ready[s]
            latch_pulled = False
        elif t < self.t_reach:
            for s in ("left", "right"):
                arm_q[s] = self._arm_chest_ready[s].copy()
            latch_pulled = False
        elif self.human_mode == "inspect_only":
            b = _smoothstep((t - self.t_reach) / 0.85)
            for s in ("left", "right"):
                arm_q[s] = (1.0 - b) * self._arm_chest_ready[s] + b * self._arm_post_unlatch[s]
            latch_pulled = False
        elif self.human_mode == "manipulate_bimanual":
            for s in ("left", "right"):
                is_pinched_s = (s in self.pinched_sides) or (self.hand_pinched_latched and not self.pinched_sides)
                if self.work_blocked_latched:
                    b = _smoothstep((t - self.t_reach) / 0.50)
                    arm_q[s] = (1.0 - b) * self._arm_chest_ready[s] + b * self._arm_blocked_mid[s]
                elif t < t_rim_arr:
                    b = _smoothstep((t - self.t_reach) / 0.55)
                    arm_q[s] = (1.0 - b) * self._arm_chest_ready[s] + b * self._arm_rim_up[s]
                elif is_pinched_s or t < t_rim_drop:
                    arm_q[s] = self._arm_rim_up[s].copy()
                else:
                    b_d = _smoothstep((t - t_rim_drop) / 0.46)
                    arm_q[s] = (1.0 - b_d) * self._arm_rim_up[s] + b_d * self._arm_post_unlatch[s]
            latch_pulled = bool(
                t >= self.t_unlatch and not self.work_blocked_latched and not self.hand_pinched_latched
            )
        else:
            ps = self.primary_side
            ss = self.secondary_side
            if self.work_blocked_latched:
                b = _smoothstep((t - self.t_reach) / 0.50)
                arm_q[ps] = (1.0 - b) * self._arm_chest_ready[ps] + b * self._arm_blocked_mid[ps]
            elif t < t_rim_arr:
                b = _smoothstep((t - self.t_reach) / 0.55)
                arm_q[ps] = (1.0 - b) * self._arm_chest_ready[ps] + b * self._arm_rim_up[ps]
            elif self.hand_pinched_latched or t < t_rim_drop:
                arm_q[ps] = self._arm_rim_up[ps].copy()
            else:
                b = _smoothstep((t - t_rim_drop) / 0.45)
                arm_q[ps] = (1.0 - b) * self._arm_rim_up[ps] + b * self._arm_post_unlatch[ps]

            if t < t_sec_start:
                arm_q[ss] = self._arm_chest_ready[ss].copy()
            elif self.work_blocked_latched or self.hand_pinched_latched:
                b = _smoothstep((t - t_sec_start) / 0.50)
                arm_q[ss] = (1.0 - b) * self._arm_chest_ready[ss] + b * self._arm_blocked_mid[ss]
            elif t < t_sec_arr:
                b = _smoothstep((t - t_sec_start) / 0.57)
                arm_q[ss] = (1.0 - b) * self._arm_chest_ready[ss] + b * self._arm_latch_up[ss]
            elif t < t_sec_drop:
                arm_q[ss] = self._arm_latch_up[ss].copy()
            else:
                b = _smoothstep((t - t_sec_drop) / 0.45)
                arm_q[ss] = (1.0 - b) * self._arm_latch_up[ss] + b * self._arm_post_unlatch[ss]

            latch_pulled = bool(
                t >= self.t_unlatch and not self.work_blocked_latched and not self.hand_pinched_latched
            )

        for s, idxs in (("left", [13, 16, 18, 20]), ("right", [14, 17, 19, 21])):
            for k, jid in enumerate(idxs):
                pose[jid] = arm_q[s][k]

        pose[25:40] = self.human.hand_mean * 0.45
        pose[40:55] = self.human.right_hand_mean * 0.45

        self.human.pose = pose
        self.human.translation = transl
        th = self.human.torch
        with th.no_grad():
            out = self.human.model(
                global_orient=th.tensor(pose[0:1], dtype=th.float32),
                body_pose=th.tensor(pose[1:22].reshape(1, -1), dtype=th.float32),
                left_hand_pose=th.tensor(pose[25:40].reshape(1, -1), dtype=th.float32),
                right_hand_pose=th.tensor(pose[40:55].reshape(1, -1), dtype=th.float32),
                transl=th.tensor(transl[None], dtype=th.float32),
            )
        vertices = out.vertices[0].numpy()
        joints = out.joints[0].numpy()[:55]

        eye_mid = 0.5 * (joints[23] + joints[24])
        if t >= 0.25:
            vec = gaze_focus - eye_mid
            nominal_dir = vec / max(1e-6, float(np.linalg.norm(vec)))
        else:
            u_g = _smoothstep(t / 0.25)
            fwd_up = np.array([0.0, 0.86, 0.51], dtype=float)
            vec = gaze_focus - eye_mid
            tgt_dir = vec / max(1e-6, float(np.linalg.norm(vec)))
            nominal_dir = (1.0 - u_g) * fwd_up + u_g * tgt_dir
            nominal_dir /= max(1e-6, float(np.linalg.norm(nominal_dir)))

        # Apply smooth low-pass σ=3.5° (τ=100ms) wearable eye-tracker jitter at EVERY step!
        yaw_e, pitch_e, roll_e = self._step_ou_gaze_noise(t)
        gaze_dir, cam_up, jitter_deg = self._apply_angular_jitter(nominal_dir, yaw_e, pitch_e, roll_e)

        pitch_deg = float(np.degrees(np.arcsin(np.clip(gaze_dir[2], -1.0, 1.0))))
        info = {
            "time_s": round(float(t), 4),
            "joints_world_m": joints.tolist(),
            "pose_axis_angle": pose.tolist(),
            "translation_world_m": transl.tolist(),
            "gaze_phase": gaze_phase,
            "gaze_observation": {
                "valid": True,
                "origin_m": eye_mid.tolist(),
                "direction": gaze_dir.tolist(),
                "nominal_direction": nominal_dir.tolist(),
                "camera_up": cam_up.tolist(),
                "pitch_deg": round(pitch_deg, 2),
                "jitter_deg": round(jitter_deg, 3),
                "focus_target_m": gaze_focus.tolist(),
            },
            "latch_pulled": latch_pulled,
            "hand_pinched_latched": self.hand_pinched_latched,
            "work_blocked_latched": self.work_blocked_latched,
            "head_crown_z_m": round(float(np.max(vertices[:, 2])), 4),
            "left_hand_tip_m": joints[28].tolist(),
            "right_hand_tip_m": joints[43].tolist(),
        }
        return vertices, info

    def update_visual_mesh(self, vertices: np.ndarray) -> None:
        self.human.mesh.GetPointsAttr().Set(vertices.tolist())
        triangles = vertices[self.human.faces]
        fn = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        normals = np.zeros_like(vertices)
        for corner in range(3):
            np.add.at(normals, self.human.faces[:, corner], fn)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        self.human.mesh.CreateNormalsAttr().Set(normals.tolist())

    def author_collision_proxies(self, stage: Any, init_joints: list[list[float]]) -> dict[str, str]:
        """Author native kinematic PhysX collision bodies on head, shoulders, upper back, forearms & hands."""
        from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

        UsdGeom.Xform.Define(stage, "/World/HumanCollision")
        specs = {
            "head": {"kind": "sphere", "radius": 0.112},
            "left_shoulder": {"kind": "sphere", "radius": 0.085},
            "right_shoulder": {"kind": "sphere", "radius": 0.085},
            "upper_back": {"kind": "box", "size": [0.28, 0.16, 0.22]},
            "left_forearm": {"kind": "box", "size": [0.075, 0.075, 0.24]},
            "right_forearm": {"kind": "box", "size": [0.075, 0.075, 0.24]},
            # 58 mm Z-thickness representing fingers curled over top + thumb underneath 24 mm hatch rim!
            "left_hand_rim": {"kind": "box", "size": [0.086, 0.088, 0.058]},
            "right_hand_rim": {"kind": "box", "size": [0.086, 0.088, 0.058]},
        }
        poses0 = self.compute_proxy_poses(np.asarray(init_joints, dtype=float))
        collider_paths: dict[str, str] = {}
        for name, sp in specs.items():
            path = f"/World/HumanCollision/{name}"
            xf = UsdGeom.Xform.Define(stage, path)
            p0 = poses0[name]
            xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, p0[:3])))
            xf.AddOrientOp().Set(Gf.Quatf(float(p0[3]), Gf.Vec3f(*map(float, p0[4:]))))
            UsdPhysics.RigidBodyAPI.Apply(xf.GetPrim()).CreateKinematicEnabledAttr(True)
            UsdPhysics.MassAPI.Apply(xf.GetPrim()).CreateMassAttr(2.0)

            shape_path = f"{path}/shape"
            if sp["kind"] == "sphere":
                geom = UsdGeom.Sphere.Define(stage, shape_path)
                geom.CreateRadiusAttr(float(sp["radius"]))
            else:
                geom = UsdGeom.Cube.Define(stage, shape_path)
                geom.CreateSizeAttr(1.0)
                geom.AddScaleOp().Set(Gf.Vec3f(*map(float, sp["size"])))
            UsdPhysics.CollisionAPI.Apply(geom.GetPrim())
            col = PhysxSchema.PhysxCollisionAPI.Apply(geom.GetPrim())
            col.CreateContactOffsetAttr(0.002)
            col.CreateRestOffsetAttr(0.0)
            UsdGeom.Imageable(xf).MakeInvisible()

            sp["prim_path"] = path
            sp["collider_path"] = shape_path
            self.proxy_specs[name] = sp
            collider_paths[name] = shape_path
        return collider_paths

    @staticmethod
    def _segment_pose_wxyz(p_a: np.ndarray, p_b: np.ndarray) -> np.ndarray:
        mid = 0.5 * (p_a + p_b)
        vec = p_b - p_a
        norm = float(np.linalg.norm(vec))
        if norm < 1e-6:
            return np.array([*mid, 1.0, 0.0, 0.0, 0.0], dtype=float)
        z_ax = vec / norm
        ref = np.array([1.0, 0.0, 0.0], dtype=float) if abs(z_ax[0]) < 0.85 else np.array([0.0, 1.0, 0.0], dtype=float)
        x_ax = np.cross(ref, z_ax)
        x_ax /= np.linalg.norm(x_ax)
        y_ax = np.cross(z_ax, x_ax)
        rot = np.column_stack([x_ax, y_ax, z_ax])
        quat_wxyz = np.roll(Rotation.from_matrix(rot).as_quat(), 1)
        return np.r_[mid, quat_wxyz]

    def compute_proxy_poses(self, joints: np.ndarray) -> dict[str, np.ndarray]:
        eye_mid = 0.5 * (joints[23] + joints[24])
        head_center = 0.5 * (joints[15] + eye_mid) + np.array([0.0, -0.025, 0.005], dtype=float)
        return {
            "head": np.array([*head_center, 1.0, 0.0, 0.0, 0.0], dtype=float),
            "left_shoulder": np.array([*joints[16], 1.0, 0.0, 0.0, 0.0], dtype=float),
            "right_shoulder": np.array([*joints[17], 1.0, 0.0, 0.0, 0.0], dtype=float),
            "upper_back": np.array([*(joints[9] + np.array([0.0, -0.02, 0.02])), 1.0, 0.0, 0.0, 0.0], dtype=float),
            "left_forearm": self._segment_pose_wxyz(joints[18], joints[20]),
            "right_forearm": self._segment_pose_wxyz(joints[19], joints[21]),
            "left_hand_rim": np.array([*joints[28], 1.0, 0.0, 0.0, 0.0], dtype=float),
            "right_hand_rim": np.array([*joints[43], 1.0, 0.0, 0.0, 0.0], dtype=float),
        }

    def update_proxy_xforms(self, stage: Any, joints: np.ndarray) -> dict[str, np.ndarray]:
        from pxr import Gf

        poses = self.compute_proxy_poses(joints)
        for name, sp in self.proxy_specs.items():
            prim = stage.GetPrimAtPath(sp["prim_path"])
            p = poses[name]
            prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*map(float, p[:3])))
            prim.GetAttribute("xformOp:orient").Set(Gf.Quatf(float(p[3]), Gf.Vec3f(*map(float, p[4:]))))
        return poses
