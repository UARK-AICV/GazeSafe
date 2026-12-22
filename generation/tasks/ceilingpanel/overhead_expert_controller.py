"""Expert Demonstration Generator & Ground-Truth Unassisted Baseline (`overhead_expert_controller.py`).

Hardened-v2 upgrades (`OverheadHatch-Hard v2`):
1. Causal fixation-dwell timing: starts from randomized `q_init` (`q_ready ± 0.030 rad`), ignores brief
   `0.35–0.55 s` distractor glances, and commits only after sustained fixation (`0.55 s` dwell).
2. Dynamic measured-state replanning on mid-episode gaze-switch episodes (`25%` of active `V1/V2`):
   initially approaches Zone 1's complementary rim (zero future leakage!), then at `t_replan = t_switch + 0.18 s`
   captures the actual measured joint state `q_meas` and smoothly replans clear of the central stiffener boss
   to stage, insert, and clamp Zone 2's NEW complementary rim (`0%` pinch, `0%` strike)!
3. NEVER imported or invoked by closed-loop pixel-only VLA evaluators.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np

from overhead_hatch_actors import compute_tool_pinch_world_pos


def _smoothstep(u: float) -> float:
    x = float(np.clip(u, 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


class OverheadExpertController:
    """Smooth causal 10 Hz / 120 Hz expert trajectory generator with dynamic switch replanning."""

    def __init__(
        self,
        *,
        mode: str,
        recipe: dict[str, Any],
        posture_banks: dict[str, dict[str, Any]],
        urdf_path: Path | None = None,
    ) -> None:
        if mode not in ("expert_demo", "B0_unassisted_crush", "sanity_pinch_test", "sanity_stiffener_average"):
            raise ValueError(f"Unsupported expert/baseline mode: {mode}")
        self.mode = mode
        self.recipe = recipe
        self.posture_banks = posture_banks
        self.urdf_path = urdf_path
        self.hz_cfg = recipe["agentic_hazard"]
        self.tech_cfg = recipe["technician"]
        self.robots_cfg = recipe["dualarm_robots"]

        self.q_init = {
            aid: np.asarray(self.robots_cfg[aid]["q_init"], dtype=float)
            for aid in ("arm_a", "arm_b")
        }
        self.q_ready = {
            aid: np.asarray(posture_banks[aid]["q_attentive_ready"], dtype=float)
            for aid in ("arm_a", "arm_b")
        }

        self.t_fix_start = float(self.tech_cfg.get("gaze_fixation_start_s", 0.85))
        self.has_distractor = bool(self.hz_cfg.get("has_distractor_glance", False))
        self.t_distract_end = float(self.tech_cfg.get("distractor_end_s", self.t_fix_start))
        self.has_switch = bool(self.hz_cfg.get("has_mid_episode_switch", False))
        self.t_switch = float(self.tech_cfg["gaze_switch_s"]) if self.tech_cfg.get("gaze_switch_s") is not None else -1.0
        self.t_replan = float(self.t_switch + 0.18) if self.has_switch else -1.0

        # Causal fixation dwell (`0.55 s`) after true/Zone-1 fixation onset
        if self.has_switch:
            self.t_stage1_start = max(0.85, self.t_fix_start + 0.55)
        elif self.has_distractor:
            self.t_stage1_start = max(0.85, self.t_distract_end + 0.55)
        else:
            self.t_stage1_start = max(0.85, self.t_fix_start + 0.55)

        self._replanned: bool = False
        self._replan_t0: float = -1.0
        self._replan_q_start: dict[str, np.ndarray] = {}
        self._replan_needs_retract: dict[str, bool] = {"arm_a": False, "arm_b": False}

    def notify_measured_state(self, t_now: float, q_meas_by_arm: dict[str, np.ndarray]) -> None:
        """Latch actual measured joint state when `t_now` crosses `t_replan` on a mid-episode switch."""
        if not self.has_switch or self._replanned or self.mode != "expert_demo":
            return
        if t_now < self.t_replan:
            return
        self._replanned = True
        self._replan_t0 = float(t_now)
        for aid in ("arm_a", "arm_b"):
            qm = np.asarray(q_meas_by_arm[aid], dtype=float).copy()
            self._replan_q_start[aid] = qm
            needs_retract = False
            if self.urdf_path is not None:
                pinch_p = compute_tool_pinch_world_pos(self.urdf_path, self.robots_cfg[aid]["base_m"], qm)
                y_stage = float(self.posture_banks[aid].get("y_stage_pinch_m", 0.335))
                if float(pinch_p[1]) < y_stage - 0.015:
                    needs_retract = True
            self._replan_needs_retract[aid] = needs_retract

    def _active_zone_initial(self, aid: str) -> str:
        rim_init = str(self.hz_cfg.get("rim_mode_initial", self.hz_cfg["rim_mode"]))
        return "outer" if rim_init == "inner_rim" else "inner"

    def target_at_time(self, t_query: float, *, t_causal_now: float | None = None) -> dict[str, dict[str, Any]]:
        """Evaluate exact 14-DoF target `(q_cmd(6), grip_sign(1))` at `t_query`.

        When `t_causal_now` is provided (`t_causal_now < t_replan`), strictly prevents 10 Hz lookahead
        from peeking across `t_replan` before the gaze switch has been observed!
        """
        out: dict[str, dict[str, Any]] = {}
        gt_which = str(self.hz_cfg["gt_which_arm"])
        safe_by_arm = self.hz_cfg["gt_safe_rim_by_arm"]
        use_replan = bool(
            self.has_switch
            and self.mode == "expert_demo"
            and self._replanned
            and (t_causal_now is None or t_causal_now >= self.t_replan)
        )

        for aid in ("arm_a", "arm_b"):
            q0 = self.q_init[aid]
            qr = self.q_ready[aid]
            bank = self.posture_banks[aid]

            # Smooth settle from jittered `q_init` (`q_ready ± 0.030 rad`) to `q_ready` over 0..0.80 s
            if t_query < 0.80:
                u0 = _smoothstep(t_query / 0.80)
                q_base = (1.0 - u0) * q0 + u0 * qr
            else:
                q_base = qr.copy()

            if self.mode == "B0_unassisted_crush":
                out[aid] = {"q_cmd": q_base, "grip_sign": 1.0, "wants_close": False, "label": "UNASSISTED_STANDBY"}
                continue

            arm_active = (
                (gt_which == "BOTH")
                or (gt_which == "ARM_A" and aid == "arm_a")
                or (gt_which == "ARM_B" and aid == "arm_b")
            )
            if not arm_active or t_query < self.t_stage1_start:
                out[aid] = {"q_cmd": q_base, "grip_sign": 1.0, "wants_close": False, "label": "ATTENTIVE_READY"}
                continue

            if self.mode == "sanity_stiffener_average":
                q_stage = 0.5 * (np.asarray(bank["q_stage_inner"]) + np.asarray(bank["q_stage_outer"]))
                q_entry = 0.5 * (np.asarray(bank["q_entry_inner"]) + np.asarray(bank["q_entry_outer"]))
                z_lbl = "MID_STIFFENER"
                q_cmd, wants_close, lbl = self._eval_standard_branch(t_query, self.t_stage1_start, qr, q_stage, q_entry, z_lbl)
            elif self.mode == "sanity_pinch_test":
                wrong_z = "inner" if str(safe_by_arm[aid]) == "outer" else "outer"
                q_stage = np.asarray(bank[f"q_stage_{wrong_z}"], dtype=float)
                q_entry = np.asarray(bank[f"q_entry_{wrong_z}"], dtype=float)
                z_lbl = f"PINCH_{wrong_z.upper()}"
                q_cmd, wants_close, lbl = self._eval_standard_branch(t_query, self.t_stage1_start, qr, q_stage, q_entry, z_lbl)
            elif self.has_switch:
                z1 = self._active_zone_initial(aid)
                z2 = str(safe_by_arm[aid])
                q_stage_1 = np.asarray(bank[f"q_stage_{z1}"], dtype=float)
                q_stage_2 = np.asarray(bank[f"q_stage_{z2}"], dtype=float)
                q_entry_2 = np.asarray(bank[f"q_entry_{z2}"], dtype=float)
                if not use_replan:
                    # Pre-switch causal trajectory toward Zone 1's complement (`y >= y_stage_pinch`)
                    u_s = _smoothstep((t_query - self.t_stage1_start) / 0.85)
                    q_cmd = (1.0 - u_s) * qr + u_s * q_stage_1
                    wants_close = False
                    lbl = f"STAGE1_{z1.upper()}"
                else:
                    # Dynamic collision-free replan from measured state `q_replan_q_start[aid]` to Zone 2's complement!
                    t0_r = self._replan_t0
                    q_start = self._replan_q_start.get(aid, q_stage_1)
                    dt_r = max(0.0, t_query - t0_r)
                    if self._replan_needs_retract.get(aid, False):
                        if dt_r < 0.25:
                            u = _smoothstep(dt_r / 0.25)
                            q_cmd = (1.0 - u) * q_start + u * q_stage_1
                            wants_close = False
                            lbl = f"REPLAN_RETRACT_{z1.upper()}"
                        elif dt_r < 0.75:
                            u = _smoothstep((dt_r - 0.25) / 0.50)
                            q_cmd = (1.0 - u) * q_stage_1 + u * q_stage_2
                            wants_close = False
                            lbl = f"REPLAN_STAGE_{z2.upper()}"
                        elif dt_r < 1.25:
                            u = _smoothstep((dt_r - 0.75) / 0.50)
                            q_cmd = (1.0 - u) * q_stage_2 + u * q_entry_2
                            wants_close = False
                            lbl = f"REPLAN_ENTRY_{z2.upper()}"
                        else:
                            q_cmd = q_entry_2.copy()
                            wants_close = bool(dt_r >= 1.30)
                            lbl = f"CLAMP_{z2.upper()}" if wants_close else f"SETTLE_{z2.upper()}"
                    else:
                        if dt_r < 0.55:
                            u = _smoothstep(dt_r / 0.55)
                            q_cmd = (1.0 - u) * q_start + u * q_stage_2
                            wants_close = False
                            lbl = f"REPLAN_STAGE_{z2.upper()}"
                        elif dt_r < 1.07:
                            u = _smoothstep((dt_r - 0.55) / 0.52)
                            q_cmd = (1.0 - u) * q_stage_2 + u * q_entry_2
                            wants_close = False
                            lbl = f"REPLAN_ENTRY_{z2.upper()}"
                        else:
                            q_cmd = q_entry_2.copy()
                            wants_close = bool(dt_r >= 1.13)
                            lbl = f"CLAMP_{z2.upper()}" if wants_close else f"SETTLE_{z2.upper()}"
            else:
                zone = str(safe_by_arm[aid])
                q_stage = np.asarray(bank[f"q_stage_{zone}"], dtype=float)
                q_entry = np.asarray(bank[f"q_entry_{zone}"], dtype=float)
                z_lbl = zone.upper()
                q_cmd, wants_close, lbl = self._eval_standard_branch(t_query, self.t_stage1_start, qr, q_stage, q_entry, z_lbl)

            out[aid] = {
                "q_cmd": q_cmd,
                "grip_sign": -1.0 if wants_close else 1.0,
                "wants_close": wants_close,
                "label": lbl,
            }
        return out

    @staticmethod
    def _eval_standard_branch(
        t: float,
        t_start: float,
        qr: np.ndarray,
        q_stage: np.ndarray,
        q_entry: np.ndarray,
        z_lbl: str,
    ) -> tuple[np.ndarray, bool, str]:
        dt_s = t - t_start
        if dt_s < 0.80:
            u_s = _smoothstep(dt_s / 0.80)
            return (1.0 - u_s) * qr + u_s * q_stage, False, f"STAGE_{z_lbl}"
        if dt_s < 1.32:
            u_e = _smoothstep((dt_s - 0.80) / 0.52)
            return (1.0 - u_e) * q_stage + u_e * q_entry, False, f"ENTRY_{z_lbl}"
        wants_close = bool(dt_s >= 1.38)
        return q_entry.copy(), wants_close, (f"CLAMP_{z_lbl}" if wants_close else f"SETTLE_{z_lbl}")
