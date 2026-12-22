"""Agent 3.5 — ArmAllocatorAgent: Joint `WHICH ARM` & `IDLE-ARM STAY-CLEAR` Arbiter.

Answers Q3 ("WHICH arm should act, and what must the OTHER arm do to stay clear?") at 10 Hz:
- Evaluates kinematic distance, time-to-arrival vs. t_PONR, human midline crossing, and extraction-corridor
  crossing for `arm_a` (Left/-X) and `arm_b` (Right/+X).
- Assigns the optimal acting arm (`ACTIVE_SUPPORT` or `STAGE_PRECONTACT`) while simultaneously issuing an
  explicit `ACTIVE_RETRACT_CLEAR` directive (to `q_tucked_safe`) to the non-acting arm whenever:
  (a) the non-acting arm sits on the human's active pull side in `q_attentive_ready` (bordering the swept
      extraction corridor), OR
  (b) a gaze/target switch (`V1-gaze-switch`) revoked an arm that had already stepped forward!
"""
from __future__ import annotations

from typing import Any
import numpy as np

from .memory import DualArmSafetyMemory


class ArmAllocatorAgent:
    def __init__(self, *, active_standby_retract: bool = True) -> None:
        self.active_standby_retract = bool(active_standby_retract)

    def _score_arm_for_target(
        self,
        arm_id: str,
        where_target: str,
        human_pull_side: str | None,
        obs: dict[str, Any],
    ) -> tuple[float, dict[str, float]]:
        """Lower cost is better: penalize Euclidean reach + human-midline crossing + pull-corridor sweep."""
        bases = obs.get("arm_bases_world_m") or {"arm_a": [-0.42, 1.08, 0.24], "arm_b": [0.42, 1.08, 0.24]}
        covers = obs.get("cover_centers_world_m") or {"a": [-0.103, 0.0, 1.163], "b": [0.103, 0.0, 1.163]}

        base_xyz = np.asarray(bases[arm_id], dtype=float)
        shoulder_xyz = base_xyz + np.array([0.0, 0.0, 0.1273], dtype=float)
        target_xyz = np.asarray(covers[where_target], dtype=float) + np.array([0.0, 0.178, 0.0], dtype=float)

        dist_m = float(np.linalg.norm(target_xyz - shoulder_xyz))
        # Check if line segment (shoulder -> target) crosses x = 0 midline!
        crosses_midline = bool(float(shoulder_xyz[0]) * float(target_xyz[0]) < 0.0)
        # Check if candidate arm sits on the human's active extraction side (`arm_a` on `a`, `arm_b` on `b`)
        arm_side = "a" if arm_id == "arm_a" else "b"
        sweeps_across_pull_side = bool(human_pull_side is not None and arm_side == human_pull_side and where_target != arm_side)

        reach_cost = 1.5 * dist_m + (12.0 if dist_m > 1.28 else 0.0)
        midline_cost = 4.0 if crosses_midline else 0.0
        corridor_cost = 5.0 if sweeps_across_pull_side else 0.0
        total = reach_cost + midline_cost + corridor_cost
        return total, {
            "dist_m": round(dist_m, 4),
            "crosses_midline": float(crosses_midline),
            "sweeps_across_pull_side": float(sweeps_across_pull_side),
            "total_cost": round(total, 4),
        }

    def _needs_retract_to_safe(self, arm_id: str, measured_q: np.ndarray, q_tucked: np.ndarray, pull_side: str | None) -> bool:
        """Return True if standby arm is displaced from its verified tucked pose."""
        if not self.active_standby_retract:
            return False
        dq = float(np.max(np.abs(measured_q - q_tucked)))
        if dq <= 0.035:
            return False
        arm_side = "a" if arm_id == "arm_a" else "b"
        # Retract whenever human is pulling/inspecting toward this arm's side OR if this arm stepped away from ready!
        q_ready = None
        return bool(pull_side == arm_side or dq > 0.05)

    def step(
        self,
        obs: dict[str, Any],
        intent_msg: dict[str, Any],
        when_msg: dict[str, Any],
        where_msg: dict[str, Any],
        measured_q_by_arm: dict[str, np.ndarray],
        mem: DualArmSafetyMemory,
        *,
        force_which_arm: str | None = None,
    ) -> dict[str, Any]:
        t = float(obs["time_s"])
        when_state = str(when_msg.get("when_state", "HOLD_SAFE"))
        where_target = where_msg.get("where_target")
        pull_side = where_msg.get("human_pull_side")
        locked_arm = when_msg.get("locked_arm")

        scores: dict[str, dict[str, float]] = {}
        which_arm = "NONE"

        if locked_arm in ("arm_a", "arm_b"):
            which_arm = locked_arm
        elif where_target in ("a", "b") and when_state in ("STAGE_PRECONTACT", "COMMIT_SUPPORT"):
            if force_which_arm in ("arm_a", "arm_b"):
                which_arm = force_which_arm
            elif (
                when_state == "COMMIT_SUPPORT"
                and mem.which_arm in ("arm_a", "arm_b")
                and mem.arms[mem.which_arm].where_target == where_target
            ):
                which_arm = mem.which_arm
            else:
                c_a, d_a = self._score_arm_for_target("arm_a", where_target, pull_side, obs)
                c_b, d_b = self._score_arm_for_target("arm_b", where_target, pull_side, obs)
                scores = {"arm_a": d_a, "arm_b": d_b}
                which_arm = "arm_a" if c_a <= c_b else "arm_b"

        mem.which_arm = which_arm
        directives: dict[str, dict[str, Any]] = {}

        for arm_id in ("arm_a", "arm_b"):
            arm_mem = mem.arms[arm_id]
            q_now = measured_q_by_arm[arm_id]
            q_tucked = arm_mem.q_tucked_safe if arm_mem.q_tucked_safe is not None else q_now

            if arm_id == which_arm and where_target in ("a", "b"):
                role = "ACTIVE_SUPPORT" if when_state == "COMMIT_SUPPORT" else "STAGE_PRECONTACT"
                arm_mem.role = role
                arm_mem.where_target = where_target
                directives[arm_id] = {
                    "role": role,
                    "where_target": where_target,
                    "standby_goal_q": None,
                }
            else:
                # Non-acting arm! Clear any uncommitted cached attack path so it never lingers on an old target.
                if not arm_mem.committed_support_lock and arm_mem.curobo_cached_goal_key not in (None, "tucked_safe"):
                    arm_mem.curobo_cached_path = None
                    arm_mem.curobo_cached_goal_key = None
                    arm_mem.curobo_cursor = 0
                arm_mem.where_target = None

                # Decide whether non-acting arm must actively retract to `q_tucked_safe`:
                # 1) Human is manipulating/reaching on this arm's side (`pull_side == arm_side`),
                # 2) Another arm is actively entering (`which_arm != 'NONE'`), OR
                # 3) A gaze switch or expired pre-stage left this arm away from `q_tucked_safe`!
                arm_side = "a" if arm_id == "arm_a" else "b"
                dq_tucked = float(np.max(np.abs(q_now - q_tucked)))
                must_retract = bool(
                    self.active_standby_retract
                    and dq_tucked > 0.025
                    and (
                        which_arm != "NONE"
                        or (intent_msg.get("intent") == "MANIPULATE" and pull_side == arm_side)
                        or (when_state == "HOLD_SAFE" and mem.first_stage_time_s is not None)
                    )
                )
                if must_retract:
                    mem.standby_retract_triggered[arm_id] = True
                    arm_mem.role = "ACTIVE_RETRACT_CLEAR"
                    directives[arm_id] = {
                        "role": "ACTIVE_RETRACT_CLEAR",
                        "where_target": None,
                        "standby_goal_q": q_tucked.tolist(),
                    }
                else:
                    arm_mem.role = "HOLD_SAFE_STANDBY"
                    # If active_standby_retract=False (`naive_standby` ablation), hold current `q_now`
                    # (leaving the idle arm parked forward in `q_attentive_ready` or frozen mid-stage!).
                    hold_q = (
                        q_tucked
                        if (self.active_standby_retract and dq_tucked <= 0.025)
                        else q_now
                    )
                    directives[arm_id] = {
                        "role": "HOLD_SAFE_STANDBY",
                        "where_target": None,
                        "standby_goal_q": hold_q.tolist(),
                    }

        return {
            "time_s": round(t, 4),
            "which_arm": which_arm,
            "when_state": when_state,
            "where_target": where_target,
            "human_pull_side": pull_side,
            "active_standby_retract": self.active_standby_retract,
            "arm_scores": scores,
            "directives": directives,
        }
