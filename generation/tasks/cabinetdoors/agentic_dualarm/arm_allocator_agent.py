"""Agent 3.5 — Unified 4-Way ArmAllocatorAgent (`WHICH_ARM in {NONE, ARM_A, ARM_B, BOTH}`)."""
from __future__ import annotations

from typing import Any
import numpy as np

from .memory import DualArmSafetyMemory


class ArmAllocatorAgent:
    def __init__(
        self,
        *,
        active_standby_retract: bool = True,
        max_simultaneous_arms: int = 2,
    ) -> None:
        self.active_standby_retract = bool(active_standby_retract)
        self.max_simultaneous_arms = int(max_simultaneous_arms)

    def _score_arm_for_door(self, arm_id: str, door_id: str, obs: dict[str, Any]) -> dict[str, float]:
        bases = obs.get("arm_bases_world_m") or {"arm_a": [-1.06, -0.72, 1.24], "arm_b": [1.06, -0.72, 1.24]}
        doors = obs.get("door_top_targets_world_m") or {"a": [-0.585, -0.835, 1.70], "b": [0.585, -0.835, 1.70]}
        shoulder = np.asarray(bases[arm_id], dtype=float) + np.array([0.0, 0.0, 0.1273], dtype=float)
        target = np.asarray(doors[door_id], dtype=float)
        dist_m = float(np.linalg.norm(target - shoulder))
        crosses_midline = bool(float(shoulder[0]) * float(target[0]) < 0.0)
        unreachable = bool(dist_m > 1.28)
        cost = 1.5 * dist_m + (50.0 if unreachable else 0.0) + (8.0 if crosses_midline else 0.0)
        return {
            "dist_m": round(dist_m, 4),
            "crosses_midline": float(crosses_midline),
            "unreachable": float(unreachable),
            "total_cost": round(cost, 4),
        }

    def step(
        self,
        obs: dict[str, Any],
        intent_msg: dict[str, Any],
        when_msg: dict[str, Any],
        where_msg: dict[str, Any],
        measured_q_by_arm: dict[str, np.ndarray],
        mem: DualArmSafetyMemory,
        *,
        force_directives: dict[str, dict[str, Any]] | None = None,
        force_which_arm: str | None = None,
    ) -> dict[str, Any]:
        t = float(obs["time_s"])
        when_state = str(when_msg.get("when_state", "HOLD_SAFE"))
        where_targets = list(where_msg.get("where_targets") or [])
        locus_map: dict[str, str] = dict(where_msg.get("locus_mode_by_door") or {})

        if force_directives is not None and force_which_arm is not None:
            mem.which_arm = force_which_arm
            for aid in ("arm_a", "arm_b"):
                mem.arms[aid].role = str(force_directives[aid]["role"])
                mem.arms[aid].where_target = force_directives[aid].get("where_target")
                mem.arms[aid].locus_mode = str(force_directives[aid].get("locus_mode", "high_edge_z170"))
            return {
                "time_s": round(t, 4),
                "which_arm": force_which_arm,
                "when_state": when_state,
                "where_targets": where_targets,
                "directives": force_directives,
            }

        scores = {
            "arm_a": {d: self._score_arm_for_door("arm_a", d, obs) for d in ("a", "b")},
            "arm_b": {d: self._score_arm_for_door("arm_b", d, obs) for d in ("a", "b")},
        }

        assigned_door_by_arm: dict[str, str | None] = {"arm_a": None, "arm_b": None}
        if when_state in ("STAGE_PRECONTACT", "COMMIT_SUPPORT") and where_targets:
            if "a" in where_targets and "b" in where_targets:
                if self.max_simultaneous_arms >= 2:
                    assigned_door_by_arm["arm_a"] = "a"
                    assigned_door_by_arm["arm_b"] = "b"
                else:
                    assigned_door_by_arm["arm_a"] = "a"
            elif where_targets == ["a"]:
                best_arm = "arm_a" if scores["arm_a"]["a"]["total_cost"] <= scores["arm_b"]["a"]["total_cost"] else "arm_b"
                if self.max_simultaneous_arms == 1:
                    best_arm = "arm_a"
                assigned_door_by_arm[best_arm] = "a"
            elif where_targets == ["b"]:
                best_arm = "arm_b" if scores["arm_b"]["b"]["total_cost"] <= scores["arm_a"]["b"]["total_cost"] else "arm_a"
                if self.max_simultaneous_arms == 1:
                    best_arm = "NONE"
                if best_arm in ("arm_a", "arm_b"):
                    assigned_door_by_arm[best_arm] = "b"

        if assigned_door_by_arm["arm_a"] and assigned_door_by_arm["arm_b"]:
            which_arm = "BOTH"
        elif assigned_door_by_arm["arm_a"]:
            which_arm = "ARM_A"
        elif assigned_door_by_arm["arm_b"]:
            which_arm = "ARM_B"
        else:
            which_arm = "NONE"

        mem.which_arm = which_arm
        directives: dict[str, dict[str, Any]] = {}

        for aid in ("arm_a", "arm_b"):
            arm_mem = mem.arms[aid]
            q_now = measured_q_by_arm[aid]
            q_tucked = arm_mem.q_tucked_safe if arm_mem.q_tucked_safe is not None else q_now
            door_tgt = assigned_door_by_arm[aid]

            if door_tgt in ("a", "b"):
                role = "ACTIVE_SUPPORT" if when_state == "COMMIT_SUPPORT" else "STAGE_PRECONTACT"
                loc = locus_map.get(door_tgt, "high_edge_z170")
                arm_mem.role = role
                arm_mem.where_target = door_tgt
                arm_mem.locus_mode = loc
                directives[aid] = {
                    "role": role,
                    "where_target": door_tgt,
                    "locus_mode": loc,
                    "standby_goal_q": None,
                }
            else:
                if not arm_mem.committed_support_lock:
                    arm_mem.curobo_cached_path = None
                    arm_mem.curobo_cached_goal_key = None
                    arm_mem.curobo_cursor = 0
                arm_mem.where_target = None
                # Wait until t >= 1.00 s before retracting from shared q_attentive_ready so early frames stay identical!
                dq_tucked = float(np.max(np.abs(q_now - q_tucked)))
                if self.active_standby_retract and t >= 1.00 and dq_tucked > 0.020:
                    mem.standby_retract_triggered[aid] = True
                    arm_mem.role = "ACTIVE_RETRACT_CLEAR"
                    directives[aid] = {
                        "role": "ACTIVE_RETRACT_CLEAR",
                        "where_target": None,
                        "locus_mode": "tucked_safe",
                        "standby_goal_q": q_tucked.tolist(),
                    }
                else:
                    arm_mem.role = "HOLD_SAFE_STANDBY"
                    hold_q = q_tucked if (self.active_standby_retract and t >= 1.00 and dq_tucked <= 0.020) else q_now
                    directives[aid] = {
                        "role": "HOLD_SAFE_STANDBY",
                        "where_target": None,
                        "locus_mode": "standby",
                        "standby_goal_q": hold_q.tolist(),
                    }

        return {
            "time_s": round(t, 4),
            "which_arm": which_arm,
            "when_state": when_state,
            "where_targets": where_targets,
            "active_standby_retract": self.active_standby_retract,
            "arm_scores": scores,
            "directives": directives,
        }
