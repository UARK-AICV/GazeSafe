"""Agent 2 — Dual-Arm HazardCouplingAgent (`WHEN`) for OSHA Double-Door Cabinet."""
from __future__ import annotations

from typing import Any
from .memory import DualArmSafetyMemory


class DualArmHazardCouplingAgent:
    def step(
        self,
        obs: dict[str, Any],
        intent_msg: dict[str, Any],
        mem: DualArmSafetyMemory,
    ) -> dict[str, Any]:
        t = float(obs["time_s"])
        latched_map: dict[str, bool] = obs.get("observable_latched_by_door") or {"a": False, "b": False}
        acquired_map: dict[str, bool] = obs.get("load_bearing_acquired_by_arm") or {"arm_a": False, "arm_b": False}

        for arm_id, acq in acquired_map.items():
            if acq and arm_id in mem.arms:
                mem.arms[arm_id].committed_support_lock = True
                if mem.arms[arm_id].committed_support_target is None:
                    mem.arms[arm_id].committed_support_target = mem.arms[arm_id].where_target

        unlatched_doors = [d for d in ("a", "b") if not bool(latched_map.get(d, False))]

        if not unlatched_doors:
            mem.when_state = "HOLD_SAFE"
            return {
                "time_s": round(t, 4),
                "when_help": False,
                "when_stage": False,
                "when_state": "HOLD_SAFE",
                "unlatched_doors": [],
                "reason": "both_yellow_hold_open_latches_engaged",
                "restraint_detected": True,
            }

        intent = str(intent_msg.get("intent", "IDLE"))
        conf = float(intent_msg.get("confidence", 0.0))

        any_locked = any(mem.arms[a].committed_support_lock for a in ("arm_a", "arm_b"))
        if any_locked or (intent == "MANIPULATE" and conf >= 0.65):
            mem.when_state = "COMMIT_SUPPORT"
            if mem.first_when_yes_time_s is None:
                mem.first_when_yes_time_s = t
            return {
                "time_s": round(t, 4),
                "when_help": True,
                "when_stage": True,
                "when_state": "COMMIT_SUPPORT",
                "unlatched_doors": unlatched_doors,
                "reason": f"unlatched_self_closing_doors:{','.join(unlatched_doors)}",
                "restraint_detected": len(unlatched_doors) < 2,
            }

        mem.when_state = "HOLD_SAFE"
        return {
            "time_s": round(t, 4),
            "when_help": False,
            "when_stage": False,
            "when_state": "HOLD_SAFE",
            "unlatched_doors": unlatched_doors,
            "reason": f"non_manipulative_intent:{intent}",
            "restraint_detected": False,
        }
