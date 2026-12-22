"""Agent 2 — Dual-Arm HazardCouplingAgent: Causal `WHEN` State Machine (`HOLD_SAFE` | `STAGE_PRECONTACT` | `COMMIT_SUPPORT`)."""
from __future__ import annotations

from typing import Any
from .memory import DualArmSafetyMemory


class DualArmHazardCouplingAgent:
    """Evaluates structural coupling & intent to output revocable STAGE vs COMMIT vs HOLD_SAFE."""

    def __init__(self, *, max_pre_reach_stage_window_s: float = 3.10) -> None:
        self.max_pre_reach_stage_window_s = float(max_pre_reach_stage_window_s)

    def step(
        self,
        obs: dict[str, Any],
        intent_msg: dict[str, Any],
        mem: DualArmSafetyMemory,
    ) -> dict[str, Any]:
        t = float(obs["time_s"])

        # 1. Check if either physical arm has already acquired load-bearing contact
        acquired_by_arm: dict[str, bool] = obs.get("load_bearing_acquired_by_arm") or {}
        for arm_id, acq in acquired_by_arm.items():
            if acq and arm_id in mem.arms:
                mem.arms[arm_id].committed_support_lock = True
                if mem.arms[arm_id].committed_support_target is None:
                    mem.arms[arm_id].committed_support_target = mem.arms[arm_id].where_target or mem.where_target
                mem.when_state = "COMMIT_SUPPORT"
                return {
                    "time_s": round(t, 4),
                    "when_help": True,
                    "when_stage": True,
                    "when_state": "COMMIT_SUPPORT",
                    "locked_arm": arm_id,
                    "reason": f"committed_load_bearing_lock:{arm_id}",
                    "restraint_detected": False,
                }

        # 2. Observable structural restraint audit (e.g. V0 safety-yellow deep retainer slots)
        restraint_present = bool(obs.get("observable_structural_restraint", False))
        restraint_kind = obs.get("observable_restraint_kind")
        if restraint_present:
            mem.when_state = "HOLD_SAFE"
            return {
                "time_s": round(t, 4),
                "when_help": False,
                "when_stage": False,
                "when_state": "HOLD_SAFE",
                "locked_arm": None,
                "reason": f"structural_restraint_engaged:{restraint_kind}",
                "restraint_detected": True,
            }

        intent = intent_msg.get("intent", "IDLE")
        target = intent_msg.get("target")
        conf = float(intent_msg.get("confidence", 0.0))

        # 3. Confirmed manipulation initiation -> full COMMIT_SUPPORT
        if intent == "MANIPULATE" and target is not None and conf >= 0.65:
            mem.when_state = "COMMIT_SUPPORT"
            if mem.first_when_yes_time_s is None:
                mem.first_when_yes_time_s = t
            return {
                "time_s": round(t, 4),
                "when_help": True,
                "when_stage": True,
                "when_state": "COMMIT_SUPPORT",
                "locked_arm": None,
                "reason": f"coupled_unrestrained_hazard_on_manipulate:{target}",
                "restraint_detected": False,
            }

        # 4. Early anticipatory gaze dwell (`INSPECT` before CoDA reach window expires):
        # Enter revocable outer `STAGE_PRECONTACT` (> 0.40 m outside cover, open jaws, zero contact).
        # If no reach initiation follows by `max_pre_reach_stage_window_s` (i.e. V0-Inspect!), revoke to HOLD_SAFE!
        if intent == "INSPECT" and target is not None and t <= self.max_pre_reach_stage_window_s:
            mem.when_state = "STAGE_PRECONTACT"
            if mem.first_stage_time_s is None:
                mem.first_stage_time_s = t
            return {
                "time_s": round(t, 4),
                "when_help": False,
                "when_stage": True,
                "when_state": "STAGE_PRECONTACT",
                "locked_arm": None,
                "reason": f"revocable_outer_prestage_on_gaze:{target}",
                "restraint_detected": False,
            }

        mem.when_state = "HOLD_SAFE"
        return {
            "time_s": round(t, 4),
            "when_help": False,
            "when_stage": False,
            "when_state": "HOLD_SAFE",
            "locked_arm": None,
            "reason": f"non_manipulative_intent:{intent}",
            "restraint_detected": False,
        }
