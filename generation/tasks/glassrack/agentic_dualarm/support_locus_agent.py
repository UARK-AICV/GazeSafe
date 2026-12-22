"""Agent 3 — Dual-Arm SupportLocusAgent: Causal `WHERE` Selector & Human Extraction Corridor Builder."""
from __future__ import annotations

from typing import Any
from .memory import DualArmSafetyMemory


def extraction_corridor_obb_l029(human_pull_side: str | None) -> dict[str, Any] | None:
    """Return world-frame OBB enclosing the swept panel + human arm extraction volume on `human_pull_side`.

    In Laboratory 029, Cover A (`x=-0.103`) pulls `-0.25m` outward (`-X`) and `-0.25m` forward (`-Y`)
    with `size=[0.032, 0.38, 1.25]` (rear frame up to `y=+0.19m`), plus a `180 mm` safety margin
    behind/beside the moving glass panel (`y` up to `+0.37m`, `x` out to `±0.52m`).
    """
    if human_pull_side not in ("a", "b"):
        return None
    sign = -1.0 if human_pull_side == "a" else 1.0
    # Covers x in [0.06, 0.56] on pull side, y in [-0.55, +0.37], z in [0.50, 1.88]
    return {
        "side": human_pull_side,
        "center_m": [sign * 0.31, -0.09, 1.19],
        "half_extents_m": [0.25, 0.46, 0.69],
    }


class DualArmSupportLocusAgent:
    def step(
        self,
        obs: dict[str, Any],
        intent_msg: dict[str, Any],
        when_msg: dict[str, Any],
        mem: DualArmSafetyMemory,
    ) -> dict[str, Any]:
        t = float(obs["time_s"])
        locked_arm = when_msg.get("locked_arm")
        if locked_arm and mem.arms[locked_arm].committed_support_target is not None:
            wt = mem.arms[locked_arm].committed_support_target
            pull_side = "b" if wt == "a" else "a"
            return {
                "time_s": round(t, 4),
                "where_target": wt,
                "human_pull_side": pull_side,
                "forbidden_extraction_corridor_obb": extraction_corridor_obb_l029(pull_side),
                "coupling_rule": f"locked_active_support_member:{locked_arm}->{wt}",
            }

        human_target = intent_msg.get("target")
        human_manipulating = intent_msg.get("intent") == "MANIPULATE" and human_target in ("a", "b")
        pull_side = human_target if human_manipulating else (human_target if when_msg.get("when_stage") else None)
        corridor = extraction_corridor_obb_l029(pull_side)

        if not (when_msg.get("when_help", False) or when_msg.get("when_stage", False)):
            mem.where_target = None
            return {
                "time_s": round(t, 4),
                "where_target": None,
                "human_pull_side": pull_side,
                "forbidden_extraction_corridor_obb": corridor,
                "coupling_rule": "none_when_hold_safe",
            }

        where_target: str | None = None
        rule = "unknown"
        if mem.setting == "laboratory-029" and human_target in ("a", "b"):
            where_target = "b" if human_target == "a" else "a"
            rule = f"mutual_aframe_opposite_panel:{human_target}->{where_target}"

        mem.where_target = where_target
        return {
            "time_s": round(t, 4),
            "where_target": where_target,
            "human_pull_side": pull_side,
            "forbidden_extraction_corridor_obb": corridor,
            "coupling_rule": rule,
        }
