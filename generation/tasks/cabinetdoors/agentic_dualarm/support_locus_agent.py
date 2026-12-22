"""Step-1B SupportLocusAgent (`WHERE`) — Opposite Safe Door-Edge Height Selection (`z=1.70m` vs `z=1.26m`).

- When human gazes `low_brace` (`z = 1.28 m`), selects `high_edge_z170` (`z = 1.70 m`).
- When human gazes `high_brace` (`z = 1.62 m`), selects `low_edge_z126` (`z = 1.26 m`).
"""
from __future__ import annotations

from typing import Any
from .memory import DualArmSafetyMemory


def central_drawer_walk_corridor_obb_l049(dx_cab: float = 0.0) -> dict[str, Any]:
    return {
        "name": "central_drawer_and_walk_corridor",
        "center_m": [float(dx_cab), -0.82, 0.82],
        "half_extents_m": [0.35, 0.60, 0.80],
    }


class DualArmSupportLocusAgent:
    def __init__(self, *, use_gaze_locus: bool = True, default_blind_locus: str = "hand_pinch_zone") -> None:
        self.use_gaze_locus = bool(use_gaze_locus)
        self.default_blind_locus = str(default_blind_locus)

    def step(
        self,
        obs: dict[str, Any],
        intent_msg: dict[str, Any],
        when_msg: dict[str, Any],
        mem: DualArmSafetyMemory,
    ) -> dict[str, Any]:
        t = float(obs["time_s"])
        dx_cab = float(obs.get("cabinet_x_offset_m", 0.0))
        corridor = central_drawer_walk_corridor_obb_l049(dx_cab)

        if not (when_msg.get("when_help", False) or when_msg.get("when_stage", False)):
            mem.where_targets = []
            return {
                "time_s": round(t, 4),
                "where_targets": [],
                "locus_mode_by_door": {},
                "forbidden_corridor_obb": corridor,
                "coupling_rule": "none_when_hold_safe",
            }

        unlatched: list[str] = list(when_msg.get("unlatched_doors") or [])
        where_targets = [d for d in ("a", "b") if d in unlatched]
        mem.where_targets = list(where_targets)

        decoded_zone = intent_msg.get("decoded_hand_zone")
        if self.use_gaze_locus:
            locus = "low_edge_z126" if decoded_zone == "high_brace" else "high_edge_z170"
            rule = f"opposite_safe_door_edge:{decoded_zone or 'low_brace'}->{locus}"
        else:
            locus = self.default_blind_locus
            rule = f"gaze_blind_fixed_locus:{locus}"

        locus_map = {d: locus for d in where_targets}
        return {
            "time_s": round(t, 4),
            "where_targets": where_targets,
            "locus_mode_by_door": locus_map,
            "forbidden_corridor_obb": corridor,
            "coupling_rule": rule,
        }
