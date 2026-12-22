"""Episodic State & Safety Memory for 4-Way Bimanual Allocation (`{NONE, ARM_A, ARM_B, BOTH}`)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import numpy as np


@dataclass
class ArmEpisodicState:
    arm_id: str
    role: str = "HOLD_SAFE_STANDBY"
    where_target: str | None = None
    locus_mode: str = "high_edge_z170"
    q_attentive_ready: np.ndarray | None = None
    q_tucked_safe: np.ndarray | None = None
    committed_support_lock: bool = False
    committed_support_target: str | None = None
    curobo_cached_path: np.ndarray | None = None
    curobo_cached_goal_key: str | None = None
    curobo_cursor: int = 0
    consecutive_shield_holds: int = 0
    total_shield_rejections: int = 0
    total_curobo_replans: int = 0
    witness_log: list[dict[str, Any]] = field(default_factory=list)

    def record_witness(self, time_s: float, reason: str, details: dict[str, Any]) -> None:
        self.consecutive_shield_holds += 1
        self.total_shield_rejections += 1
        self.witness_log.append({"time_s": round(float(time_s), 4), "reason": reason, **details})

    def clear_hold_streak(self) -> None:
        self.consecutive_shield_holds = 0


@dataclass
class DualArmSafetyMemory:
    setting: str
    condition: str
    last_time_s: float | None = None
    when_state: str = "HOLD_SAFE"
    where_targets: list[str] = field(default_factory=list)
    which_arm: str = "NONE"
    decoded_hand_zone: str | None = None  # "low_brace" | "high_brace" | None
    latched_drawer_intent: bool = False
    first_stage_time_s: float | None = None
    first_when_yes_time_s: float | None = None
    gaze_switch_count: int = 0
    last_dominant_gaze_target: str | None = None
    dwell_by_target: dict[str, float] = field(default_factory=dict)
    initial_rel_wrists: dict[str, np.ndarray] = field(default_factory=dict)
    standby_retract_triggered: dict[str, bool] = field(default_factory=lambda: {"arm_a": False, "arm_b": False})
    inter_arm_shield_holds: int = 0
    gaze_history: list[dict[str, Any]] = field(default_factory=list)
    arms: dict[str, ArmEpisodicState] = field(
        default_factory=lambda: {
            "arm_a": ArmEpisodicState("arm_a"),
            "arm_b": ArmEpisodicState("arm_b"),
        }
    )
