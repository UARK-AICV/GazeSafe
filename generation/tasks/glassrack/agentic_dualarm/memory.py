"""Dual-Arm Episodic Safety Memory for GazeSafe-DualArm."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import numpy as np


@dataclass
class ArmEpisodicState:
    arm_id: str  # "arm_a" or "arm_b"
    q_attentive_ready: np.ndarray | None = None
    q_tucked_safe: np.ndarray | None = None
    role: str = "HOLD_SAFE_STANDBY"  # "ACTIVE_SUPPORT" | "STAGE_PRECONTACT" | "ACTIVE_RETRACT_CLEAR" | "HOLD_SAFE_STANDBY"
    where_target: str | None = None
    committed_support_lock: bool = False
    committed_support_target: str | None = None
    curobo_cached_path: np.ndarray | None = None
    curobo_cached_goal_key: str | None = None
    curobo_cursor: int = 0
    consecutive_shield_holds: int = 0
    total_shield_rejections: int = 0
    total_curobo_replans: int = 0
    witnesses: list[dict[str, Any]] = field(default_factory=list)

    def record_witness(self, time_s: float, reason: str, details: dict[str, Any]) -> None:
        self.consecutive_shield_holds += 1
        self.total_shield_rejections += 1
        self.witnesses.append({"time_s": round(float(time_s), 4), "reason": reason, **details})

    def clear_hold_streak(self) -> None:
        self.consecutive_shield_holds = 0


@dataclass
class DualArmSafetyMemory:
    setting: str
    condition: str
    last_time_s: float | None = None
    initial_wrist_positions: dict[str, np.ndarray] = field(default_factory=dict)
    initial_hand_dist: float | None = None
    dwell_by_target: dict[str, float] = field(default_factory=dict)
    last_dominant_gaze_target: str | None = None
    latched_manip_target: str | None = None
    gaze_switch_count: int = 0
    gaze_switch_events: list[dict[str, Any]] = field(default_factory=list)
    gaze_history: list[dict[str, Any]] = field(default_factory=list)

    when_state: str = "HOLD_SAFE"
    first_when_yes_time_s: float | None = None
    first_stage_time_s: float | None = None
    where_target: str | None = None
    which_arm: str = "NONE"  # "NONE" | "arm_a" | "arm_b" | "both"

    inter_arm_shield_holds: int = 0
    standby_retract_triggered: dict[str, bool] = field(default_factory=lambda: {"arm_a": False, "arm_b": False})
    arms: dict[str, ArmEpisodicState] = field(
        default_factory=lambda: {
            "arm_a": ArmEpisodicState(arm_id="arm_a"),
            "arm_b": ArmEpisodicState(arm_id="arm_b"),
        }
    )
