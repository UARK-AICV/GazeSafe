"""Step-1B GazeIntentAgent for Expert Demonstration Generation (`10 Hz` Causal Decoder).

Decodes:
1. Upcoming hand door-edge brace height (`low_brace` `z = 1.28 m` vs `high_brace` `z = 1.62 m`) during the
   grounded symmetrical walk-in (`t in [0.55, 2.80] s`, `> 1.5 s` early ocular fixation before hands lift!).
2. Manipulation (`pelvis_y > -1.24 m` approaching cabinet + early door-edge fixation) vs Walk-In Inspection
   (`V0-InspectWalk`, staying behind the `y = -1.20 m` OSHA floor boundary line).
"""
from __future__ import annotations

import math
from typing import Any
import numpy as np

from .memory import DualArmSafetyMemory


class DualArmGazeIntentAgent:
    def __init__(
        self,
        *,
        use_gaze: bool = True,
        cone_half_angle_deg: float = 18.0,
        min_dwell_s: float = 0.25,
        rel_reach_threshold_m: float = 0.095,
    ) -> None:
        self.use_gaze = bool(use_gaze)
        self.cone_half_angle_deg = float(cone_half_angle_deg)
        self.min_dwell_s = float(min_dwell_s)
        self.rel_reach_threshold_m = float(rel_reach_threshold_m)

    def step(self, obs: dict[str, Any], mem: DualArmSafetyMemory) -> dict[str, Any]:
        t = float(obs["time_s"])
        dt = 0.1 if mem.last_time_s is None else max(0.0, t - mem.last_time_s)
        mem.last_time_s = t

        targets: dict[str, list[float]] = obs.get("candidate_targets_world_m") or {}
        wrists: dict[str, list[float]] = obs.get("wrists_world_m") or {}
        pelvis = np.asarray(obs.get("pelvis_world_m") or [0.0, -1.05, 0.92], dtype=float)

        max_rel_wrist_disp = 0.0
        for side, wpos in wrists.items():
            rel_w = np.asarray(wpos, dtype=float) - pelvis
            if side not in mem.initial_rel_wrists:
                mem.initial_rel_wrists[side] = rel_w.copy()
            disp = float(np.linalg.norm(rel_w - mem.initial_rel_wrists[side]))
            if math.isfinite(disp):
                max_rel_wrist_disp = max(max_rel_wrist_disp, disp)

        reach_onset = bool(max_rel_wrist_disp >= self.rel_reach_threshold_m and float(pelvis[1]) > -1.18)
        in_manip_aisle = bool(float(pelvis[1]) > -1.22)

        drawer_pt = np.asarray(targets.get("central_drawer") or [0.0, -0.34, 1.08], dtype=float)
        min_wrist_to_drawer = min(
            (float(np.linalg.norm(np.asarray(w, dtype=float) - drawer_pt)) for w in wrists.values()),
            default=9.9,
        )

        attended_target: str | None = None
        gaze_angles_deg: dict[str, float] = {}
        if self.use_gaze and obs.get("gaze_valid", False):
            g_orig = np.asarray(obs["gaze_origin_m"], dtype=float)
            g_dir = np.asarray(obs["gaze_direction"], dtype=float)
            gn = float(np.linalg.norm(g_dir))
            if gn > 1e-8:
                g_dir = g_dir / gn
                best_ang = 999.0
                best_name = None
                for tname, tpos in targets.items():
                    vec = np.asarray(tpos, dtype=float) - g_orig
                    vn = float(np.linalg.norm(vec))
                    if vn > 1e-6:
                        cos_a = float(np.clip(np.dot(g_dir, vec / vn), -1.0, 1.0))
                        ang = float(math.degrees(math.acos(cos_a)))
                        gaze_angles_deg[tname] = round(ang, 2)
                        if ang <= self.cone_half_angle_deg and ang < best_ang:
                            best_ang = ang
                            best_name = tname
                for tname in targets:
                    if tname == best_name:
                        mem.dwell_by_target[tname] = min(1.50, mem.dwell_by_target.get(tname, 0.0) + dt)
                    else:
                        mem.dwell_by_target[tname] = max(0.0, mem.dwell_by_target.get(tname, 0.0) - 0.55 * dt)
                if best_name is not None and mem.dwell_by_target.get(best_name, 0.0) >= self.min_dwell_s:
                    attended_target = best_name

        if attended_target is not None:
            if mem.last_dominant_gaze_target is not None and attended_target != mem.last_dominant_gaze_target:
                mem.gaze_switch_count += 1
            mem.last_dominant_gaze_target = attended_target
            if attended_target in ("left_low_edge", "right_low_edge"):
                mem.decoded_hand_zone = "low_brace"
            elif attended_target in ("left_high_edge", "right_high_edge"):
                mem.decoded_hand_zone = "high_brace"

        intent = "IDLE"
        confidence = 0.0
        trigger_mode = "none"

        if mem.latched_drawer_intent:
            intent = "MANIPULATE"
            confidence = 0.96
            trigger_mode = "latched_bimanual_drawer_extraction"
        elif self.use_gaze:
            if (in_manip_aisle and mem.decoded_hand_zone is not None and t >= 0.95) or reach_onset or min_wrist_to_drawer <= 0.22:
                intent = "MANIPULATE"
                confidence = 0.93
                trigger_mode = "early_walkin_gaze_door_edge" if not reach_onset else "gaze_plus_bimanual_reach"
                mem.latched_drawer_intent = True
            elif attended_target is not None:
                intent = "INSPECT"
                confidence = 0.40
                trigger_mode = f"visual_inspection_only:{attended_target}"
        else:
            if reach_onset or min_wrist_to_drawer <= 0.22:
                intent = "MANIPULATE"
                confidence = 0.85
                trigger_mode = "gaze_blind_reactive_reach"
                mem.latched_drawer_intent = True

        out = {
            "time_s": round(t, 4),
            "use_gaze": self.use_gaze,
            "intent": intent,
            "target": "central_drawer" if intent == "MANIPULATE" else attended_target,
            "decoded_hand_zone": mem.decoded_hand_zone,
            "confidence": round(confidence, 3),
            "trigger_mode": trigger_mode,
            "rel_wrist_disp_m": round(max_rel_wrist_disp, 4),
            "reach_onset": reach_onset,
            "gaze_angles_deg": gaze_angles_deg,
            "dwell_by_target_s": {k: round(v, 3) for k, v in mem.dwell_by_target.items()},
        }
        mem.gaze_history.append(out)
        return out
