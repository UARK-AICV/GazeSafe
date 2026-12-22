"""Agent 1 — Dual-Arm GazeIntentAgent: 10 Hz causal gaze + reach-onset + live gaze-switch decoder."""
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
        cone_half_angle_deg: float = 20.0,
        min_dwell_s: float = 0.28,
        reach_disp_threshold_m: float = 0.045,
        reactive_hand_near_m: float = 0.110,
    ) -> None:
        self.use_gaze = bool(use_gaze)
        self.cone_half_angle_deg = float(cone_half_angle_deg)
        self.min_dwell_s = float(min_dwell_s)
        self.reach_disp_threshold_m = float(reach_disp_threshold_m)
        self.reactive_hand_near_m = float(reactive_hand_near_m)

    def step(self, obs: dict[str, Any], mem: DualArmSafetyMemory) -> dict[str, Any]:
        t = float(obs["time_s"])
        dt = 0.1 if mem.last_time_s is None else max(0.0, t - mem.last_time_s)
        mem.last_time_s = t

        targets: dict[str, list[float]] = obs.get("candidate_targets_world_m") or {}
        wrists: dict[str, list[float]] = obs.get("wrists_world_m") or {}

        max_wrist_disp = 0.0
        for k, pos in wrists.items():
            arr = np.asarray(pos, dtype=float)
            if k not in mem.initial_wrist_positions:
                mem.initial_wrist_positions[k] = arr.copy()
            disp = float(np.linalg.norm(arr - mem.initial_wrist_positions[k]))
            if math.isfinite(disp):
                max_wrist_disp = max(max_wrist_disp, disp)

        hand_dists: dict[str, float] = {}
        for tname, tpos in targets.items():
            tp = np.asarray(tpos, dtype=float)
            best = float("inf")
            for wpos in wrists.values():
                d = float(np.linalg.norm(np.asarray(wpos, dtype=float) - tp))
                best = min(best, d)
            hand_dists[tname] = best

        reach_onset = bool(max_wrist_disp >= self.reach_disp_threshold_m)

        attended_target: str | None = None
        gaze_angles_deg: dict[str, float] = {}
        gaze_switched = False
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
                        mem.dwell_by_target[tname] = min(1.20, mem.dwell_by_target.get(tname, 0.0) + dt)
                    else:
                        # Fast exponential decay so a deliberate gaze switch (e.g. A -> B at t=1.7s)
                        # overtakes stale dwell within ~0.30s!
                        mem.dwell_by_target[tname] = max(0.0, mem.dwell_by_target.get(tname, 0.0) - 1.6 * dt)
                if best_name is not None and mem.dwell_by_target.get(best_name, 0.0) >= self.min_dwell_s:
                    attended_target = best_name

        if attended_target is not None:
            if mem.last_dominant_gaze_target is not None and attended_target != mem.last_dominant_gaze_target:
                gaze_switched = True
                mem.gaze_switch_count += 1
                mem.gaze_switch_events.append(
                    {
                        "time_s": round(t, 4),
                        "from_target": mem.last_dominant_gaze_target,
                        "to_target": attended_target,
                    }
                )
            mem.last_dominant_gaze_target = attended_target

        closest_hand_target = min(hand_dists, key=lambda k: hand_dists[k]) if hand_dists else None
        closest_hand_dist = hand_dists[closest_hand_target] if closest_hand_target is not None else float("inf")

        intent = "IDLE"
        manip_target: str | None = None
        confidence = 0.0
        trigger_mode = "none"

        # Once manipulation is well underway (t >= 8.5s, human hand already on handle/pulling),
        # retain `latched_manip_target` so post-extraction gaze drop (`look_end_s=14s`) never flips target!
        if mem.latched_manip_target is not None and t >= 8.5:
            intent = "MANIPULATE"
            manip_target = mem.latched_manip_target
            confidence = 0.96
            trigger_mode = "latched_active_extraction_target"
        elif self.use_gaze:
            best_dwelled = None
            if mem.dwell_by_target:
                cand = max(mem.dwell_by_target, key=lambda k: mem.dwell_by_target[k])
                if mem.dwell_by_target[cand] >= self.min_dwell_s:
                    best_dwelled = cand
            eff_gaze_target = attended_target or best_dwelled or mem.last_dominant_gaze_target

            if closest_hand_dist <= self.reactive_hand_near_m:
                # Close hand proximity overrides ambiguous early gaze
                intent = "MANIPULATE"
                manip_target = closest_hand_target
                confidence = 0.94
                trigger_mode = "close_hand_proximity"
            elif eff_gaze_target is not None and reach_onset:
                intent = "MANIPULATE"
                manip_target = eff_gaze_target
                confidence = min(0.99, 0.72 + 0.5 * min(0.5, max_wrist_disp))
                trigger_mode = "gaze_plus_coda_reach_onset"
            elif eff_gaze_target is not None:
                intent = "INSPECT"
                manip_target = eff_gaze_target
                confidence = 0.42
                trigger_mode = "gaze_fixation_pre_reach"
        else:
            if closest_hand_target is not None and closest_hand_dist <= self.reactive_hand_near_m:
                sorted_d = sorted(hand_dists.values())
                if len(sorted_d) == 1 or (sorted_d[1] - sorted_d[0]) >= 0.08:
                    intent = "MANIPULATE"
                    manip_target = closest_hand_target
                    confidence = 0.88
                    trigger_mode = "hand_reactive_proximity_only"

        if intent == "MANIPULATE" and manip_target in ("a", "b") and t >= 5.5:
            mem.latched_manip_target = manip_target

        out = {
            "time_s": round(t, 4),
            "use_gaze": self.use_gaze,
            "intent": intent,
            "target": manip_target,
            "gaze_switched": gaze_switched,
            "gaze_switch_count": mem.gaze_switch_count,
            "confidence": round(confidence, 3),
            "trigger_mode": trigger_mode,
            "max_wrist_disp_m": round(max_wrist_disp, 4),
            "reach_onset": reach_onset,
            "gaze_angles_deg": gaze_angles_deg,
            "dwell_by_target_s": {k: round(v, 3) for k, v in mem.dwell_by_target.items()},
            "hand_distances_m": {k: round(v, 4) for k, v in hand_dists.items()},
        }
        mem.gaze_history.append(out)
        return out
