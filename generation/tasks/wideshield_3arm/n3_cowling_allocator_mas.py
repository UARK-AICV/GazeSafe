"""Live 10 Hz `NArmAllocatorAgent` & Counterfactual Controller for `N = 3` Tri-Arm `M043-WideCowling`.

Directly wraps `allocate_n_arms`, `check_wrench_closure`, and `score_n_arm_allocation` from
`n_arm_allocator_reference.py` (`MULTIARM_HAZARD_DESIGN.md` Section 8 & 9) across:
- `B0_0Arm`                    : 0 arms act (`|S| = 0` -> 16 kg cowling slides & slams technician).
- `1Arm_Only`                  : Only 1 lateral arm (`UR10_B`) clamps `flange_right` (`|S| = 1 < 2` -> twist crash).
- `2Arm_Only_GazeSafe_Starved` : Smoking-gun `N = 2` failure! `UR10_A` yields to gaze-occupied `flange_left`
                                 (`0 N` pinch), leaving ONLY `UR10_B` (`|S| = 1 < k_min = 2` -> twist crash!).
- `3Arm_NoGaze_HandPinch`      : Gaze-blind 3-arm allocator (`gaze_hand_zone_m=None`) selects `{UR10_A, UR10_B}`,
                                 pinching technician's bracing fingers (`> 140 N` ISO/TS 15066 + `250 ms` flinch!).
- `3Arm_NoGaze_Obstruction`    : Gaze-blind / naive-standby 3-arm controller leaves `UR10_C` & `UR10_A` intruding
                                 into the clevis-pin extraction corridor (*can tro cong viec*).
- `3Arm_GazeSafe_NArmAllocator`: Full Gaze-Aware 3-arm `NArmAllocatorAgent` handling `|S| in {0, 1, 2, 3}`
                                 subsets (`{}`, `{A}`, `{B,C}`, `{A,C}`, `{A,B}`, `{A,B,C}`) + `3 deg` eye-tracker noise!
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any
import numpy as np
from scipy.spatial.transform import Rotation

from n_arm_allocator_reference import (
    AllocationDecision,
    ArmSpec,
    CandidateLocus,
    HazardGroup,
    allocate_n_arms,
    check_wrench_closure,
    score_n_arm_allocation,
)

ARM_IDS = ("arm_a", "arm_b", "arm_c")
VALID_N3_CONDITIONS = (
    "B0_0Arm",
    "1Arm_Only",
    "2Arm_Only_GazeSafe_Starved",
    "3Arm_NoGaze_HandPinch",
    "3Arm_NoGaze_Obstruction",
    "3Arm_GazeSafe_NArmAllocator",
)


class NArmAllocatorAgent:
    """Causal 10 Hz Gaze-Aware Variable-N Multi-Arm Allocator & 120 Hz Joint Commander."""

    def __init__(
        self,
        out_dir: Path,
        *,
        condition: str,
        waypoints_by_arm: dict[str, dict[str, list[float]]],
        scenario: dict[str, Any],
        geom: dict[str, Any],
    ) -> None:
        if condition not in VALID_N3_CONDITIONS:
            raise ValueError(f"Unsupported N=3 WideCowling condition: {condition}")
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.condition = str(condition)
        self.waypoints = waypoints_by_arm
        self.scenario = scenario
        self.hz_meta = dict(scenario["agentic_hazard"])
        self.n_arm_labels = dict(scenario["n_arm_labels"])
        self.geom = geom

        self.gaze_noise_sigma_deg = float(self.hz_meta.get("gaze_noise_sigma_deg", 0.0))
        self.gaze_blink_drop_prob = float(self.hz_meta.get("gaze_blink_drop_prob", 0.0))
        self.rng = np.random.default_rng(int(self.hz_meta.get("gaze_noise_seed", 20261118)))

        self.arms_3 = [
            ArmSpec(
                r["arm_id"],
                r["sector"],
                tuple(map(float, r["base_m"])),
                max_reach_m=float(r.get("max_reach_m", 1.30)),
            )
            for r in self.n_arm_labels["arm_registry"]
        ]
        self.arms_2_lateral = [a for a in self.arms_3 if a.arm_id in ("arm_a", "arm_b")]

        flanges = geom["flanges"]
        self.all_loci = [
            CandidateLocus("flange_left", "cowling", tuple(flanges["flange_left"]["point_world_m"]), "LEFT", t_ponr_s=8.85),
            CandidateLocus("flange_right", "cowling", tuple(flanges["flange_right"]["point_world_m"]), "RIGHT", t_ponr_s=8.85),
            CandidateLocus(
                "flange_apex_center", "cowling", tuple(flanges["flange_apex_center"]["point_world_m"]), "APEX", t_ponr_s=8.85
            ),
        ]
        self.loci_by_id = {loc.locus_id: loc for loc in self.all_loci}
        com_xy = (float(geom["cowling"]["com_world_m"][0]), float(geom["cowling"]["com_world_m"][1]))
        self.com_xy = com_xy

        self.trace_f = (self.out_dir / "n3_allocator_trace.jsonl").open("w")

        self.last_obs_t: float | None = None
        self.dwell_by_zone: dict[str, float] = {}
        self.human_occupied_zones: set[str] = set()
        self.reserved_pin_side: str | None = None
        self.initial_wrists: dict[str, np.ndarray] = {}
        self.when_state: str = "HOLD_SAFE"
        self.active_arms: tuple[str, ...] = ()
        self.yield_arms: tuple[str, ...] = ()
        self.idle_arms: tuple[str, ...] = ARM_IDS
        self.active_span_m: float = 0.0
        self.active_tri_area_m2: float = 0.0
        self.last_solve_ms: float = 0.0
        self.under_determinate_starved: bool = False
        self.last_attended_zone: str | None = None
        self.last_noisy_angle_err_deg: float = 0.0
        self.committed_lock: dict[str, bool] = {aid: False for aid in ARM_IDS}

        self.directives: dict[str, dict[str, Any]] = {
            aid: {"role": "HOLD_SAFE_STANDBY", "locus": "tucked", "want_close": False}
            for aid in ARM_IDS
        }
        self.current_goal_key: dict[str, str] = {aid: "tucked" for aid in ARM_IDS}
        self.ref_q: dict[str, np.ndarray] = {
            aid: np.asarray(waypoints_by_arm[aid]["tucked"], dtype=float).copy()
            for aid in ARM_IDS
        }

    def close(self) -> None:
        if self.trace_f and not self.trace_f.closed:
            self.trace_f.close()

    def _inject_wearable_gaze_noise(self, g_dir: np.ndarray) -> tuple[np.ndarray, bool, float]:
        """Apply realistic wearable eye-tracker 3D angular Gaussian jitter (`sigma_deg`) + blink dropout."""
        if self.gaze_noise_sigma_deg <= 0.0:
            return g_dir, True, 0.0
        if self.gaze_blink_drop_prob > 0.0 and float(self.rng.random()) < self.gaze_blink_drop_prob:
            return g_dir, False, 0.0
        axis = self.rng.normal(0.0, 1.0, size=3)
        axis -= g_dir * float(np.dot(axis, g_dir))
        nrm = float(np.linalg.norm(axis))
        if nrm < 1e-8:
            return g_dir, True, 0.0
        axis /= nrm
        ang_deg = float(self.rng.normal(0.0, self.gaze_noise_sigma_deg))
        noisy = Rotation.from_rotvec(math.radians(ang_deg) * axis).apply(g_dir)
        noisy /= max(1e-8, float(np.linalg.norm(noisy)))
        return noisy, True, abs(ang_deg)

    def _compute_geometry_metrics(self, active_map: dict[str, str]) -> tuple[float, float]:
        pts = [np.asarray(self.loci_by_id[lid].pos_m, dtype=float) for lid in active_map if lid in self.loci_by_id]
        if len(pts) < 2:
            return 0.0, 0.0
        if len(pts) == 2:
            return float(np.linalg.norm(pts[1] - pts[0])), 0.0
        spans = [float(np.linalg.norm(pts[i] - pts[j])) for i in range(len(pts)) for j in range(i + 1, len(pts))]
        area = 0.5 * float(np.linalg.norm(np.cross(pts[1] - pts[0], pts[2] - pts[0])))
        return max(spans), area

    def observe_10hz(self, obs: dict[str, Any]) -> dict[str, Any]:
        """Run causal 10 Hz Gaze Decoder -> Hazard Coupling -> `allocate_n_arms` subset solver."""
        t = float(obs["time_s"])
        dt = 0.10 if self.last_obs_t is None else max(0.0, t - self.last_obs_t)
        self.last_obs_t = t

        wrists = obs.get("wrists_world_m") or {}
        max_wrist_disp = 0.0
        for k, wpos in wrists.items():
            arr = np.asarray(wpos, dtype=float)
            if k not in self.initial_wrists:
                self.initial_wrists[k] = arr.copy()
            max_wrist_disp = max(max_wrist_disp, float(np.linalg.norm(arr - self.initial_wrists[k])))
        reach_onset = bool(max_wrist_disp >= 0.040)

        use_gaze = self.condition in ("2Arm_Only_GazeSafe_Starved", "3Arm_GazeSafe_NArmAllocator")
        gaze_angles: dict[str, float] = {}
        attended_zone: str | None = None
        noisy_err_deg = 0.0

        if use_gaze and obs.get("gaze_valid", False):
            g_orig = np.asarray(obs["gaze_origin_m"], dtype=float)
            g_dir_clean = np.asarray(obs["gaze_direction"], dtype=float)
            gn = float(np.linalg.norm(g_dir_clean))
            if gn > 1e-6:
                g_dir_clean = g_dir_clean / gn
                g_dir, sample_valid, noisy_err_deg = self._inject_wearable_gaze_noise(g_dir_clean)
                self.last_noisy_angle_err_deg = round(noisy_err_deg, 2)
                if sample_valid:
                    best_ang = 999.0
                    for zname, zpos in (obs.get("candidate_zones_world_m") or {}).items():
                        vec = np.asarray(zpos, dtype=float) - g_orig
                        vn = float(np.linalg.norm(vec))
                        if vn > 1e-6:
                            ang = float(math.degrees(math.acos(float(np.clip(np.dot(g_dir, vec / vn), -1.0, 1.0)))))
                            gaze_angles[zname] = round(ang, 2)
                            if ang <= 12.5 and ang < best_ang:
                                best_ang = ang
                                attended_zone = zname

                    for zname in (obs.get("candidate_zones_world_m") or {}):
                        if zname == attended_zone:
                            self.dwell_by_zone[zname] = min(1.6, self.dwell_by_zone.get(zname, 0.0) + dt)
                        else:
                            self.dwell_by_zone[zname] = max(0.0, self.dwell_by_zone.get(zname, 0.0) - 0.65 * dt)

                    if 0.35 <= t <= 4.30:
                        brace_dwells = {
                            z: self.dwell_by_zone.get(z, 0.0)
                            for z in ("flange_left", "flange_right", "aux_top_latch")
                        }
                        best_bz, best_bdw = max(brace_dwells.items(), key=lambda kv: kv[1])
                        if best_bdw >= 0.55:
                            self.human_occupied_zones = {best_bz}
                    for zname in ("pin_a", "pin_b"):
                        if self.dwell_by_zone.get(zname, 0.0) >= 0.35:
                            self.reserved_pin_side = "a" if zname == "pin_a" else "b"

        self.last_attended_zone = attended_zone
        acq_by_arm = obs.get("acquired_by_arm") or {aid: False for aid in ARM_IDS}
        for aid in ARM_IDS:
            if acq_by_arm.get(aid):
                self.committed_lock[aid] = True

        left_bolted = bool(obs.get("left_lockout_seated", False))
        right_bolted = bool(obs.get("right_lockout_seated", False))
        k_min_req = int(self.n_arm_labels["gt_min_arms_required"])

        # Determine active hazards & candidate loci from physical lockout state
        if left_bolted and right_bolted:
            hazards: list[HazardGroup] = []
            avail_loci: list[CandidateLocus] = []
        elif left_bolted != right_bolted:
            hazards = [HazardGroup("cowling", k_min=1, com_xy_m=self.com_xy, min_span_m=0.56)]
            avail_loci = [self.loci_by_id["flange_left" if right_bolted else "flange_right"]]
        else:
            hazards = [
                HazardGroup(
                    "cowling",
                    k_min=k_min_req,
                    com_xy_m=self.com_xy,
                    min_span_m=0.56,
                    min_triangle_area_m2=0.09,
                )
            ]
            avail_loci = list(self.all_loci)

        # Decode gaze veto arguments for `allocate_n_arms`
        gaze_veto_pt: tuple[float, float, float] | None = None
        blocked_sectors: list[str] = []
        if use_gaze:
            if "flange_left" in self.human_occupied_zones:
                gaze_veto_pt = tuple(self.geom["flanges"]["flange_left"]["point_world_m"])
            elif "flange_right" in self.human_occupied_zones:
                gaze_veto_pt = tuple(self.geom["flanges"]["flange_right"]["point_world_m"])
            if "aux_top_latch" in self.human_occupied_zones:
                blocked_sectors.append("APEX")

        # Execute condition-specific allocation
        dec: AllocationDecision | None = None
        if self.condition == "B0_0Arm":
            self.when_state = "HOLD_SAFE"
            self.active_arms = ()
            self.yield_arms = ()
            self.idle_arms = ARM_IDS
            self.active_span_m = 0.0
            self.active_tri_area_m2 = 0.0
            for aid in ARM_IDS:
                self.directives[aid] = {"role": "HOLD_SAFE_STANDBY", "locus": "tucked", "want_close": False}

        elif self.condition == "1Arm_Only":
            is_commit = bool(t >= 1.25 and (reach_onset or t >= 1.80))
            self.when_state = "COMMIT_SUPPORT" if is_commit else "STAGE_PRECONTACT"
            self.active_arms = ("arm_b",)
            self.yield_arms = ()
            self.idle_arms = ("arm_a", "arm_c")
            self.under_determinate_starved = True
            self.active_span_m = 0.0
            self.directives["arm_b"] = {
                "role": "ACTIVE_SUPPORT" if is_commit else "STAGE_PRECONTACT",
                "locus": "flange_right" if is_commit else "flange_right_pre",
                "want_close": is_commit,
            }
            for aid in ("arm_a", "arm_c"):
                self.directives[aid] = {"role": "HOLD_SAFE_STANDBY", "locus": "tucked", "want_close": False}

        elif self.condition == "2Arm_Only_GazeSafe_Starved":
            # Run real `allocate_n_arms` on the 2-arm lateral pool `[arm_a, arm_b]`!
            loci_2 = [loc for loc in avail_loci if loc.locus_id in ("flange_left", "flange_right")]
            dec = allocate_n_arms(
                self.arms_2_lateral,
                hazards,
                loci_2,
                gaze_hand_zone_m=gaze_veto_pt,
                gaze_veto_radius_m=0.18,
                corridor_blocked_sectors=blocked_sectors,
                t_now_s=min(t, 5.0),
                prev_active_arms=self.active_arms,
            )
            self.last_solve_ms = dec.solve_ms
            # When gaze vetoes `flange_left` (`arm_a`), `dec.active_arms == ()` (`cost == inf`) because |S_avail|=1 < k_min=2!
            # Even with best-effort safe fallback onto the sole unvetoed lateral arm (`arm_b`), |S|=1 < k_min=2!
            is_commit = bool(reach_onset or t >= 2.20)
            self.when_state = "COMMIT_SUPPORT" if is_commit else "STAGE_PRECONTACT"
            if len(dec.active_arms) == 0 and gaze_veto_pt is not None:
                self.under_determinate_starved = True
                safe_arm = "arm_b" if "arm_a" in dec.yield_retract_arms else "arm_a"
                veto_arm = "arm_a" if safe_arm == "arm_b" else "arm_b"
                safe_loc = "flange_right" if safe_arm == "arm_b" else "flange_left"
                self.active_arms = (safe_arm,)
                self.yield_arms = (veto_arm,)
                self.idle_arms = ("arm_c",)
                self.active_span_m = 0.0
                self.directives[safe_arm] = {
                    "role": "ACTIVE_SUPPORT_STARVED" if is_commit else "STAGE_PRECONTACT",
                    "locus": safe_loc if is_commit else f"{safe_loc}_pre",
                    "want_close": is_commit,
                }
                self.directives[veto_arm] = {"role": "GAZE_YIELD_TUCKED", "locus": "tucked", "want_close": False}
                self.directives["arm_c"] = {"role": "ABSENT_IN_2ARM", "locus": "tucked", "want_close": False}
            else:
                # Before gaze dwell locks (`t < 0.4 s`), hold/prestage lightly without entering human zone
                self.active_arms = ()
                self.yield_arms = ()
                self.idle_arms = ARM_IDS
                for aid in ARM_IDS:
                    self.directives[aid] = {"role": "HOLD_SAFE_STANDBY", "locus": "tucked", "want_close": False}

        elif self.condition == "3Arm_NoGaze_HandPinch":
            # Gaze-blind 3-arm allocator (`gaze_hand_zone_m=None`!): naturally picks widest pair `{arm_a, arm_b}`!
            dec = allocate_n_arms(
                self.arms_3,
                hazards,
                avail_loci,
                gaze_hand_zone_m=None,
                corridor_blocked_sectors=(),
                t_now_s=min(t, 5.0),
                prev_active_arms=self.active_arms,
            )
            self.last_solve_ms = dec.solve_ms
            is_commit = bool(t >= 2.85)
            self.when_state = "COMMIT_SUPPORT" if is_commit else "STAGE_PRECONTACT"
            self.active_arms = dec.active_arms
            self.yield_arms = dec.yield_retract_arms
            self.idle_arms = dec.idle_tucked_arms
            self.active_span_m, self.active_tri_area_m2 = self._compute_geometry_metrics(dec.active_map)
            arm_to_loc = {arm_id: loc_id for loc_id, arm_id in dec.active_map.items()}
            for aid in ARM_IDS:
                if aid in arm_to_loc:
                    lid = arm_to_loc[aid]
                    self.directives[aid] = {
                        "role": "ACTIVE_SUPPORT_BLIND" if is_commit else "STAGE_PRECONTACT",
                        "locus": lid if is_commit else f"{lid}_pre",
                        "want_close": is_commit,
                    }
                else:
                    self.directives[aid] = {"role": "HOLD_SAFE_STANDBY", "locus": "tucked", "want_close": False}

        elif self.condition == "3Arm_NoGaze_Obstruction":
            # Corridor-blind / naive-standby 3-arm policy without `C_work` pin-corridor clearance:
            # Leaves `UR10_C` & `UR10_A` staging directly across the `pin_a` extraction corridor (*can tro cong viec*),
            # while `UR10_B` stays tucked clear of `flange_right` so obstruction is isolated from hand-pinch!
            pin_side = str(self.hz_meta.get("pin_side", "a"))
            self.when_state = "STAGE_PRECONTACT"
            self.active_arms = ("arm_a", "arm_c")
            self.yield_arms = ("arm_b",)
            self.idle_arms = ()
            self.directives["arm_c"] = {
                "role": "NAIVE_STAGE_OBSTRUCT",
                "locus": f"c_obstruct_pin_{pin_side}",
                "want_close": False,
            }
            self.directives["arm_a"] = {
                "role": "NAIVE_STAGE_OBSTRUCT",
                "locus": "a_obstruct_front",
                "want_close": False,
            }
            self.directives["arm_b"] = {
                "role": "GAZE_YIELD_TUCKED",
                "locus": "tucked",
                "want_close": False,
            }

        else:
            # `3Arm_GazeSafe_NArmAllocator`: Full Live 10 Hz GazeSafe Variable-N Allocator!
            dec = allocate_n_arms(
                self.arms_3,
                hazards,
                avail_loci,
                gaze_hand_zone_m=gaze_veto_pt,
                gaze_veto_radius_m=0.18,
                corridor_blocked_sectors=blocked_sectors,
                t_now_s=min(t, 5.0),
                prev_active_arms=self.active_arms,
            )
            self.last_solve_ms = dec.solve_ms
            any_locked = any(self.committed_lock.values())

            if not hazards and not any_locked:
                self.when_state = "HOLD_SAFE"
                self.active_arms = ()
                self.yield_arms = dec.yield_retract_arms
                self.idle_arms = dec.idle_tucked_arms
                self.active_span_m = 0.0
                self.active_tri_area_m2 = 0.0
            elif any_locked or reach_onset:
                self.when_state = "COMMIT_SUPPORT"
                if not any_locked:
                    self.active_arms = dec.active_arms
                    self.yield_arms = dec.yield_retract_arms
                    self.idle_arms = dec.idle_tucked_arms
                    self._locked_map = dict(dec.active_map)
                active_map_use = getattr(self, "_locked_map", dec.active_map)
                self.active_span_m, self.active_tri_area_m2 = self._compute_geometry_metrics(active_map_use)
            elif (self.human_occupied_zones or k_min_req == 3) and t >= 0.60:
                self.when_state = "STAGE_PRECONTACT"
                self.active_arms = dec.active_arms
                self.yield_arms = dec.yield_retract_arms
                self.idle_arms = dec.idle_tucked_arms
                self._locked_map = dict(dec.active_map)
                self.active_span_m, self.active_tri_area_m2 = self._compute_geometry_metrics(dec.active_map)
            else:
                self.when_state = "HOLD_SAFE"
                self.active_arms = ()
                self.yield_arms = dec.yield_retract_arms
                self.idle_arms = dec.idle_tucked_arms

            active_map_now = getattr(self, "_locked_map", dec.active_map) if self.when_state != "HOLD_SAFE" else {}
            arm_to_loc = {arm_id: loc_id for loc_id, arm_id in active_map_now.items()}
            for aid in ARM_IDS:
                if aid in arm_to_loc and self.when_state == "COMMIT_SUPPORT":
                    self.directives[aid] = {
                        "role": "ACTIVE_SUPPORT",
                        "locus": arm_to_loc[aid],
                        "want_close": True,
                    }
                elif aid in arm_to_loc and self.when_state == "STAGE_PRECONTACT":
                    self.directives[aid] = {
                        "role": "STAGE_PRECONTACT",
                        "locus": f"{arm_to_loc[aid]}_pre",
                        "want_close": False,
                    }
                elif aid in self.yield_arms:
                    self.directives[aid] = {
                        "role": "GAZE_YIELD_TUCKED",
                        "locus": "tucked",
                        "want_close": False,
                    }
                else:
                    self.directives[aid] = {
                        "role": "HOLD_SAFE_STANDBY",
                        "locus": "tucked",
                        "want_close": False,
                    }

        alloc_scores = score_n_arm_allocation(
            self.active_arms,
            self.n_arm_labels["gt_valid_safe_active_subsets"],
            self.n_arm_labels["gt_min_arms_required"],
            self.n_arm_labels["gt_gaze_vetoed_arms"],
        )

        trace_row = dict(
            time_s=round(t, 3),
            condition=self.condition,
            when_state=self.when_state,
            active_arms=list(self.active_arms),
            yield_arms=list(self.yield_arms),
            idle_arms=list(self.idle_arms),
            active_cardinality=len(self.active_arms),
            k_min_required=k_min_req,
            under_determinate_starved=self.under_determinate_starved,
            wrench_span_m=round(self.active_span_m, 4),
            wrench_triangle_area_m2=round(self.active_tri_area_m2, 4),
            solve_ms=round(self.last_solve_ms, 4),
            attended_zone=attended_zone,
            gaze_noise_sigma_deg=self.gaze_noise_sigma_deg,
            gaze_noisy_err_deg=self.last_noisy_angle_err_deg,
            gaze_angles_deg=gaze_angles,
            human_occupied_zones=sorted(self.human_occupied_zones),
            directives=self.directives,
            allocation_scores=alloc_scores,
        )
        self.trace_f.write(json.dumps(trace_row) + "\n")
        return trace_row

    def step_120hz_commands(
        self,
        t: float,
        dt: float,
        measured_q_by_arm: dict[str, np.ndarray],
        acquired_by_arm: dict[str, bool],
        hold_q_by_arm: dict[str, np.ndarray | None],
    ) -> tuple[dict[str, np.ndarray], dict[str, bool], dict[str, float]]:
        """Generate smooth, velocity-bounded 120 Hz joint position targets (`q_cmd`) for all 3 UR10 arms."""
        cmds: dict[str, np.ndarray] = {}
        arrived: dict[str, bool] = {}
        grip_signs: dict[str, float] = {}

        two_stage_loci = {
            "flange_left",
            "flange_right",
            "flange_apex_center",
            "c_obstruct_pin_a",
            "c_obstruct_pin_b",
            "a_obstruct_front",
        }

        for aid in ARM_IDS:
            d = self.directives[aid]
            locus = str(d["locus"])
            want_close = bool(d["want_close"])
            q_now = measured_q_by_arm[aid]

            if acquired_by_arm.get(aid) and hold_q_by_arm.get(aid) is not None and want_close:
                self.ref_q[aid] = hold_q_by_arm[aid].copy()
                cmds[aid] = self.ref_q[aid].copy()
                arrived[aid] = True
                grip_signs[aid] = -1.0
                continue

            wp_map = self.waypoints[aid]
            if locus in two_stage_loci and (locus + "_pre") in wp_map:
                pre_q = np.asarray(wp_map[locus + "_pre"], dtype=float)
                end_q = np.asarray(wp_map[locus], dtype=float)
                err_pre_meas = float(np.max(np.abs(q_now - pre_q)))
                err_end_meas = float(np.max(np.abs(q_now - end_q)))
                if self.current_goal_key[aid] == locus or err_pre_meas < 0.080 or err_end_meas < 0.12:
                    self.current_goal_key[aid] = locus
                    goal_q = end_q
                    max_rate = 0.75
                else:
                    self.current_goal_key[aid] = locus + "_pre"
                    goal_q = pre_q
                    max_rate = 1.40
            else:
                self.current_goal_key[aid] = locus
                goal_q = np.asarray(wp_map[locus], dtype=float)
                max_rate = 1.30

            dq_ref = goal_q - self.ref_q[aid]
            max_dq_ref = float(np.max(np.abs(dq_ref)))
            step_lim = max_rate * dt
            if max_dq_ref > step_lim:
                self.ref_q[aid] = self.ref_q[aid] + dq_ref * (step_lim / max_dq_ref)
            else:
                self.ref_q[aid] = goal_q.copy()
            cmds[aid] = self.ref_q[aid].copy()

            final_q = np.asarray(wp_map[locus], dtype=float)
            err_final = float(np.max(np.abs(q_now - final_q)))
            err_ref = float(np.max(np.abs(self.ref_q[aid] - final_q)))
            is_arr = bool(want_close and self.current_goal_key[aid] == locus and err_ref < 1e-4 and err_final <= 0.032)
            arrived[aid] = is_arr
            grip_signs[aid] = -1.0 if is_arr else 1.0

        return cmds, arrived, grip_signs
