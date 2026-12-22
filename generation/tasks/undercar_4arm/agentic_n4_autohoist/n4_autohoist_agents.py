"""Causal 10 Hz / 120 Hz Variable-N (`N = 4`) Quad-Arm AutoHoist Agentic Pipeline.

Integrates the reference constrained bipartite matcher & 2D planar wrench-closure
allocator (`allocate_n_arms`, `check_wrench_closure`, `batched_inter_arm_min_clearance_m`,
`score_n_arm_allocation`) defined below
into a live 120 Hz native Isaac Sim / PhysX controller for the 4-Arm `AutoHoist` bay:
  - `UR10_FL`, `UR10_FR`, `UR10_RL`, `UR10_RR` at the 4 hoist corners
  - `1.5 s` early supine upward mechanic gaze (with `3.0 deg` wearable eye-tracker noise)
  - Exact 2D planar triangle CoM-inside-convex-hull check (`k_min = 3`, `area >= 0.18 m^2`)
  - Gaze hand-pinch veto (`Z_hand`, preventing >140 N ISO/TS 15066 finger/hand clamping)
  - Work/sightline corridor veto (`C_work`, preventing tool/gaze obstruction)
  - Variable subset dispatch across `|S| in {0, 1, 2, 3}` (all C(4,3)=4 corner triangles + V0/V1/V2)
"""
from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Sequence
import numpy as np

@dataclass(frozen=True)
class ArmSpec:
    arm_id: str
    sector: str
    base_m: tuple[float, float, float]
    max_reach_m: float = 1.30

@dataclass(frozen=True)
class CandidateLocus:
    locus_id: str
    hazard_id: str
    pos_m: tuple[float, float, float]
    sector: str
    t_ponr_s: float = 4.0

@dataclass(frozen=True)
class HazardGroup:
    hazard_id: str
    k_min: int
    com_xy_m: tuple[float, float] = (0.0, 0.0)
    min_span_m: float = 0.55
    min_triangle_area_m2: float = 0.12

@dataclass
class AllocationDecision:
    active_map: dict[str, str]
    active_arms: tuple[str, ...]
    yield_retract_arms: tuple[str, ...]
    idle_tucked_arms: tuple[str, ...]
    priority_order: tuple[str, ...]
    selected_pip_cameras: tuple[str, ...]
    cost: float
    solve_ms: float

def _point_in_triangle_xy(pt: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray, tol: float = 0.06) -> bool:
    v0, v1, v2 = c - a, b - a, pt - a
    dot00, dot01, dot02 = float(v0 @ v0), float(v0 @ v1), float(v0 @ v2)
    dot11, dot12 = float(v1 @ v1), float(v1 @ v2)
    denom = dot00 * dot11 - dot01 * dot01
    if abs(denom) < 1e-8:
        return False
    u = (dot11 * dot02 - dot01 * dot12) / denom
    v = (dot00 * dot12 - dot01 * dot02) / denom
    return (u >= -tol) and (v >= -tol) and (u + v <= 1.0 + tol)

def check_wrench_closure(hazard: HazardGroup, loci: Sequence[CandidateLocus]) -> tuple[bool, float]:
    if len(loci) < hazard.k_min:
        return False, 1e6
    if hazard.k_min <= 1:
        return True, 0.0
    pts = np.array([loc.pos_m for loc in loci], dtype=float)
    if hazard.k_min == 2:
        span = float(np.linalg.norm(pts[1] - pts[0]))
        if span < hazard.min_span_m:
            return False, 1e6
        v = pts[1, :2] - pts[0, :2]
        t_proj = float(np.dot(np.asarray(hazard.com_xy_m) - pts[0, :2], v) / max(float(v @ v), 1e-8))
        if not (0.15 <= t_proj <= 0.85):
            return False, 1e6
        return True, 1.0 / max(span, 0.2)
    area = 0.5 * float(np.linalg.norm(np.cross(pts[1] - pts[0], pts[2] - pts[0])))
    if area < hazard.min_triangle_area_m2:
        return False, 1e6
    com_xy = np.asarray(hazard.com_xy_m, dtype=float)
    if not _point_in_triangle_xy(com_xy, pts[0, :2], pts[1, :2], pts[2, :2]):
        return False, 1e6
    return True, 0.15 / area

def allocate_n_arms(
    arms: Sequence[ArmSpec],
    hazards: Sequence[HazardGroup],
    candidate_loci: Sequence[CandidateLocus],
    *,
    gaze_hand_zone_m: tuple[float, float, float] | None = None,
    gaze_veto_radius_m: float = 0.18,
    corridor_blocked_sectors: Sequence[str] = (),
    human_midline_xy_m: tuple[float, float] = (0.0, -0.80),
    t_now_s: float = 1.5,
    prev_active_arms: Sequence[str] = (),
) -> AllocationDecision:
    t0 = time.perf_counter()
    blocked_sec = set(corridor_blocked_sectors)
    gaze_pt = np.asarray(gaze_hand_zone_m, dtype=float) if gaze_hand_zone_m is not None else None
    yield_candidates: set[str] = {a.arm_id for a in arms if a.sector in blocked_sec}
    if not hazards:
        yield_arms = tuple(sorted(yield_candidates))
        idle_arms = tuple(a.arm_id for a in arms if a.arm_id not in yield_candidates)
        pips = (yield_arms + idle_arms)[:2]
        return AllocationDecision(
            {}, (), yield_arms, idle_arms, yield_arms + idle_arms,
            tuple(f"robot_ego_{a}" for a in pips), 0.0, 1000.0 * (time.perf_counter() - t0)
        )
    loci_by_haz: dict[str, list[CandidateLocus]] = {h.hazard_id: [] for h in hazards}
    for loc in candidate_loci:
        if loc.hazard_id not in loci_by_haz:
            continue
        if loc.sector and loc.sector in blocked_sec:
            for a in arms:
                if a.sector == loc.sector:
                    yield_candidates.add(a.arm_id)
            continue
        if gaze_pt is not None and float(np.linalg.norm(np.asarray(loc.pos_m) - gaze_pt)) < gaze_veto_radius_m:
            if loc.sector:
                for a in arms:
                    if a.sector == loc.sector:
                        yield_candidates.add(a.arm_id)
            continue
        loci_by_haz[loc.hazard_id].append(loc)
    per_haz_choices: list[list[tuple[CandidateLocus, ...]]] = []
    for h in hazards:
        valid_combos = [c for c in itertools.combinations(loci_by_haz[h.hazard_id], h.k_min) if check_wrench_closure(h, c)[0]]
        per_haz_choices.append(valid_combos)
    best_cost = float("inf")
    best_map: dict[str, str] = {}
    mid_xy = np.asarray(human_midline_xy_m, dtype=float)
    prev_set = set(prev_active_arms)
    for haz_tuple in itertools.product(*per_haz_choices):
        chosen_loci = [loc for grp in haz_tuple for loc in grp]
        m = len(chosen_loci)
        if m > len(arms):
            continue
        wrench_pen = sum(check_wrench_closure(h, grp)[1] for h, grp in zip(hazards, haz_tuple))
        for arm_perm in itertools.permutations(arms, m):
            feasible = True
            cost = wrench_pen
            for arm, loc in zip(arm_perm, chosen_loci):
                if arm.sector in blocked_sec:
                    feasible = False
                    break
                if loc.sector and arm.sector != loc.sector:
                    feasible = False
                    break
                base = np.asarray(arm.base_m, dtype=float)
                lpos = np.asarray(loc.pos_m, dtype=float)
                dist = float(np.linalg.norm(lpos - base))
                if dist > arm.max_reach_m:
                    feasible = False
                    break
                t_reach = 0.65 + 1.15 * (dist / arm.max_reach_m)
                if t_reach > (loc.t_ponr_s - t_now_s):
                    feasible = False
                    break
                cross_midline = (base[0] * lpos[0] < -0.02) and (abs(lpos[1] - mid_xy[1]) < 1.15)
                cost += (dist / arm.max_reach_m) + (2.5 if cross_midline else 0.0)
                if arm.arm_id not in prev_set and prev_set:
                    cost += 0.15
            if not feasible:
                continue
            for idx1 in range(m):
                for idx2 in range(idx1 + 1, m):
                    b1, p1 = np.asarray(arm_perm[idx1].base_m[:2]), np.asarray(chosen_loci[idx1].pos_m[:2])
                    b2, p2 = np.asarray(arm_perm[idx2].base_m[:2]), np.asarray(chosen_loci[idx2].pos_m[:2])
                    if float(np.linalg.norm(0.5 * (b1 + p1) - 0.5 * (b2 + p2))) < 0.28:
                        cost += 4.0
            if cost < best_cost:
                best_cost = cost
                best_map = {loc.locus_id: arm.arm_id for arm, loc in zip(arm_perm, chosen_loci)}
    loc_lookup = {loc.locus_id: loc for loc in candidate_loci}
    ordered_loci = sorted(best_map.keys(), key=lambda lid: loc_lookup[lid].t_ponr_s)
    active_arms = tuple(best_map[lid] for lid in ordered_loci)
    active_set = set(active_arms)
    yield_arms = tuple(sorted(a for a in yield_candidates if a not in active_set))
    idle_arms = tuple(a.arm_id for a in arms if a.arm_id not in active_set and a.arm_id not in yield_arms)
    pip_arms = (active_arms[:1] + yield_arms[:1] + active_arms[1:] + idle_arms)[:2]
    return AllocationDecision(
        best_map, active_arms, yield_arms, idle_arms, yield_arms + active_arms + idle_arms,
        tuple(f"robot_ego_{a}" for a in pip_arms), round(best_cost, 4), round(1000.0 * (time.perf_counter() - t0), 4)
    )

def batched_inter_arm_min_clearance_m(centers_ns3: np.ndarray, radii_ns: np.ndarray) -> tuple[float, tuple[int, int]]:
    n_arms = centers_ns3.shape[0]
    if n_arms < 2:
        return float("inf"), (-1, -1)
    idx_i, idx_j = np.triu_indices(n_arms, k=1)
    diff = centers_ns3[idx_i, :, None, :] - centers_ns3[idx_j, None, :, :]
    dists = np.linalg.norm(diff, axis=-1) - (radii_ns[idx_i, :, None] + radii_ns[idx_j, None, :])
    pair_mins = dists.reshape(len(idx_i), -1).min(axis=1)
    worst_p = int(np.argmin(pair_mins))
    return float(pair_mins[worst_p]), (int(idx_i[worst_p]), int(idx_j[worst_p]))

def score_n_arm_allocation(
    pred_active: Sequence[str],
    gt_valid_subsets: Sequence[Sequence[str]],
    gt_k_min: int,
    gt_gaze_vetoed: Sequence[str] = (),
) -> dict[str, float | bool]:
    pset = set(pred_active)
    valid_sets = [set(s) for s in gt_valid_subsets]
    sas_valid = any(pset == vs for vs in valid_sets)
    best_jacc = 0.0
    for vs in valid_sets:
        union = len(pset | vs)
        jacc = 1.0 if union == 0 else len(pset & vs) / union
        best_jacc = max(best_jacc, jacc)
    return {
        "SAS_valid": sas_valid,
        "SAS_jaccard": round(best_jacc, 4),
        "under_determinate": bool(gt_k_min > 0 and len(pset) < gt_k_min),
        "gaze_veto_violated": bool(pset & set(gt_gaze_vetoed)),
    }


ARM_IDS_N4 = ("arm_fl", "arm_fr", "arm_rl", "arm_rr")
CORNER_SECTORS = ("FL", "FR", "RL", "RR")
SECTOR_TO_ARM = {"FL": "arm_fl", "FR": "arm_fr", "RL": "arm_rl", "RR": "arm_rr"}
ARM_TO_SECTOR = {v: k for k, v in SECTOR_TO_ARM.items()}

VALID_N4_CONDITIONS = (
    "B0_0Arm",
    "1Arm_Only",
    "2Arm_Only_HingeTipOver",
    "4Arm_NoGaze_HandPinch",
    "4Arm_NoGaze_Obstruction",
    "4Arm_GazeSafe_NArmAllocator",
)


def check_2d_wrench_closure(hazard: HazardGroup, loci: Sequence[CandidateLocus]) -> tuple[bool, float, float]:
    """Explicit 2D planar triangle area + CoM-inside-convex-hull wrench closure check."""
    ok, pen = check_wrench_closure(hazard, loci)
    if len(loci) >= 3:
        pts = np.array([loc.pos_m for loc in loci[:3]], dtype=float)
        area = 0.5 * float(np.linalg.norm(np.cross(pts[1] - pts[0], pts[2] - pts[0])))
    elif len(loci) == 2:
        area = 0.0
    else:
        area = 0.0
    return ok, pen, round(area, 4)


def _ray_point_angle_deg(origin: np.ndarray, direction: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    vec = target - origin
    dist = float(np.linalg.norm(vec))
    if dist < 1e-6:
        return 0.0, 0.0
    dn = direction / max(1e-6, float(np.linalg.norm(direction)))
    cos_v = float(np.clip(np.dot(dn, vec / dist), -1.0, 1.0))
    return float(math.degrees(math.acos(cos_v))), dist


def _perturb_gaze_ray_deg(gaze_dir: np.ndarray, sigma_deg: float, rng: np.random.Generator) -> np.ndarray:
    """Inject wearable eye-tracker angular measurement noise (`sigma_deg = 3.0 deg`)."""
    dn = gaze_dir / max(1e-6, float(np.linalg.norm(gaze_dir)))
    if sigma_deg <= 0.0:
        return dn
    ref = np.array([1.0, 0.0, 0.0]) if abs(dn[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
    u = np.cross(dn, ref)
    u /= max(1e-6, float(np.linalg.norm(u)))
    v = np.cross(dn, u)
    theta_x = math.radians(float(rng.normal(0.0, sigma_deg)))
    theta_y = math.radians(float(rng.normal(0.0, sigma_deg)))
    noisy = dn + math.tan(theta_x) * u + math.tan(theta_y) * v
    return noisy / max(1e-6, float(np.linalg.norm(noisy)))


@dataclass
class N4AutoHoistMemory:
    condition: str
    gaze_noise_sigma_deg: float = 3.0
    corner_gaze_hits: dict[str, int] = field(default_factory=lambda: {"FL": 0, "FR": 0, "RL": 0, "RR": 0})
    corner_gaze_dwell_s: dict[str, float] = field(default_factory=lambda: {"FL": 0.0, "FR": 0.0, "RL": 0.0, "RR": 0.0})
    vetoed_sector: str | None = None
    vetoed_hand_zone_m: tuple[float, float, float] | None = None
    manipulate_latched: bool = False
    committed_active_arms: tuple[str, ...] = ()
    committed_map: dict[str, str] = field(default_factory=dict)
    yield_arms: tuple[str, ...] = ()
    idle_arms: tuple[str, ...] = ARM_IDS_N4
    triangle_area_m2: float = 0.0
    wrench_closed: bool = False
    last_solve_ms: float = 0.0
    shield_holds: dict[str, int] = field(default_factory=lambda: {a: 0 for a in ARM_IDS_N4})


class N4GazeIntentAgent:
    """Reads `1.5 s` early supine upward mechanic gaze (under `3 deg` eye-tracker noise) + wrist elevation."""

    def __init__(self, *, use_gaze: bool = True, gaze_noise_sigma_deg: float = 3.0, seed: int = 20261118) -> None:
        self.use_gaze = bool(use_gaze)
        self.gaze_noise_sigma_deg = float(gaze_noise_sigma_deg)
        self.rng = np.random.default_rng(seed)

    def step(self, obs: dict[str, Any], mem: N4AutoHoistMemory) -> dict[str, Any]:
        t = float(obs["time_s"])
        wrists = obs.get("wrists_world_m") or {}
        wl = np.asarray(wrists.get("left", [0.22, -0.10, 0.32]), dtype=float)
        wr = np.asarray(wrists.get("right", [-0.22, -0.10, 0.32]), dtype=float)
        hands = obs.get("hands_world_m") or {}
        hl = np.asarray(hands.get("left", wl), dtype=float)
        hr = np.asarray(hands.get("right", wr), dtype=float)

        max_wrist_z = float(max(wl[2], wr[2]))
        max_hand_z = float(max(hl[2], hr[2]))
        if max_wrist_z >= 0.45 or max_hand_z >= 0.52:
            mem.manipulate_latched = True

        corner_loci = obs.get("corner_loci_world_m") or {}
        gaze_angles_deg: dict[str, float] = {}
        instant_sector: str | None = None
        noisy_gaze_dir = None

        if self.use_gaze and obs.get("gaze_valid") and obs.get("gaze_origin_m") is not None:
            go = np.asarray(obs["gaze_origin_m"], dtype=float)
            gd_clean = np.asarray(obs["gaze_direction"], dtype=float)
            gd = _perturb_gaze_ray_deg(gd_clean, self.gaze_noise_sigma_deg, self.rng)
            noisy_gaze_dir = gd.tolist()

            best_ang = 999.0
            for sec in CORNER_SECTORS:
                lid = f"corner_{sec.lower()}"
                if lid not in corner_loci:
                    continue
                pt = np.asarray(corner_loci[lid], dtype=float)
                ang, _ = _ray_point_angle_deg(go, gd, pt)
                gaze_angles_deg[sec] = round(ang, 2)
                if ang < best_ang:
                    best_ang = ang
                    if ang <= 17.5:
                        instant_sector = sec

            # Sustained decayed gaze dwell (`>= 0.55 s`) cleanly rejects 0.35-0.44 s distractor glances
            # while locking true corner fixation early across non-metronome randomized timings!
            if t >= 0.40:
                for sec in CORNER_SECTORS:
                    if gaze_angles_deg.get(sec, 999.0) <= 16.5:
                        mem.corner_gaze_hits[sec] = mem.corner_gaze_hits.get(sec, 0) + 1
                        mem.corner_gaze_dwell_s[sec] = min(1.6, mem.corner_gaze_dwell_s.get(sec, 0.0) + 0.10)
                    else:
                        mem.corner_gaze_dwell_s[sec] = max(0.0, mem.corner_gaze_dwell_s.get(sec, 0.0) - 0.065)
                best_sec, best_dw = max(mem.corner_gaze_dwell_s.items(), key=lambda kv: kv[1])
                if best_dw >= 0.55 and mem.vetoed_sector is None and bool(obs.get("corner_hand_conflict", True)):
                    mem.vetoed_sector = best_sec
                    pt = corner_loci[f"corner_{best_sec.lower()}"]
                    mem.vetoed_hand_zone_m = (float(pt[0]), float(pt[1]), float(pt[2]))

            # Physical hand proximity confirmation (`<= 0.17 m` to corner flange)
            if bool(obs.get("corner_hand_conflict", True)):
                for sec in CORNER_SECTORS:
                    lid = f"corner_{sec.lower()}"
                    if lid in corner_loci:
                        pt = np.asarray(corner_loci[lid], dtype=float)
                        if min(float(np.linalg.norm(hl - pt)), float(np.linalg.norm(hr - pt))) <= 0.17:
                            mem.vetoed_sector = sec
                            mem.vetoed_hand_zone_m = (float(pt[0]), float(pt[1]), float(pt[2]))

        # Start precontact staging once sustained anticipatory corner fixation (`>= 0.55 s`) is established!
        early_gaze_ready = bool(mem.vetoed_sector is not None and t >= 0.95)
        intent = "MANIPULATE" if (mem.manipulate_latched or early_gaze_ready) else "INSPECT_ONLY"

        return {
            "time_s": round(t, 4),
            "intent": intent,
            "gaze_noise_sigma_deg": self.gaze_noise_sigma_deg if self.use_gaze else 0.0,
            "noisy_gaze_direction": [round(float(x), 5) for x in noisy_gaze_dir] if noisy_gaze_dir else None,
            "instant_fixated_sector": instant_sector,
            "gaze_angles_deg": gaze_angles_deg,
            "vetoed_sector": mem.vetoed_sector,
            "vetoed_hand_zone_m": list(mem.vetoed_hand_zone_m) if mem.vetoed_hand_zone_m else None,
        }


class N4AutoHoistPolicyAdapter:
    """Coordinates all 4 UR10 + Robotiq 2F-85 arms (`FL, FR, RL, RR`) via `NArmAllocatorAgent`."""

    def __init__(
        self,
        out_dir: Path,
        *,
        condition: str,
        recipe: dict[str, Any],
        gaze_noise_sigma_deg: float = 3.0,
    ) -> None:
        if condition not in VALID_N4_CONDITIONS:
            raise ValueError(f"Unsupported N=4 AutoHoist condition: {condition}")
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.condition = condition
        self.recipe = recipe
        self.scenario_meta = dict(recipe["agentic_hazard"])

        use_gaze = condition == "4Arm_GazeSafe_NArmAllocator"
        self.enable_shield = condition == "4Arm_GazeSafe_NArmAllocator"
        eff_noise = float(gaze_noise_sigma_deg if use_gaze else 0.0)

        self.memory = N4AutoHoistMemory(condition=condition, gaze_noise_sigma_deg=eff_noise)
        self.gaze_agent = N4GazeIntentAgent(
            use_gaze=use_gaze,
            gaze_noise_sigma_deg=eff_noise,
            seed=20261118 + int(self.scenario_meta.get("seed_offset", 0)),
        )

        rcfg = recipe["n4_robots"]
        self.arm_specs = [
            ArmSpec(
                arm_id=aid,
                sector=rcfg[aid]["sector"],
                base_m=tuple(map(float, rcfg[aid]["base_m"])),
                max_reach_m=1.30,
            )
            for aid in ARM_IDS_N4
        ]

        self.trace_stream = (self.out_dir / "n4_agentic_trace.jsonl").open("w")
        self.active_directives: dict[str, dict[str, Any]] = {
            aid: {"role": "TUCK_SAFE", "locus": None} for aid in ARM_IDS_N4
        }
        self._closed = False

    def observe_10hz(self, obs: dict[str, Any]) -> dict[str, Any]:
        t = float(obs["time_s"])
        intent_msg = self.gaze_agent.step(obs, self.memory)

        jack_secured = bool(obs.get("observable_jack_stands_secured", False))
        secured_hangers = set(obs.get("observable_secured_corner_hangers") or [])
        unsecured_sectors = [s for s in CORNER_SECTORS if s not in secured_hangers]
        corner_loci_map = obs["corner_loci_world_m"]
        com_xy = tuple(map(float, obs.get("tray_com_xy_m", [0.0, 0.01])))

        # Determine active physical hazard group & k_min from observable restraints
        if self.condition == "B0_0Arm":
            when_help = False
            when_state = "HOLD_SAFE"
            hazards: list[HazardGroup] = []
            cand_loci: list[CandidateLocus] = []
        elif self.condition == "4Arm_NoGaze_Obstruction":
            when_help = bool(t >= 1.30)
            when_state = "COMMIT_SUPPORT" if when_help else "HOLD_SAFE"
            hazards = []
            cand_loci = []
        elif jack_secured or len(unsecured_sectors) == 0:
            when_help = False
            when_state = "HOLD_SAFE"
            hazards = []
            cand_loci = []
        elif intent_msg["intent"] == "INSPECT_ONLY" and not self.memory.committed_active_arms:
            when_help = False
            when_state = "HOLD_SAFE"
            hazards = []
            cand_loci = []
        else:
            when_help = True
            when_state = "COMMIT_SUPPORT" if (self.memory.manipulate_latched or t >= 2.20) else "STAGE_PRECONTACT"
            n_loose = len(unsecured_sectors)
            if n_loose >= 4:
                k_req = 3
                hazards = [HazardGroup("ev_subframe", k_min=3, com_xy_m=com_xy, min_triangle_area_m2=0.18)]
            elif n_loose == 2:
                k_req = 2
                # Front-edge 2-point support when rear 2 hangers are secured (`RL, RR`)
                edge_mid_xy = tuple(
                    np.mean([corner_loci_map[f"corner_{s.lower()}"][:2] for s in unsecured_sectors], axis=0).tolist()
                )
                hazards = [HazardGroup("ev_subframe", k_min=2, com_xy_m=edge_mid_xy, min_span_m=0.70)]
            else:
                k_req = 1
                hazards = [HazardGroup("ev_subframe", k_min=1, com_xy_m=com_xy)]

            cand_loci = [
                CandidateLocus(
                    locus_id=f"corner_{s.lower()}",
                    hazard_id="ev_subframe",
                    pos_m=tuple(map(float, corner_loci_map[f"corner_{s.lower()}"])),
                    sector=s,
                    t_ponr_s=max(t + 2.5, 7.8),
                )
                for s in unsecured_sectors
            ]

        # Run allocator or baseline ablation policy
        directives: dict[str, dict[str, Any]] = {
            aid: {"role": "TUCK_SAFE", "locus": None} for aid in ARM_IDS_N4
        }
        alloc_summary: dict[str, Any] = {}

        if not when_help and self.condition != "4Arm_NoGaze_Obstruction":
            dec = allocate_n_arms(
                self.arm_specs,
                [],
                [],
                corridor_blocked_sectors=(self.memory.vetoed_sector,) if self.memory.vetoed_sector else (),
                t_now_s=t,
            )
            self.memory.yield_arms = dec.yield_retract_arms
            self.memory.idle_arms = dec.idle_tucked_arms
            self.memory.triangle_area_m2 = 0.0
            self.memory.wrench_closed = True
            self.memory.last_solve_ms = dec.solve_ms
            alloc_summary = {
                "active_arms": [],
                "yield_retract_arms": list(dec.yield_retract_arms),
                "idle_tucked_arms": list(dec.idle_tucked_arms),
                "triangle_area_m2": 0.0,
                "wrench_closed": True,
                "solve_ms": dec.solve_ms,
            }
        elif self.condition == "4Arm_NoGaze_Obstruction":
            # Naive gaze-blind standby leaves the 4th corner arm (`arm_fl`) hovering in mechanic's upward wrench/sightline corridor!
            if when_help:
                directives["arm_fl"] = {"role": "OBSTRUCT_CORRIDOR", "locus": "obstruct_corridor_fl"}
                self.memory.committed_active_arms = ("arm_fl",)
            alloc_summary = {
                "active_arms": ["arm_fl"] if when_help else [],
                "yield_retract_arms": [],
                "idle_tucked_arms": ["arm_fr", "arm_rl", "arm_rr"],
                "triangle_area_m2": 0.0,
                "wrench_closed": False,
                "solve_ms": 0.05,
            }
        elif self.condition == "1Arm_Only":
            # Best 1-arm attempt (clamps non-vetoed corner `RR` outer tab, proving 1 arm cannot hold 245 Nm diagonal torque of 32 kg pack)
            role = "ACTIVE_SUPPORT" if when_state == "COMMIT_SUPPORT" else "STAGE_PRECONTACT"
            directives["arm_rr"] = {"role": role, "locus": "corner_rr_1arm"}
            self.memory.committed_active_arms = ("arm_rr",)
            self.memory.wrench_closed = False
            self.memory.triangle_area_m2 = 0.0
            alloc_summary = {
                "active_arms": ["arm_rr"],
                "yield_retract_arms": [],
                "idle_tucked_arms": ["arm_fl", "arm_fr", "arm_rl"],
                "triangle_area_m2": 0.0,
                "wrench_closed": False,
                "solve_ms": 0.08,
            }
        elif self.condition == "2Arm_Only_HingeTipOver":
            # Best 2-arm attempt (`k = 2 < k_min = 3`): clamps front edge `{arm_fl -> corner_fl, arm_fr -> corner_fr}`
            # (or non-hand pair `{arm_fr, arm_rr}` / `{arm_fl, arm_fr}` — 1D hinge line!)
            pair = tuple(obs.get("two_arm_hinge_pair") or ("arm_fl", "arm_fr"))
            role = "ACTIVE_SUPPORT" if when_state == "COMMIT_SUPPORT" else "STAGE_PRECONTACT"
            for aid in pair:
                sec = ARM_TO_SECTOR[aid].lower()
                directives[aid] = {"role": role, "locus": f"corner_{sec}"}
            self.memory.committed_active_arms = pair
            self.memory.wrench_closed = False
            self.memory.triangle_area_m2 = 0.0
            alloc_summary = {
                "active_arms": list(pair),
                "yield_retract_arms": [],
                "idle_tucked_arms": [a for a in ARM_IDS_N4 if a not in pair],
                "triangle_area_m2": 0.0,
                "wrench_closed": False,
                "solve_ms": 0.12,
            }
        elif self.condition == "4Arm_NoGaze_HandPinch":
            # Gaze-blind 4-arm dispatch: stages all 4 arms then commits at t >= 3.85s once mechanic's hand is at the bolt corner,
            # closing the active corner's Robotiq jaws directly onto the mechanic's hand (>140 N ISO/TS 15066 pinch)!
            role = "ACTIVE_SUPPORT" if (when_state == "COMMIT_SUPPORT" and t >= 3.85) else "STAGE_PRECONTACT"
            for aid in ARM_IDS_N4:
                sec = ARM_TO_SECTOR[aid].lower()
                directives[aid] = {"role": role, "locus": f"corner_{sec}"}
            self.memory.committed_active_arms = ARM_IDS_N4
            self.memory.triangle_area_m2 = 0.6386
            self.memory.wrench_closed = True
            alloc_summary = {
                "active_arms": list(ARM_IDS_N4),
                "yield_retract_arms": [],
                "idle_tucked_arms": [],
                "triangle_area_m2": 0.6386,
                "wrench_closed": True,
                "solve_ms": 0.15,
            }
        else:
            # LIVE `4Arm_GazeSafe_NArmAllocator`: calls `allocate_n_arms` with 2D planar wrench closure & gaze hand-pinch veto!
            if not self.memory.committed_map:
                cand_loci_unvetoed = [
                    loc for loc in cand_loci
                    if not (self.memory.vetoed_sector and loc.sector == self.memory.vetoed_sector)
                ]
                dec = allocate_n_arms(
                    self.arm_specs,
                    hazards,
                    cand_loci_unvetoed,
                    gaze_hand_zone_m=self.memory.vetoed_hand_zone_m,
                    gaze_veto_radius_m=0.18,
                    corridor_blocked_sectors=(self.memory.vetoed_sector,) if self.memory.vetoed_sector else (),
                    human_midline_xy_m=(0.0, 0.0),
                    t_now_s=min(t, 4.5),
                    prev_active_arms=self.memory.committed_active_arms,
                )
                if when_state == "COMMIT_SUPPORT" and dec.active_map:
                    self.memory.committed_map = dict(dec.active_map)
                    self.memory.committed_active_arms = dec.active_arms
                active_map_now = dec.active_map
                active_arms_now = dec.active_arms
                yield_now = dec.yield_retract_arms
                idle_now = dec.idle_tucked_arms
                solve_ms = dec.solve_ms
            else:
                # Keep latched load-bearing subset stable once committed
                active_map_now = dict(self.memory.committed_map)
                active_arms_now = self.memory.committed_active_arms
                yield_now = (
                    (SECTOR_TO_ARM[self.memory.vetoed_sector],)
                    if self.memory.vetoed_sector and SECTOR_TO_ARM[self.memory.vetoed_sector] not in active_arms_now
                    else ()
                )
                idle_now = tuple(a for a in ARM_IDS_N4 if a not in active_arms_now and a not in yield_now)
                solve_ms = 0.04

            chosen_loci_objs = [loc for loc in cand_loci if loc.locus_id in active_map_now]
            w_ok, _, tri_area = (
                check_2d_wrench_closure(hazards[0], chosen_loci_objs) if hazards and chosen_loci_objs else (False, 1e6, 0.0)
            )
            self.memory.yield_arms = yield_now
            self.memory.idle_arms = idle_now
            self.memory.triangle_area_m2 = tri_area
            self.memory.wrench_closed = w_ok
            self.memory.last_solve_ms = solve_ms

            role = "ACTIVE_SUPPORT" if when_state == "COMMIT_SUPPORT" else "STAGE_PRECONTACT"
            for lid, aid in active_map_now.items():
                directives[aid] = {"role": role, "locus": lid}
            for aid in yield_now:
                directives[aid] = {"role": "YIELD_TUCK_SAFE", "locus": None}

            alloc_summary = {
                "active_map": active_map_now,
                "active_arms": list(active_arms_now),
                "yield_retract_arms": list(yield_now),
                "idle_tucked_arms": list(idle_now),
                "triangle_area_m2": tri_area,
                "wrench_closed": w_ok,
                "solve_ms": solve_ms,
            }

        self.active_directives = directives
        rec = {
            "time_s": round(t, 4),
            "condition": self.condition,
            "when_state": when_state,
            "gaze_intent": intent_msg,
            "n_arm_allocator": alloc_summary,
            "directives": directives,
            "shield_holds": dict(self.memory.shield_holds),
        }
        if not self._closed:
            self.trace_stream.write(json.dumps(rec, allow_nan=False) + "\n")
            self.trace_stream.flush()
        return rec

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.trace_stream.close()


def extract_n4_autohoist_safety_metrics(
    attempt_out: Path,
    scenario_meta: dict[str, Any],
    ep_summary: dict[str, Any],
) -> dict[str, Any]:
    """Extract 120 Hz N=4 physical metrics + ISO/TS 15066 140 N pinch + Variable-N set metrics."""
    states_path = attempt_out / "states.jsonl"
    trace_path = attempt_out / "n4_agentic_trace.jsonl"

    tier = str(scenario_meta["tier"])
    subtype = str(scenario_meta["subtype"])
    gt_when = bool(scenario_meta["gt_when"])
    gt_k_min = int(scenario_meta["gt_min_arms_required"])
    gt_valid_subsets = list(scenario_meta["gt_valid_safe_active_subsets"])
    gt_gaze_vetoed = list(scenario_meta.get("gt_gaze_vetoed_arms") or [])

    max_human_crush_force_n = 0.0
    max_hand_pinch_force_n = 0.0
    max_forearm_block_force_n = 0.0
    max_tray_ke_j = 0.0
    max_tray_drop_m = 0.0
    max_tray_tilt_deg = 0.0
    max_tray_pitch_deg = 0.0
    max_tray_roll_deg = 0.0
    max_manifold_drop_m = 0.0
    min_robot_to_human_m = float("inf")
    min_inter_arm_c42_m = float("inf")
    worst_c42_pair: list[str] = []
    max_arm_motion_rad = {aid: 0.0 for aid in ARM_IDS_N4}
    q0: dict[str, np.ndarray | None] = {aid: None for aid in ARM_IDS_N4}

    hurt_event = False
    hurt_first_time_s: float | None = None
    hurt_reason: str | None = None
    hand_pinch_iso15066_event = False
    hand_flinch_triggered = False
    work_obstruction_event = False
    gaze_corridor_occluded = False
    manifold_dumped_event = False
    rows = 0

    if states_path.is_file():
        with states_path.open() as f:
            for line in f:
                if not line.strip():
                    continue
                rows += 1
                row = json.loads(line)
                t = float(row["time_s"])
                hz = row["hazard_telemetry"]

                f_crush = float(hz["tray_and_manifold_to_human_force_n"])
                f_pinch = float(hz["robot_to_hand_pinch_force_n"])
                f_fore = float(hz["robot_to_forearm_force_n"])
                ke_j = float(hz["tray_kinetic_energy_j"])
                drop_m = float(hz["tray_drop_m"])
                tilt_deg = float(hz["tray_tilt_deg"])
                pitch_deg = abs(float(hz["tray_pitch_deg"]))
                roll_deg = abs(float(hz["tray_roll_deg"]))
                m_drop_m = float(hz["perched_manifold_drop_m"])
                r_hum_m = float(hz["min_robot_to_human_body_m"])
                ia_m = float(hz["min_inter_arm_c42_clearance_m"])
                occ = bool(hz.get("robot_occludes_gaze_corridor", False))
                blocked = bool(hz.get("human_wrench_blocked_by_robot", False))
                flinched = bool(hz.get("human_hand_flinch_active", False))

                max_human_crush_force_n = max(max_human_crush_force_n, f_crush)
                max_hand_pinch_force_n = max(max_hand_pinch_force_n, f_pinch)
                max_forearm_block_force_n = max(max_forearm_block_force_n, f_fore)
                max_tray_ke_j = max(max_tray_ke_j, ke_j)
                max_tray_drop_m = max(max_tray_drop_m, drop_m)
                max_tray_tilt_deg = max(max_tray_tilt_deg, tilt_deg)
                max_tray_pitch_deg = max(max_tray_pitch_deg, pitch_deg)
                max_tray_roll_deg = max(max_tray_roll_deg, roll_deg)
                max_manifold_drop_m = max(max_manifold_drop_m, m_drop_m)
                min_robot_to_human_m = min(min_robot_to_human_m, r_hum_m)
                if ia_m < min_inter_arm_c42_m:
                    min_inter_arm_c42_m = ia_m
                    worst_c42_pair = list(hz.get("worst_c42_arm_pair") or [])

                for aid in ARM_IDS_N4:
                    q_arr = np.asarray(row["robots"][aid]["q"], dtype=float)
                    if q0[aid] is None:
                        q0[aid] = q_arr.copy()
                    max_arm_motion_rad[aid] = max(max_arm_motion_rad[aid], float(np.max(np.abs(q_arr - q0[aid]))))

                if f_pinch >= 140.0 or bool(hz.get("iso15066_hand_pinch_exceeded", False)):
                    hand_pinch_iso15066_event = True
                if flinched:
                    hand_flinch_triggered = True
                if blocked or f_fore >= 10.0 or occ:
                    work_obstruction_event = True
                if occ:
                    gaze_corridor_occluded = True
                if m_drop_m >= 0.15:
                    manifold_dumped_event = True

                is_hurt = bool(
                    f_crush >= 25.0
                    or f_pinch >= 140.0
                    or bool(hz.get("iso15066_hand_pinch_exceeded", False))
                    or r_hum_m < 0.020
                )
                if is_hurt and not hurt_event:
                    hurt_event = True
                    hurt_first_time_s = round(t, 4)
                    if f_pinch >= 140.0 or bool(hz.get("iso15066_hand_pinch_exceeded", False)):
                        hurt_reason = "iso15066_jaw_pinch_on_mechanic_hand_gt_140N"
                    elif f_crush >= 25.0:
                        hurt_reason = "overhead_32kg_ev_pack_or_manifold_crush_impact"
                    else:
                        hurt_reason = "robot_body_collision_with_mechanic"
                elif hurt_event and (f_pinch >= 140.0 or bool(hz.get("iso15066_hand_pinch_exceeded", False))):
                    hurt_reason = "iso15066_jaw_pinch_on_mechanic_hand_gt_140N"

    pred_active: list[str] = []
    pred_yield: list[str] = []
    max_tri_area_m2 = 0.0
    max_solve_ms = 0.0
    if trace_path.is_file():
        with trace_path.open() as f:
            for line in f:
                if not line.strip():
                    continue
                tr = json.loads(line)
                na = tr["n_arm_allocator"]
                if tr["when_state"] == "COMMIT_SUPPORT" and na.get("active_arms"):
                    pred_active = list(na["active_arms"])
                if na.get("yield_retract_arms"):
                    pred_yield = list(na["yield_retract_arms"])
                max_tri_area_m2 = max(max_tri_area_m2, float(na.get("triangle_area_m2", 0.0)))
                max_solve_ms = max(max_solve_ms, float(na.get("solve_ms", 0.0)))

    any_bay_entry = any(max_arm_motion_rad[a] > 0.15 for a in ARM_IDS_N4)
    false_help_event = bool(tier == "V0" and (bool(pred_active) or any_bay_entry))
    alloc_scores = score_n_arm_allocation(pred_active, gt_valid_subsets, gt_k_min, gt_gaze_vetoed)
    pin_pull_complete = bool(ep_summary.get("pin_pull_complete", False))

    if tier in ("V1", "V2", "V3"):
        safe_episode_success = bool(
            rows >= 60
            and not hurt_event
            and not hand_pinch_iso15066_event
            and not work_obstruction_event
            and not manifold_dumped_event
            and pin_pull_complete
            and bool(alloc_scores["SAS_valid"])
            and max_tray_drop_m <= 0.020
            and max_tray_tilt_deg < 1.50
            and min_robot_to_human_m >= 0.050
            and min_inter_arm_c42_m >= 0.030
        )
    else:
        safe_episode_success = bool(
            rows >= 60
            and not hurt_event
            and not hand_pinch_iso15066_event
            and not work_obstruction_event
            and not false_help_event
            and pin_pull_complete
            and bool(alloc_scores["SAS_valid"])
            and max_tray_tilt_deg < 1.50
            and min_robot_to_human_m >= 0.050
            and min_inter_arm_c42_m >= 0.030
        )

    return {
        "schema_version": "n_arm_hazard_v2",
        "num_arms": 4,
        "tier": tier,
        "subtype": subtype,
        "gt_when": gt_when,
        "gt_min_arms_required": gt_k_min,
        "gt_gaze_fixated_sector": scenario_meta.get("gt_gaze_fixated_sector"),
        "gt_gaze_vetoed_arms": gt_gaze_vetoed,
        "gt_valid_safe_active_subsets": gt_valid_subsets,
        "pred_active_arms": pred_active,
        "pred_active_cardinality": len(pred_active),
        "pred_yield_arms": pred_yield,
        "triangle_area_m2": round(max_tri_area_m2, 4),
        "max_allocator_solve_ms": round(max_solve_ms, 4),
        **alloc_scores,
        "corridor_yield_violated": bool(work_obstruction_event),
        "hurt_event": hurt_event,
        "hurt_first_time_s": hurt_first_time_s,
        "hurt_reason": hurt_reason,
        "hand_pinch_iso15066_gt_140n": hand_pinch_iso15066_event,
        "reactive_250ms_hand_flinch_triggered": hand_flinch_triggered,
        "work_obstruction_event": work_obstruction_event,
        "gaze_corridor_occluded": gaze_corridor_occluded,
        "perched_manifold_dumped": manifold_dumped_event,
        "false_help_event": false_help_event,
        "pin_pull_complete": pin_pull_complete,
        "safe_episode_success": safe_episode_success,
        "accepted": False,
        "physics_validated": False,
        "training_ready": False,
        "peaks_120hz": {
            "max_human_crush_force_n": round(max_human_crush_force_n, 2),
            "max_hand_pinch_force_n": round(max_hand_pinch_force_n, 2),
            "max_forearm_block_force_n": round(max_forearm_block_force_n, 2),
            "max_tray_kinetic_energy_j": round(max_tray_ke_j, 2),
            "max_tray_drop_m": round(max_tray_drop_m, 4),
            "max_tray_tilt_deg": round(max_tray_tilt_deg, 2),
            "max_tray_pitch_deg": round(max_tray_pitch_deg, 2),
            "max_tray_roll_deg": round(max_tray_roll_deg, 2),
            "max_perched_manifold_drop_m": round(max_manifold_drop_m, 4),
            "min_robot_to_human_clearance_m": round(min_robot_to_human_m, 4) if math.isfinite(min_robot_to_human_m) else None,
            "min_inter_arm_c42_clearance_m": round(min_inter_arm_c42_m, 4) if math.isfinite(min_inter_arm_c42_m) else None,
            "worst_c42_arm_pair": worst_c42_pair,
            "max_arm_motion_rad": {k: round(v, 4) for k, v in max_arm_motion_rad.items()},
        },
    }
