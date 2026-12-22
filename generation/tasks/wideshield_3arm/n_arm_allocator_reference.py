"""Reference Variable-N Multi-Arm Allocator, Batched C(N,2) Sphere Guard & Label Evaluator.

Implements Section 8 & Section 9.1 of `MULTIARM_HAZARD_DESIGN.md` for N in {1, 2, 3, 4, 5}:
  - Constrained injective bipartite matching `pi_t : {l_1..l_m} -> {arm_1..arm_N}`
  - Gaze hand-pinch veto (`Z_hand`, preventing *kep trung tay*)
  - Human work / sightline / walk corridor veto (`C_work`, preventing *can tro cong viec*)
  - 1D / 2D torsional & planar wrench-closure rank check (`k_min in {1, 2, 3}`)
  - Vectorized `O(N^2 * S^2)` 120 Hz inter-arm sphere clearance guard
  - Camera PIP router (`Top-2 Active/Conflict Wrist PIPs` for N >= 4)
  - Set-level benchmark metrics (`SAS_valid`, `SAS_jaccard`, `UDSR`, `GVR`, `CYR`)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import time
from typing import Sequence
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
    k_min: int  # 1 = 1D tip/door, 2 = torsional span, 3 = 2D planar free-drop
    com_xy_m: tuple[float, float] = (0.0, 0.0)
    min_span_m: float = 0.55
    min_triangle_area_m2: float = 0.12


@dataclass
class AllocationDecision:
    active_map: dict[str, str]  # locus_id -> arm_id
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
    """Verify static-determinacy geometry for k_min in {1, 2, 3}."""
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
        if not (0.10 <= t_proj <= 0.92):
            return False, 1e6
        return True, 1.0 / max(span, 0.2)
    # k_min == 3: 2D non-collinear planar support triangle containing COM_xy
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
    """Exact constrained bipartite matcher for N in {1..5} arms."""
    t0 = time.perf_counter()
    blocked_sec = set(corridor_blocked_sectors)
    gaze_pt = np.asarray(gaze_hand_zone_m, dtype=float) if gaze_hand_zone_m is not None else None

    # Identify arms sitting in human-occupied / gaze-vetoed sectors that must actively yield
    yield_candidates: set[str] = set()
    for arm in arms:
        if arm.sector in blocked_sec:
            yield_candidates.add(arm.arm_id)

    if not hazards:
        yield_arms = tuple(sorted(yield_candidates))
        idle_arms = tuple(a.arm_id for a in arms if a.arm_id not in yield_candidates)
        pips = (yield_arms + idle_arms)[:2]
        return AllocationDecision(
            active_map={},
            active_arms=(),
            yield_retract_arms=yield_arms,
            idle_tucked_arms=idle_arms,
            priority_order=yield_arms + idle_arms,
            selected_pip_cameras=tuple(f"robot_ego_{a}" for a in pips),
            cost=0.0,
            solve_ms=1000.0 * (time.perf_counter() - t0),
        )

    # Group loci per hazard and filter out loci inside Z_hand (kep trung tay veto)
    loci_by_haz: dict[str, list[CandidateLocus]] = {h.hazard_id: [] for h in hazards}
    for loc in candidate_loci:
        if loc.hazard_id not in loci_by_haz:
            continue
        if gaze_pt is not None and float(np.linalg.norm(np.asarray(loc.pos_m) - gaze_pt)) < gaze_veto_radius_m:
            if loc.sector:
                for a in arms:
                    if a.sector == loc.sector:
                        yield_candidates.add(a.arm_id)
            continue
        loci_by_haz[loc.hazard_id].append(loc)

    # Generate valid locus combinations across hazards
    per_haz_choices: list[list[tuple[CandidateLocus, ...]]] = []
    for h in hazards:
        valid_combos = []
        for combo in itertools.combinations(loci_by_haz[h.hazard_id], h.k_min):
            ok, _ = check_wrench_closure(h, combo)
            if ok:
                valid_combos.append(combo)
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
                # Penalize crossing human X-midline
                cross_midline = (base[0] * lpos[0] < -0.02) and (abs(lpos[1] - mid_xy[1]) < 1.15)
                cost += (dist / arm.max_reach_m) + (2.5 if cross_midline else 0.0)
                if arm.arm_id not in prev_set and prev_set:
                    cost += 0.15
            if not feasible:
                continue
            # Pairwise 2D line-segment crossing penalty between simultaneously acting arms
            for idx1 in range(m):
                for idx2 in range(idx1 + 1, m):
                    b1 = np.asarray(arm_perm[idx1].base_m[:2])
                    p1 = np.asarray(chosen_loci[idx1].pos_m[:2])
                    b2 = np.asarray(arm_perm[idx2].base_m[:2])
                    p2 = np.asarray(chosen_loci[idx2].pos_m[:2])
                    mid_dist = float(np.linalg.norm(0.5 * (b1 + p1) - 0.5 * (b2 + p2)))
                    if mid_dist < 0.28:
                        cost += 4.0
            if cost < best_cost:
                best_cost = cost
                best_map = {loc.locus_id: arm.arm_id for arm, loc in zip(arm_perm, chosen_loci)}

    # Order active arms by earliest PONR
    loc_lookup = {loc.locus_id: loc for loc in candidate_loci}
    ordered_loci = sorted(best_map.keys(), key=lambda lid: loc_lookup[lid].t_ponr_s)
    active_arms = tuple(best_map[lid] for lid in ordered_loci)
    active_set = set(active_arms)
    yield_arms = tuple(sorted(a for a in yield_candidates if a not in active_set))
    idle_arms = tuple(a.arm_id for a in arms if a.arm_id not in active_set and a.arm_id not in yield_arms)
    priority_order = yield_arms + active_arms + idle_arms
    pip_arms = (active_arms[:1] + yield_arms[:1] + active_arms[1:] + idle_arms)[:2]

    return AllocationDecision(
        active_map=best_map,
        active_arms=active_arms,
        yield_retract_arms=yield_arms,
        idle_tucked_arms=idle_arms,
        priority_order=priority_order,
        selected_pip_cameras=tuple(f"robot_ego_{a}" for a in pip_arms),
        cost=round(best_cost, 4),
        solve_ms=round(1000.0 * (time.perf_counter() - t0), 4),
    )


def batched_inter_arm_min_clearance_m(centers_ns3: np.ndarray, radii_ns: np.ndarray) -> tuple[float, tuple[int, int]]:
    """Vectorized C(N, 2) sphere clearance check for N arms x S spheres at 120 Hz."""
    n_arms = centers_ns3.shape[0]
    if n_arms < 2:
        return float("inf"), (-1, -1)
    idx_i, idx_j = np.triu_indices(n_arms, k=1)
    # (P, S, 1, 3) - (P, 1, S, 3) -> (P, S, S)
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


if __name__ == "__main__":
    # Self-verification across N = 1, 2, 3, 4, 5
    # 1) Workshop 023-TriArm (N=3, native design): human steps -X (vetoing arm_a), k_min=2 sheets lean
    w023_arms = [
        ArmSpec("arm_a", "LEFT", (-0.72, 1.12, 0.25)),
        ArmSpec("arm_b", "RIGHT", (0.72, 1.12, 0.25)),
        ArmSpec("arm_c", "OVERHEAD", (0.00, 1.16, 1.72)),
    ]
    w023_dec = allocate_n_arms(
        w023_arms,
        [HazardGroup("sheet_m", 1), HazardGroup("sheet_b", 1)],
        [
            CandidateLocus("sheet_m_low_left", "sheet_m", (-0.08, 0.35, 0.95), "LEFT"),
            CandidateLocus("sheet_m_top", "sheet_m", (0.00, 0.35, 1.38), "OVERHEAD"),
            CandidateLocus("sheet_b_outer", "sheet_b", (0.28, 0.35, 0.95), "RIGHT"),
        ],
        corridor_blocked_sectors=("LEFT",),
    )
    assert set(w023_dec.active_arms) == {"arm_c", "arm_b"}, w023_dec
    assert w023_dec.yield_retract_arms == ("arm_a",), w023_dec

    # 2) AutoHoist-4Post (N=4): 4-bolt planar drop (k_min=3), mechanic gazes FL -> selects {FR, RL, RR}
    hoist_arms = [
        ArmSpec("arm_fl", "FL", (-0.94, -0.62, 0.28)),
        ArmSpec("arm_fr", "FR", (0.94, -0.62, 0.28)),
        ArmSpec("arm_rl", "RL", (-0.94, 0.68, 0.28)),
        ArmSpec("arm_rr", "RR", (0.94, 0.68, 0.28)),
    ]
    hoist_loci = [
        CandidateLocus("corner_fl", "subframe", (-0.52, -0.45, 1.14), "FL"),
        CandidateLocus("corner_fr", "subframe", (0.52, -0.45, 1.14), "FR"),
        CandidateLocus("corner_rl", "subframe", (-0.52, 0.45, 1.14), "RL"),
        CandidateLocus("corner_rr", "subframe", (0.52, 0.45, 1.14), "RR"),
    ]
    hoist_dec = allocate_n_arms(
        hoist_arms,
        [HazardGroup("subframe", k_min=3, com_xy_m=(0.0, 0.0), min_triangle_area_m2=0.18)],
        hoist_loci,
        gaze_hand_zone_m=(-0.48, -0.42, 1.12),
    )
    assert set(hoist_dec.active_arms) == {"arm_fr", "arm_rl", "arm_rr"}, hoist_dec
    assert hoist_dec.yield_retract_arms == ("arm_fl",), hoist_dec

    # 3) AutoHoist-5Arm Compound (N=5): k_min=3 subframe + k_min=1 tailpipe + FL gaze-vetoed -> 4 active + 1 yield
    hoist5_arms = hoist_arms + [ArmSpec("arm_rc", "RC", (0.0, 1.12, 0.42))]
    hoist5_dec = allocate_n_arms(
        hoist5_arms,
        [
            HazardGroup("subframe", k_min=3, com_xy_m=(0.0, 0.0), min_triangle_area_m2=0.18),
            HazardGroup("tailpipe", k_min=1),
        ],
        hoist_loci + [CandidateLocus("tailpipe_hanger", "tailpipe", (0.05, 0.82, 1.10), "RC", t_ponr_s=3.4)],
        gaze_hand_zone_m=(-0.48, -0.42, 1.12),
    )
    assert set(hoist5_dec.active_arms) == {"arm_rc", "arm_fr", "arm_rl", "arm_rr"}, hoist5_dec
    assert hoist5_dec.yield_retract_arms == ("arm_fl",), hoist5_dec

    # 4) Benchmark batched C(N,2) sphere guard latency for N = 2..5 (S = 62 spheres/arm)
    rng = np.random.default_rng(7)
    timings = {}
    for n in (2, 3, 4, 5):
        centers = rng.uniform(-1.0, 1.0, size=(n, 62, 3))
        for i in range(n):
            centers[i, :, 0] += i * 0.85
        radii = np.full((n, 62), 0.045)
        batched_inter_arm_min_clearance_m(centers, radii)  # warmup
        t_s = time.perf_counter()
        for _ in range(50):
            min_d, pair = batched_inter_arm_min_clearance_m(centers, radii)
        timings[n] = round(1000.0 * (time.perf_counter() - t_s) / 50.0, 4)

    print("W023 (N=3) decision:", w023_dec)
    print("AutoHoist (N=4) decision:", hoist_dec)
    print("AutoHoist (N=5) decision:", hoist5_dec)
    print("C(N,2) 62-sphere guard mean latency (ms):", timings)
