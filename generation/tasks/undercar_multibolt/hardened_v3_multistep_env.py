#!/usr/bin/env python3
"""120 Hz Native Isaac Sim / PhysX Multi-Step Sequential & Aborted-Plan Unscrewing Environment (`Hardened v3`).

Breakthrough Anti-Shortcut & Dual-Timescale Memory Architecture:
1. Dynamic `26.0 kg` EV Subframe + visibly shifted `6.0 kg` asymmetric dark-steel battery module (`32.0 kg` total)
   at continuous `(x_com_shift in [-0.22, +0.22] m, y_com_shift in [-0.14, +0.14] m)` — genuinely shifts PhysX COM!
2. Uniform brushed machined-steel continuous side clamping rails (`y in [-0.30, +0.30] m`) with ZERO neon stickers,
   ZERO discrete `front/rear` buckets, `+-18%` photometric lighting/albedo/roughness jitter, `sigma = 3.5 deg` OU
   wearable eye-tracker noise, and continuous steadying hand placement (`y_hand_a, y_hand_b in [-0.24, +0.24] m`).
3. TWO independent kinematic overhead clevis shear-pin assemblies (`/World/ReleasePinLeft` & `/World/ReleasePinRight`)
   100% enclosed inside dark-steel Solenoid Clevis Latch Housings (ZERO floating T-bars or protruding pins!), paired
   with TWO captive underside hex cam-bolts (`bolt_left` & `bolt_right` rigidly attached to `/World/EVSubframeTray`)
   that rotate `208 deg` and drop `-14 mm` ONLY when actually unscrewed (`0 deg` on aborts!).
4. Calibrated 6-DoF hand-coupled `SMPL-X` T-handle socket wrench (`calibrated_twrench_grasp.json`, `0.00 mm` floating
   gap, `< 1 mm` coaxial seating, seamless chest hand-off between `left` & `right` hands).
5. Four Non-Markovian Multi-Action Regimes (`14.0 s`):
   - `Seq_2Bolt`: Unscrew Bolt 1 (`H[1]=1` irreversibly) -> Hand-off & unscrew Bolt 2 (`H[2]=1`). Arm 1 MUST KEEP HOLDING!
   - `Abort_Switch`: Hover/hesitate Bolt 1 -> Decide NO (`H[1]=0`, Arm 1 retracts!) -> Unscrew Bolt 2 (`H[2]=1`, Arm 2 braces).
   - `Partial_Abort`: Unscrew Bolt 1 (`H[1]=1`, Arm 1 holds) -> Hover/hesitate Bolt 2 -> Decide NO (`H[2]=0`, Arm 2 retracts).
   - `V0_DoubleAbort_or_Secured`: Hover/abort both OR dark matte steel jack stands underneath -> both arms end/stay tucked.
6. Per-timestep Dual-Timescale Supervision (`v_veto_xy`, `h_struct_ab`, `target_clamp_y`, `y_when`, `y_role_a`, `y_role_b`).
7. Validation flags strictly `accepted=False, physics_validated=False, training_ready=False`.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from isaac_native.concept_episode import VideoStream, _json, _pose
from isaac_native.ur10_support import JOINTS, initial_link_transforms

AUTOHOIST_CAMERAS = ("exo", "human_gaze", "robot_a_ego", "robot_b_ego")
GRIP_CENTER_TOOL_Z_M = 0.145
WRENCH_SOCKET_SEAT_OFFSET_Z_M = -0.004

_CALIB_PATH = Path(__file__).resolve().parent / "calibrated_twrench_grasp.json"
_CALIB_GRASP = json.loads(_CALIB_PATH.read_text())
R_WRENCH_IN_WRIST = np.asarray(_CALIB_GRASP["R_wrench_in_wrist"], dtype=float)
WRENCH_SOCKET_TOP_Z_M = float(_CALIB_GRASP["socket_top_z_m"])  # 0.175 m

_UR10_LINK_LOCAL_SPHERES: dict[str, list[tuple[list[float], float]]] = {
    "shoulder_link": [([0.0, 0.0, 0.0], 0.095)],
    "upper_arm_link": [
        ([-0.10, 0.0, 0.135], 0.082),
        ([-0.26, 0.0, 0.135], 0.076),
        ([-0.43, 0.0, 0.135], 0.074),
        ([-0.58, 0.0, 0.135], 0.078),
    ],
    "forearm_link": [
        ([-0.08, 0.0, 0.016], 0.070),
        ([-0.24, 0.0, 0.016], 0.064),
        ([-0.40, 0.0, 0.016], 0.064),
        ([-0.55, 0.0, 0.016], 0.066),
    ],
    "wrist_1_link": [([0.0, 0.0, 0.0], 0.060)],
    "wrist_2_link": [([0.0, 0.0, 0.0], 0.060)],
    "wrist_3_link": [([0.0, 0.0, 0.0], 0.056)],
    "tool0": [
        ([0.0, 0.0, 0.045], 0.055),
        ([0.0, -0.042, 0.118], 0.038),
        ([0.0, 0.042, 0.118], 0.038),
        ([0.0, 0.0, 0.148], 0.042),
    ],
}

R_TOOL_ARM_A = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=float)
R_TOOL_ARM_B = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=float)

Q_SEED_ARM_A = np.array([-1.00, -0.92, 2.35, 1.70, -0.55, -3.1416], dtype=float)
Q_SEED_ARM_B = np.array([+1.00, -2.22, -2.35, 1.44, +0.55, +3.1416], dtype=float)


def _smoothstep(t: float, t0: float, t1: float) -> float:
    u = float(np.clip((t - t0) / max(1e-6, t1 - t0), 0.0, 1.0))
    return u * u * (3.0 - 2.0 * u)


def _quintic_step(t: float, t0: float, t1: float) -> float:
    u = float(np.clip((t - t0) / max(1e-6, t1 - t0), 0.0, 1.0))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def _cumulative_ratchet_deg(phase_rad: float, amp_deg: float = 26.0) -> float:
    """Closed-form non-decreasing bolt rotation matching forward strokes (`cos(phase) >= 0`) of `amp_deg * sin(phase)`."""
    if phase_rad <= 0.0:
        return 0.0
    two_pi = 2.0 * math.pi
    k = int(math.floor(phase_rad / two_pi))
    rem = phase_rad - k * two_pi
    if rem <= 0.5 * math.pi:
        inc = amp_deg * math.sin(rem)
    elif rem <= 1.5 * math.pi:
        inc = amp_deg
    else:
        inc = amp_deg + amp_deg * (1.0 + math.sin(rem))
    return float(k * (2.0 * amp_deg) + inc)


def compute_arm_spheres_world(
    urdf_path: Path, base_m: list[float] | np.ndarray, q: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    fk = initial_link_transforms(urdf_path, np.asarray(q, dtype=float)[:6])
    base_arr = np.asarray(base_m, dtype=float)[:3]
    centers: list[np.ndarray] = []
    radii: list[float] = []
    for lname, items in _UR10_LINK_LOCAL_SPHERES.items():
        mat = fk[lname]
        rot = mat[:3, :3]
        pos = base_arr + mat[:3, 3]
        for loc_c, rad in items:
            centers.append(pos + rot @ np.asarray(loc_c, dtype=float))
            radii.append(float(rad))
    return np.asarray(centers, dtype=float), np.asarray(radii, dtype=float)


def solve_hardened_v3_arm_ik(
    urdf_path: Path,
    base_m: list[float] | np.ndarray,
    target_pinch_m: list[float] | np.ndarray,
    R_tool: np.ndarray,
    q_seed: np.ndarray,
) -> np.ndarray:
    """Solve collision-bounded same-branch UR10 IK for any continuous 3D rail clamp coordinate."""
    base_arr = np.asarray(base_m, dtype=float)[:3]
    target_tool = np.asarray(target_pinch_m, dtype=float)[:3] - R_tool @ np.array([0.0, 0.0, GRIP_CENTER_TOOL_Z_M])

    def residual(q: np.ndarray) -> np.ndarray:
        fk = initial_link_transforms(urdf_path, q)
        pos = base_arr + fk["tool0"][:3, 3]
        rot = fk["tool0"][:3, :3]
        err_p = (pos - target_tool) * 78.0
        err_r = Rotation.from_matrix(R_tool.T @ rot).as_rotvec() * 18.0
        c, r = compute_arm_spheres_world(urdf_path, base_arr, q)
        z_hi = np.maximum(0.0, (c[:, 2] + r) - 1.48) * 40.0
        z_lo = np.maximum(0.0, 0.22 - (c[:, 2] - r)) * 40.0
        reg = (q - q_seed) * 0.06
        return np.r_[err_p, err_r, z_hi, z_lo, reg]

    sol = least_squares(residual, q_seed, bounds=(q_seed - 2.0, q_seed + 2.0), max_nfev=400)
    return np.asarray(sol.x, dtype=float)


def compute_hardened_v3_waypoints(urdf_path: Path, recipe: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Compute exact continuous same-branch UR10 waypoints for optimal COM-balancing clamp & CF2 hand-pinch."""
    robots_cfg = recipe["dualarm_robots"]
    sf = recipe["subframe"]
    bore_sag_z = -0.0020 if recipe["agentic_hazard"].get("jack_stand_secured") else -0.0072
    sf_pos = np.asarray(sf["initial_pos_m"], dtype=float) + np.array([0.0, 0.0, bore_sag_z])
    sf_yaw = math.radians(float(sf.get("initial_yaw_deg", 0.0)))
    sf_rot = Rotation.from_euler("z", sf_yaw)

    gx = float(sf.get("rail_grip_x_m", 0.405))
    gz = float(sf.get("rail_z_offset_m", -0.148))
    hm = recipe["human_mechanic"]

    waypoints: dict[str, dict[str, Any]] = {"arm_a": {}, "arm_b": {}}
    for aid, sign, R_base, q_seed, y_hand_loc in (
        ("arm_a", -1.0, R_TOOL_ARM_A, Q_SEED_ARM_A, float(hm["y_hand_a_m"])),
        ("arm_b", +1.0, R_TOOL_ARM_B, Q_SEED_ARM_B, float(hm["y_hand_b_m"])),
    ):
        base_m = np.asarray(robots_cfg[aid]["base_m"], dtype=float)
        R_t = sf_rot.as_matrix() @ R_base
        y_clamp_loc = float(robots_cfg[aid]["target_clamp_y_local_m"])

        q_mid = solve_hardened_v3_arm_ik(urdf_path, base_m, sf_pos + sf_rot.apply([sign * gx, 0.0, gz]), R_t, q_seed)
        p_grip = sf_pos + sf_rot.apply([sign * gx, y_clamp_loc, gz])
        p_pre = sf_pos + sf_rot.apply([sign * (gx + 0.130), y_clamp_loc, gz])
        p_outer_mid = sf_pos + sf_rot.apply([sign * (gx + 0.185), 0.5 * (-0.32 + y_clamp_loc), gz + 0.025])
        q_grip = solve_hardened_v3_arm_ik(urdf_path, base_m, p_grip, R_t, q_mid)
        q_pre = solve_hardened_v3_arm_ik(urdf_path, base_m, p_pre, R_t, q_grip)
        q_outer_mid = solve_hardened_v3_arm_ik(urdf_path, base_m, p_outer_mid, R_t, q_mid)

        # Counterfactual CF2 hand-pinch waypoints right onto the mechanic's steadying hand!
        p_hand_grip = sf_pos + sf_rot.apply([sign * gx, y_hand_loc, gz - 0.010])
        p_hand_pre = sf_pos + sf_rot.apply([sign * (gx + 0.130), y_hand_loc, gz - 0.010])
        q_hand_grip = solve_hardened_v3_arm_ik(urdf_path, base_m, p_hand_grip, R_t, q_mid)
        q_hand_pre = solve_hardened_v3_arm_ik(urdf_path, base_m, p_hand_pre, R_t, q_hand_grip)

        waypoints[aid] = {
            "q_init": np.asarray(robots_cfg[aid]["q_init"], dtype=float),
            "q_ready": np.asarray(robots_cfg[f"q_attentive_ready_{aid[-1]}"], dtype=float),
            "q_outer_mid": q_outer_mid,
            "q_pre": q_pre,
            "q_grip": q_grip,
            "q_hand_pre": q_hand_pre,
            "q_hand_grip": q_hand_grip,
            "target_clamp_world_xyz": p_grip.tolist(),
            "target_clamp_y_local_m": y_clamp_loc,
        }
    return waypoints


class WearableEyeTrackerNoise:
    """Stationary smooth pink/low-pass `sigma = 3.5 deg` wearable eye-tracker jitter (`tau = 100 ms`)."""

    def __init__(self, cfg: dict[str, Any], dt: float = 1.0 / 120.0) -> None:
        self.enabled = bool(cfg.get("enabled", True))
        self.sigma_deg = float(cfg.get("sigma_deg", 3.5))
        self.tau1_s = float(cfg.get("tau_primary_s", 0.100))
        self.tau2_s = float(cfg.get("tau_secondary_s", 0.350))
        self.roll_sigma_deg = float(cfg.get("roll_sigma_deg", 1.0))
        self.dt = float(dt)
        self.rng = np.random.default_rng(int(cfg.get("seed", 20261130)))

        self.sigma_axis_deg = self.sigma_deg / math.sqrt(2.0)
        self.w1, self.w2 = 0.80, 0.60
        self.a1 = math.exp(-self.dt / self.tau1_s)
        self.a2 = math.exp(-self.dt / self.tau2_s)
        self.s1 = math.sqrt(max(0.0, 1.0 - self.a1 * self.a1))
        self.s2 = math.sqrt(max(0.0, 1.0 - self.a2 * self.a2))

        self.mode1 = self.rng.normal(0.0, 1.0, size=3)
        self.mode2 = self.rng.normal(0.0, 1.0, size=3)
        self.radial_sq_samples: list[float] = []

    def step_deg(self) -> np.ndarray:
        if not self.enabled:
            return np.zeros(3, dtype=float)
        self.mode1 = self.a1 * self.mode1 + self.s1 * self.rng.normal(0.0, 1.0, size=3)
        self.mode2 = self.a2 * self.mode2 + self.s2 * self.rng.normal(0.0, 1.0, size=3)
        raw = self.w1 * self.mode1 + self.w2 * self.mode2
        pitch = float(np.clip(raw[0] * self.sigma_axis_deg, -9.0, 9.0))
        yaw = float(np.clip(raw[1] * self.sigma_axis_deg, -9.0, 9.0))
        roll = float(np.clip(raw[2] * self.roll_sigma_deg, -3.5, 3.5))
        self.radial_sq_samples.append(pitch * pitch + yaw * yaw)
        return np.array([pitch, yaw, roll], dtype=float)

    @property
    def realized_rms_deg(self) -> float:
        if not self.radial_sq_samples:
            return 0.0
        return float(math.sqrt(float(np.mean(self.radial_sq_samples))))


class CausalDualTimescaleExpertController:
    """100% Causal Dual-Timescale Expert Controller (ZERO future peeking!).

    Separates TWO distinct memory timescales strictly from live observations up to time `t`:
    1. **Fast Revocable Gaze Veto (`V_veto`):**
       - On sustained fixation on Rail `k` (`>= 0.36 s` dwell) with `jack_stand_secured == False` and `H_struct[k] == 0`,
         pre-stages Arm `k` outside the rail (`q_pre`, `13 cm` clear, jaws OPEN, `>= 0.22 m` clear of `y_hand_k`).
       - If human aborts (retracts without turning `Bolt_k`), Arm `k` IMMEDIATELY retracts smoothly back to `q_init`
         (`0%` wasted clamp, `0%` SIR, `0%` FHR!).
    2. **Irreversible Structural Hazard Latch (`H_struct[k]`):**
       - Only when observable bolt turning begins (`bolt_rot_deg[k] >= 12.0 deg`), Arm `k` inserts (`q_pre -> q_grip`)
         and closes opposing Robotiq 2F-85 jaws BEFORE `pin_k` clears, latching `H_struct[k] = 1` IRREVERSIBLY!
       - Never drops Rail `k` when gaze/hands shift to the other rail!

    Also supports smoking-gun counterfactual baselines:
    - `cf1_memoryless_drops_bolt1`: Forgets `H_struct[side_1] = 1` when gaze shifts to Rail 2 -> opens jaws & retracts
      Arm 1 -> drops the `32 kg` subframe onto the supine mechanic!
    - `cf2_naive_clamps_aborted_or_hand`: Ignores hesitation/abort AND ignores hand veto `V_veto` -> clamps Arm 1's jaws
      directly onto the aborted Rail 1 right on the mechanic's steadying hand (`> 140 N` ISO/TS 15066 pinch + `SIR`)!
    """

    def __init__(
        self,
        waypoints: dict[str, dict[str, Any]],
        *,
        jack_stand_secured: bool,
        first_side: str,
        policy_mode: str = "expert",
    ) -> None:
        self.waypoints = waypoints
        self.jack_stand_secured = bool(jack_stand_secured)
        self.first_side = str(first_side)
        self.policy_mode = str(policy_mode)

        # Per-arm causal FSM state: "IDLE", "PRE_STAGE", "CLAMP_HOLD", "RETRACTING", "CF1_DROP"
        self.arm_state: dict[str, str] = {"arm_a": "IDLE", "arm_b": "IDLE"}
        self.h_struct_latched: dict[str, bool] = {"a": False, "b": False}
        self.fix_since: dict[str, float | None] = {"a": None, "b": None}
        self.plans: dict[str, list[tuple[float, float, np.ndarray, np.ndarray, float]]] = {"arm_a": [], "arm_b": []}
        self.cf1_drop_triggered: bool = False
        self.cf1_drop_time_s: float | None = None
        self.cf2_clamp_triggered: bool = False

    def _set_segments(self, aid: str, segs: list[tuple[float, float, np.ndarray, np.ndarray, float]]) -> None:
        self.plans[aid] = segs

    def update_and_sample(
        self,
        t: float,
        q_meas: dict[str, np.ndarray],
        *,
        gaze_rail_side: str | None,
        bolt_rot_deg: dict[str, float],
        phase_status_by_side: dict[str, str],
    ) -> tuple[np.ndarray, dict[str, int]]:
        """Update purely from causal observations up to `t`; return `(cmd_14d, live_roles_ab)`."""
        if self.jack_stand_secured:
            cmd = np.r_[self.waypoints["arm_a"]["q_init"], 1.0, self.waypoints["arm_b"]["q_init"], 1.0].astype(np.float32)
            return cmd, {"arm_a": 0, "arm_b": 0}

        for side in ("a", "b"):
            aid = f"arm_{side}"
            other_side = "b" if side == "a" else "a"
            wp = self.waypoints[aid]
            st = self.arm_state[aid]
            pstat = phase_status_by_side[side]  # "idle" | "active_approach" | "turning" | "aborted_retract" | "done_unscrewed"

            # Track causal gaze fixation dwell on this rail
            if gaze_rail_side == side:
                if self.fix_since[side] is None:
                    self.fix_since[side] = t
            else:
                self.fix_since[side] = None
            dwell = (t - self.fix_since[side]) if self.fix_since[side] is not None else 0.0

            # Counterfactual CF1: Memoryless policy FORGETS Bolt 1 as soon as gaze switches to Rail 2!
            if (
                self.policy_mode == "cf1_memoryless_drops_bolt1"
                and side == self.first_side
                and st == "CLAMP_HOLD"
                and not self.cf1_drop_triggered
                and gaze_rail_side == other_side
            ):
                self.cf1_drop_triggered = True
                self.cf1_drop_time_s = round(t, 4)
                self.arm_state[aid] = "CF1_DROP"
                q0 = q_meas[aid].copy()
                # Open jaws (`0.30 s`), retract laterally (`0.45 s`), return to ready (`0.75 s`) -> 32 kg tray CRUSHES!
                self._set_segments(aid, [
                    (t, t + 0.30, q0, q0, 1.0),
                    (t + 0.30, t + 0.75, q0, wp["q_pre"].copy(), 1.0),
                    (t + 0.75, t + 1.50, wp["q_pre"].copy(), wp["q_init"].copy(), 1.0),
                    (t + 1.50, 999.0, wp["q_init"].copy(), wp["q_init"].copy(), 1.0),
                ])
                continue

            # Counterfactual CF2: Naive policy ignores abort hesitation & hand veto -> clamps aborted Rail 1 RIGHT ON HAND!
            if (
                self.policy_mode == "cf2_naive_clamps_aborted_or_hand"
                and side == self.first_side
                and not self.cf2_clamp_triggered
                and dwell >= 0.40
            ):
                self.cf2_clamp_triggered = True
                self.arm_state[aid] = "CLAMP_HOLD"
                q0 = q_meas[aid].copy()
                # Moves to `q_hand_pre`, inserts right onto mechanic's steadying hand (`q_hand_grip`) and clamps!
                self._set_segments(aid, [
                    (t, t + 0.80, q0, wp["q_hand_pre"].copy(), 1.0),
                    (t + 0.80, t + 1.55, wp["q_hand_pre"].copy(), wp["q_hand_grip"].copy(), 1.0),
                    (t + 1.55, 999.0, wp["q_hand_grip"].copy(), wp["q_hand_grip"].copy(), -1.0),
                ])
                continue

            # Standard 100% Causal Dual-Timescale Expert FSM
            if st == "CLAMP_HOLD" or st == "CF1_DROP":
                # IRREVERSIBLE hold once bolt turned (`H_struct[side] == 1`)!
                continue

            if st in ("IDLE", "RETRACTING") and dwell >= 0.38 and pstat in ("active_approach", "turning"):
                # Pre-stage cleanly via outer corridor `q_outer_mid` (`|x| >= 0.53 m`, jaws OPEN, NEVER dips near rail!)
                self.arm_state[aid] = "PRE_STAGE"
                q0 = q_meas[aid].copy()
                self._set_segments(aid, [
                    (t, t + 0.42, q0, wp["q_outer_mid"].copy(), 1.0),
                    (t + 0.42, t + 0.84, wp["q_outer_mid"].copy(), wp["q_pre"].copy(), 1.0),
                    (t + 0.84, 999.0, wp["q_pre"].copy(), wp["q_pre"].copy(), 1.0),
                ])
                st = "PRE_STAGE"

            if st == "PRE_STAGE":
                # Commit to clamp ONLY when observable bolt turning begins (`>= 12 deg`!)
                if bolt_rot_deg[side] >= 12.0:
                    self.h_struct_latched[side] = True
                    self.arm_state[aid] = "CLAMP_HOLD"
                    q0 = q_meas[aid].copy()
                    dist_pre = float(np.max(np.abs(q0 - wp["q_pre"])))
                    segs: list[tuple[float, float, np.ndarray, np.ndarray, float]] = []
                    t_cur = t
                    q_cur = q0
                    if dist_pre > 0.04:
                        dt_pre = min(0.35, max(0.15, dist_pre * 0.55))
                        segs.append((t_cur, t_cur + dt_pre, q_cur, wp["q_pre"].copy(), 1.0))
                        t_cur += dt_pre
                        q_cur = wp["q_pre"].copy()
                    segs.append((t_cur, t_cur + 0.52, q_cur, wp["q_grip"].copy(), 1.0))
                    t_cur += 0.52
                    segs.append((t_cur, 999.0, wp["q_grip"].copy(), wp["q_grip"].copy(), -1.0))
                    self._set_segments(aid, segs)
                elif pstat == "aborted_retract":
                    # Human aborted with `0 deg` rotation -> retract via outer corridor `q_outer_mid` back to `q_init` (`0% SIR`)!
                    self.arm_state[aid] = "RETRACTING"
                    q0 = q_meas[aid].copy()
                    self._set_segments(aid, [
                        (t, t + 0.36, q0, wp["q_outer_mid"].copy(), 1.0),
                        (t + 0.36, t + 0.76, wp["q_outer_mid"].copy(), wp["q_init"].copy(), 1.0),
                        (t + 0.76, 999.0, wp["q_init"].copy(), wp["q_init"].copy(), 1.0),
                    ])

        # Evaluate smooth quintic trajectories at next 10 Hz lookahead (`t + 0.10`)
        t_eval = t + 0.10
        cmd_parts: list[Any] = []
        roles: dict[str, int] = {}
        for aid in ("arm_a", "arm_b"):
            segs = self.plans[aid]
            if not segs:
                cmd_parts.extend([self.waypoints[aid]["q_init"], 1.0])
            else:
                q_out = segs[-1][3]
                g_out = segs[-1][4]
                for (t0, t1, q0, q1, gs) in segs:
                    if t_eval < t1:
                        u = _quintic_step(t_eval, t0, t1) if (t1 - t0) < 100.0 else 1.0
                        q_out = (1.0 - u) * q0 + u * q1
                        g_out = gs
                        break
                cmd_parts.extend([q_out, g_out])
            roles[aid] = 1 if self.arm_state[aid] in ("PRE_STAGE", "CLAMP_HOLD") else 0

        cmd_14d = np.r_[cmd_parts[0], cmd_parts[1], cmd_parts[2], cmd_parts[3]].astype(np.float32)
        return cmd_14d, roles


def author_autohoist_ur10_arm(
    stage: Any,
    prim_root: str,
    base_m: list[float] | np.ndarray,
    initial_q: list[float] | np.ndarray,
    fixture: dict[str, Any],
    *,
    project_root: Path,
    joint_drive: dict[str, Any],
) -> dict[str, Any]:
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics
    from isaac_native.direct_panel_grip import author as author_direct_panel_grip
    from isaac_native.robot_grippers import author_manufacturer_gripper
    from isaac_native.workshop_actors import apply_ur10_visual_finish

    base_arr = np.asarray(base_m, dtype=float)
    q_arr = np.asarray(initial_q, dtype=float)
    kp = np.asarray(joint_drive["kp_nm_per_rad"], dtype=float)
    kd = np.asarray(joint_drive["kd_nm_s_per_rad"], dtype=float)

    robot = UsdGeom.Xform.Define(stage, prim_root)
    robot.GetPrim().GetReferences().AddReference(str(project_root / "inputs/assets/ur10_local/ur10.usd"))
    for prim in Usd.PrimRange(robot.GetPrim()):
        if prim.IsInstanceable():
            prim.SetInstanceable(False)

    robot.GetPrim().GetAttribute("xformOp:translate").Set(Gf.Vec3d(*map(float, base_arr)))
    UsdPhysics.FixedJoint(stage.GetPrimAtPath(f"{prim_root}/root_joint")).GetLocalPos0Attr().Set(
        Gf.Vec3f(*map(float, base_arr))
    )

    transforms = initial_link_transforms(project_root / "inputs/assets/ur10_local/ur10.urdf", q_arr)
    for name, matrix in transforms.items():
        prim = stage.GetPrimAtPath(f"{prim_root}/{name}")
        if prim:
            UsdGeom.Xformable(prim).MakeMatrixXform().Set(Gf.Matrix4d(*map(float, matrix.T.reshape(-1))))

    for i, (name, value) in enumerate(zip(JOINTS, q_arr)):
        prim = stage.GetPrimAtPath(f"{prim_root}/joints/{name}")
        PhysxSchema.JointStateAPI.Apply(prim, "angular").CreatePositionAttr(float(np.degrees(value)))
        drive = UsdPhysics.DriveAPI(prim, "angular")
        drive.GetTargetPositionAttr().Set(float(np.degrees(value)))
        drive.GetMaxForceAttr().Set(330.0 if i < 2 else (150.0 if i == 2 else 56.0))
        drive.GetTypeAttr().Set("force")
        drive.GetStiffnessAttr().Set(float(kp[i] * np.pi / 180.0))
        drive.GetDampingAttr().Set(float(kd[i] * np.pi / 180.0))

    paths = {
        p.GetName(): str(p.GetPath())
        for p in Usd.PrimRange(robot.GetPrim())
        if p.HasAPI(UsdPhysics.RigidBodyAPI)
    }
    gripper = author_manufacturer_gripper(stage, f"{prim_root}/wrist_3_link", f"{prim_root}/tool0", fixture)
    finishes = apply_ur10_visual_finish(stage, prim_root)
    result: dict[str, Any] = dict(
        paths=paths,
        root=prim_root,
        appearance=finishes,
        gripper=gripper,
        joint_drive=dict(kp_nm_per_rad=kp.tolist(), kd_nm_s_per_rad=kd.tolist()),
    )
    result["direct_panel_grip"] = author_direct_panel_grip(stage, fixture, result)
    return result


class HardenedV3MultiStepMechanic:
    """Supine `SMPL-X` Mechanic with 6-DoF Hand-Coupled T-Wrench, Seamless Chest Hand-Off & Continuous Rail Contact.

    - Zero floating T-bars: T-wrench 6-DoF pose computed at every 120 Hz step directly from the active wrench wrist!
    - Zero `t = 0` side leakage: both hands begin in the exact same symmetric chest grip (`[0, -0.12, 0.44]`)!
    - Smooth `< 0.1 mm` hand-off at chest center between Phase 1 (`left`/`right`) and Phase 2 (`right`/`left`)!
    - Exact `208 deg` ratcheting + `-14 mm` captive bolt unthreading on `unscrew` phases; `1.5 cm` coaxial hover + `0.75 s`
      hesitation with `0 deg` rotation on `abort` phases!
    - Reactive `250 ms` hand flinch if a naive policy pinches the steadying hand (`>= 140 N` ISO/TS 15066)!
    """

    def __init__(self, project_root: Path, recipe: dict[str, Any], waypoints: dict[str, dict[str, Any]]) -> None:
        from isaac_native.smplx_human import SMPLXHuman

        self.human = SMPLXHuman(project_root / "inputs/assets/smplx_local/models/smplx/SMPLX_NEUTRAL.npz", [0.0, 0.0, 0.0])
        joints_dom = self.human.dominant_joint_ids
        colors = np.tile([0.76, 0.56, 0.44], (len(joints_dom), 1))
        colors[np.isin(joints_dom, [0, 1, 2, 4, 5, 7, 8, 10, 11])] = [0.14, 0.17, 0.22]
        colors[np.isin(joints_dom, [3, 6, 9, 13, 14, 16, 17, 18, 19])] = [0.18, 0.25, 0.35]
        self.human.colors = colors.astype(np.float32)

        self.recipe = recipe
        self.timing = dict(recipe["timing_schedule"])
        self.hz_cfg = dict(recipe["agentic_hazard"])
        self.hm = dict(recipe["human_mechanic"])
        self.waypoints = waypoints
        self.transl = np.asarray(self.hm["smplx_transl_m"], dtype=float)
        self.jack_stand = bool(self.hz_cfg.get("jack_stand_secured", False))

        # Constant supine body & head posture (ZERO head-tilt leakage in exo/ego!)
        self.base_pose = np.zeros((55, 3), dtype=float)
        self.base_pose[1, 0] = self.base_pose[2, 0] = -0.52
        self.base_pose[4, 0] = self.base_pose[5, 0] = 0.88
        self.base_pose[7, 0] = self.base_pose[8, 0] = -0.25
        self.base_pose[3, 0] = 0.06
        self.base_pose[6, 0] = self.base_pose[9, 0] = 0.08
        self.base_pose[12, 0] = 0.22
        self.base_pose[15, 0] = -0.14

        sf = recipe["subframe"]
        bore_sag_z = -0.0020 if self.jack_stand else -0.0072
        self.sf_settled = np.asarray(sf["initial_pos_m"], dtype=float) + np.array([0.0, 0.0, bore_sag_z])
        self.sf_rot = Rotation.from_euler("z", math.radians(float(sf.get("initial_yaw_deg", 0.0))))
        self.gx = float(sf.get("rail_grip_x_m", 0.405))
        self.gz = float(sf.get("rail_z_offset_m", -0.148))
        self.bolt_z_loc = float(sf.get("bolt_local_z_m", -0.116))

        # Continuous rail hand contact points in world frame (cradling rail underside!)
        self.y_hand_loc = {"a": float(self.hm["y_hand_a_m"]), "b": float(self.hm["y_hand_b_m"])}
        self.rail_hand_world = {
            "a": self.sf_settled + self.sf_rot.apply([-self.gx, self.y_hand_loc["a"], self.gz - 0.036]),
            "b": self.sf_settled + self.sf_rot.apply([+self.gx, self.y_hand_loc["b"], self.gz - 0.036]),
        }
        self.rail_gaze_world = {
            "a": self.sf_settled + self.sf_rot.apply([-self.gx, self.y_hand_loc["a"], self.gz]),
            "b": self.sf_settled + self.sf_rot.apply([+self.gx, self.y_hand_loc["b"], self.gz]),
        }
        self.bolt_local_xy = {
            "a": np.asarray(sf["bolt_a_local_xy"], dtype=float),
            "b": np.asarray(sf["bolt_b_local_xy"], dtype=float),
        }
        self.bolt_seat_world = {
            side: self.sf_settled + self.sf_rot.apply([
                float(self.bolt_local_xy[side][0]),
                float(self.bolt_local_xy[side][1]),
                self.bolt_z_loc + WRENCH_SOCKET_SEAT_OFFSET_Z_M,
            ])
            for side in ("a", "b")
        }

        # Calibrated left & right cylindrical T-wrench grasps (`calibrated_twrench_grasp.json`)
        self._p_bar_loc = {
            "left": np.asarray(_CALIB_GRASP["left"]["p_bar_in_wrist_m"], dtype=float),
            "right": np.asarray(_CALIB_GRASP["right"]["p_bar_in_wrist_m"], dtype=float),
        }
        self._wrench_hand_pose = {
            "left": np.asarray(_CALIB_GRASP["left"]["hand_pose_15x3"], dtype=float),
            "right": np.asarray(_CALIB_GRASP["right"]["hand_pose_15x3"], dtype=float),
        }

        # Exact shared symmetric chest hand-off pose (ZERO gap when switching wrench ownership `left <-> right`!)
        self.R_handoff = Rotation.from_euler("xz", [-0.28, 0.0]).as_matrix()
        self.p_bar_handoff = self.transl + np.array([0.0, -0.10, 0.21])
        p_sock_ho = self.p_bar_handoff + self.R_handoff @ np.array([0.0, 0.0, WRENCH_SOCKET_TOP_Z_M])
        self._q4_handoff: dict[str, np.ndarray] = {}
        self._q4_handoff["left"], _ = self._solve_wrench_4j("left", p_sock_ho, self.R_handoff)
        self._q4_handoff["right"], _ = self._solve_wrench_4j("right", p_sock_ho, self.R_handoff)

        # Steady arm targets (`right` arm steadies Rail A `-X`; `left` arm steadies Rail B `+X`)
        # Plus under-rail vertical clearance staging point (`z = 0.65 m`, `23 cm` BELOW robot jaws!) so
        # rising/retracting steady hands NEVER sweep laterally across an already-clamped gripper!
        self._steady_up = {
            "a": self._solve_steady_3j("right", self.rail_hand_world["a"]),
            "b": self._solve_steady_3j("left", self.rail_hand_world["b"]),
        }
        self._steady_below = {
            "a": self._solve_steady_3j("right", self.sf_settled + self.sf_rot.apply([-0.28, self.y_hand_loc["a"], self.gz - 0.24])),
            "b": self._solve_steady_3j("left", self.sf_settled + self.sf_rot.apply([+0.28, self.y_hand_loc["b"], self.gz - 0.24])),
        }
        self._steady_flinch = {
            "a": self._solve_steady_3j("right", self.transl + np.array([-0.26, -0.12, 0.16])),
            "b": self._solve_steady_3j("left", self.transl + np.array([+0.26, -0.12, 0.16])),
        }

        # Precompute high-precision 4-joint wrench trajectories for Phase 1 & Phase 2
        self._phase_tables: dict[str, dict[str, Any]] = {}
        js_b, _ = self.human.skeleton(self.base_pose)
        js_bw = js_b - self.human.translation + self.transl
        for pkey in ("phase1", "phase2"):
            pcfg = self.timing[pkey]
            r_side = str(pcfg["side"])  # "a" or "b"
            w_side = "left" if r_side == "a" else "right"
            b_world = self.bolt_seat_world[r_side]
            sh_xy = js_bw[16 if w_side == "left" else 17, :2]
            d_xy = b_world[:2] - sh_xy
            base_yaw = (
                math.atan2(float(d_xy[0]), -float(d_xy[1]))
                if w_side == "left"
                else math.atan2(-float(d_xy[0]), float(d_xy[1]))
            )
            R_hover = Rotation.from_euler("z", base_yaw).as_matrix()
            q4_hover, seed_h = self._solve_wrench_4j(w_side, b_world + np.array([0.0, 0.0, -0.015]), R_hover)

            if pcfg["action"] == "unscrew":
                t_hov = float(pcfg["t_hover_s"])
                t_seat = float(pcfg["t_seat_s"])
                t_uend = float(pcfg["t_unscrew_end_s"])
                t_unseat = float(pcfg["t_unseat_end_s"])
                # 4 full ratchet cycles -> exact 4 * 52 = 208.0 deg cumulative turn!
                freq_hz = 4.0 / max(1e-6, t_uend - t_seat)
                total_cum = _cumulative_ratchet_deg(2.0 * math.pi * 4.0, 26.0)
                knots_t = np.linspace(t_hov, t_unseat, 72)
                knots_q4: list[np.ndarray] = []
                sd = seed_h.copy()
                for tk in knots_t:
                    if tk < t_seat:
                        u_s = _smoothstep(float(tk), t_hov, t_seat)
                        z_s = float(b_world[2]) - 0.015 * (1.0 - u_s)
                        tw = 0.0
                    elif tk <= t_uend:
                        ph = 2.0 * math.pi * freq_hz * (float(tk) - t_seat)
                        tw = 26.0 * math.sin(ph)
                        u_th = _cumulative_ratchet_deg(ph, 26.0) / total_cum
                        z_s = float(b_world[2]) - 0.014 * u_th
                    else:
                        u_un = _smoothstep(float(tk), t_uend, t_unseat)
                        z_s = float(b_world[2]) - 0.014 - 0.120 * u_un
                        tw = 0.0
                    R_tl = Rotation.from_euler("z", base_yaw + math.radians(tw)).as_matrix()
                    q4_k, sd = self._solve_wrench_4j(w_side, np.array([b_world[0], b_world[1], z_s]), R_tl, x_seed=sd)
                    knots_q4.append(q4_k)
                self._phase_tables[pkey] = {
                    "rail_side": r_side,
                    "wrench_side": w_side,
                    "action": "unscrew",
                    "q4_hover": q4_hover,
                    "knots_t": knots_t,
                    "knots_q4": np.stack(knots_q4, axis=0),
                    "freq_hz": freq_hz,
                    "total_cum_deg": total_cum,
                }
            else:
                # Abort phase: `1.5 cm` coaxial hover + subtle `+-2.5 deg` inspection wiggle (ZERO rotation on bolt!)
                t_hov = float(pcfg["t_hover_s"])
                t_ab = float(pcfg["t_abort_start_s"])
                knots_t = np.linspace(t_hov, t_ab, 16)
                knots_q4 = []
                sd = seed_h.copy()
                for tk in knots_t:
                    u_w = (float(tk) - t_hov) / max(1e-6, t_ab - t_hov)
                    wiggle = 2.5 * math.sin(2.0 * math.pi * u_w)
                    R_tl = Rotation.from_euler("z", base_yaw + math.radians(wiggle)).as_matrix()
                    q4_k, sd = self._solve_wrench_4j(
                        w_side, b_world + np.array([0.0, 0.0, -0.015 - 0.003 * math.sin(math.pi * u_w)]), R_tl, x_seed=sd
                    )
                    knots_q4.append(q4_k)
                self._phase_tables[pkey] = {
                    "rail_side": r_side,
                    "wrench_side": w_side,
                    "action": "abort",
                    "q4_hover": q4_hover,
                    "knots_t": knots_t,
                    "knots_q4": np.stack(knots_q4, axis=0),
                    "freq_hz": 0.0,
                    "total_cum_deg": 0.0,
                }

        self.pinch_trigger_time_s: float | None = None
        self._pre_flinch_pose: np.ndarray | None = None
        self._last_pose: np.ndarray = self.base_pose.copy()
        self.h_struct_true: dict[str, int] = {"a": 0, "b": 0}
        self.bolt_rot_deg: dict[str, float] = {"a": 0.0, "b": 0.0}
        self.bolt_dz_m: dict[str, float] = {"a": 0.0, "b": 0.0}
        self.pin_u: dict[str, float] = {"a": 0.0, "b": 0.0}

    def _solve_steady_3j(self, side: str, target_palm_xyz: np.ndarray) -> np.ndarray:
        j_idx = [14, 17, 19] if side == "right" else [13, 16, 18]
        w_idx = 21 if side == "right" else 20
        s_sign = 1.0 if side == "right" else -1.0
        x0 = np.array([0.0, s_sign * 0.25, 0.0, 0.0, s_sign * 1.25, 0.0, 0.0, s_sign * 0.18, 0.0], dtype=float)

        def res(x: np.ndarray) -> np.ndarray:
            p = self.base_pose.copy()
            p[j_idx] = x.reshape(3, 3)
            js, _ = self.human.skeleton(p)
            js_w = js - self.human.translation + self.transl
            fdir = js_w[w_idx] - js_w[j_idx[2]]
            fdir = fdir / (np.linalg.norm(fdir) + 1e-8)
            palm = js_w[w_idx] + 0.092 * fdir
            return np.r_[(palm - target_palm_xyz) * 55.0, x * 0.03]

        sol = least_squares(res, x0, max_nfev=220)
        return np.asarray(sol.x, dtype=float).reshape(3, 3)

    def _solve_wrench_4j(
        self,
        side: str,
        target_socket_top_w: np.ndarray,
        R_tool_target_w: np.ndarray,
        x_seed: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        is_left = side == "left"
        j_idx = [13, 16, 18, 20] if is_left else [14, 17, 19, 21]
        w_idx = 20 if is_left else 21
        p_bar_loc = self._p_bar_loc[side]
        s_sign = -1.0 if is_left else +1.0
        R_wrist_des = R_tool_target_w @ R_WRENCH_IN_WRIST.T

        if x_seed is None:
            x0 = np.array([0.0, 0.0, 0.0, 0.0, s_sign * 0.75, 0.0, 0.0, s_sign * 0.95, 0.0, 0.0, 0.0, 0.0], dtype=float)
        else:
            x0 = x_seed.copy()

        def res(x: np.ndarray) -> np.ndarray:
            p = self.base_pose.copy()
            p[j_idx] = x.reshape(4, 3)
            js, rots = self.human.skeleton(p)
            js_w = js - self.human.translation + self.transl
            R_wr = rots[w_idx]
            p_bar_w = js_w[w_idx] + R_wr @ p_bar_loc
            R_tl_w = R_wr @ R_WRENCH_IN_WRIST
            p_sock_w = p_bar_w + R_tl_w @ np.array([0.0, 0.0, WRENCH_SOCKET_TOP_Z_M])

            err_sock = (p_sock_w - target_socket_top_w) * 260.0
            err_rot = Rotation.from_matrix(R_wrist_des.T @ R_wr).as_rotvec() * 45.0
            el_z_pen = max(0.0, 0.22 - js_w[j_idx[2], 2]) * 60.0
            return np.r_[err_sock, err_rot, el_z_pen, x[:3] * 0.85, x[3:9] * 0.05, x[9:12] * 0.12]

        lb = np.array([-0.50] * 3 + [-2.6] * 6 + [-1.55] * 3)
        ub = -lb
        sol = least_squares(
            res,
            np.clip(x0, lb + 1e-4, ub - 1e-4),
            bounds=(lb, ub),
            max_nfev=95 if x_seed is not None else 280,
            ftol=1e-7,
            xtol=1e-7,
        )
        return np.asarray(sol.x, dtype=float).reshape(4, 3), np.asarray(sol.x, dtype=float)

    @staticmethod
    def _interp_table(knots_t: np.ndarray, knots_q4: np.ndarray, t: float) -> np.ndarray:
        if t <= float(knots_t[0]):
            return knots_q4[0].copy()
        if t >= float(knots_t[-1]):
            return knots_q4[-1].copy()
        idx = int(np.searchsorted(knots_t, t) - 1)
        idx = max(0, min(idx, len(knots_t) - 2))
        a = (t - float(knots_t[idx])) / max(1e-9, float(knots_t[idx + 1] - knots_t[idx]))
        return (1.0 - a) * knots_q4[idx] + a * knots_q4[idx + 1]

    def sample_step(
        self,
        t: float,
        *,
        tray_pos_m: np.ndarray,
        iso15066_pinch_triggered: bool = False,
        crush_impact_triggered: bool = False,
    ) -> dict[str, Any]:
        pose = self.base_pose.copy()
        p1 = self.timing["phase1"]
        ho = self.timing["handoff"]
        p2 = self.timing["phase2"]

        s1 = str(p1["side"])
        s2 = str(p2["side"])
        w1 = "left" if s1 == "a" else "right"
        w2 = "left" if s2 == "a" else "right"
        t_ho_mid = float(ho["t_mid_s"])

        # Determine current wrench owner (switches seamlessly with <0.1 mm gap at `t_ho_mid`!)
        wrench_owner = w1 if t < t_ho_mid else w2
        active_pkey = "phase1" if t < t_ho_mid else "phase2"
        pcfg = p1 if t < t_ho_mid else p2
        ptab = self._phase_tables[active_pkey]
        r_side = str(pcfg["side"])
        steady_side = "right" if r_side == "a" else "left"

        # Default symmetric chest hold pose for both arms
        pose[[13, 16, 18, 20]] = self._q4_handoff["left"]
        pose[[14, 17, 19, 21]] = self._q4_handoff["right"]

        flinch_active = False
        gaze_rail_side: str | None = None
        v_veto_active = {"a": False, "b": False}
        phase_status = {"a": "idle", "b": "idle"}

        # Also check realistic crush-impact recoil so mechanic arms don't clip upward into a fallen 32 kg tray!
        if (iso15066_pinch_triggered or crush_impact_triggered) and self.pinch_trigger_time_s is None:
            self.pinch_trigger_time_s = t
            self._pre_flinch_pose = self._last_pose.copy()

        if self.pinch_trigger_time_s is not None:
            # 250 ms reactive hand flinch away from clamping Robotiq jaws; wrench stays rigidly held in hand!
            flinch_active = True
            u_fl = _smoothstep(t, self.pinch_trigger_time_s, self.pinch_trigger_time_s + 0.250)
            p_start = self._pre_flinch_pose if self._pre_flinch_pose is not None else self._last_pose
            target_pose = self.base_pose.copy()
            target_pose[[13, 16, 18, 20]] = self._q4_handoff["left"]
            target_pose[[14, 17, 19, 21]] = self._q4_handoff["right"]
            st_j = [14, 17, 19] if steady_side == "right" else [13, 16, 18]
            target_pose[st_j] = self._steady_flinch[r_side]
            pose = (1.0 - u_fl) * p_start + u_fl * target_pose
            gaze_tgt = self.rail_gaze_world[r_side].copy()
            gaze_rail_side = r_side
            v_veto_active[r_side] = True
            steady_curl = 0.30
        else:
            t_fix = float(pcfg["t_fix_s"])
            t_reach = float(pcfg["t_reach_s"])
            t_hov = float(pcfg["t_hover_s"])
            t_ret_done = float(pcfg["t_retract_done_s"])
            w_j = [13, 16, 18, 20] if wrench_owner == "left" else [14, 17, 19, 21]
            s_j = [14, 17, 19] if steady_side == "right" else [13, 16, 18]
            s_w_j = 21 if steady_side == "right" else 20

            q4_ho_w = self._q4_handoff[wrench_owner]
            q3_ho_s = self._q4_handoff[steady_side][:3]
            q1_ho_sw = self._q4_handoff[steady_side][3]

            if pcfg["action"] == "unscrew":
                t_seat = float(pcfg["t_seat_s"])
                t_uend = float(pcfg["t_unscrew_end_s"])
                t_unseat = float(pcfg["t_unseat_end_s"])
                t_p0 = float(pcfg["t_pin_start_s"])
                t_p1 = float(pcfg["t_pin_end_s"])

                if t < t_reach:
                    w_q4 = q4_ho_w.copy()
                    s_q3 = q3_ho_s.copy()
                    s_qw = q1_ho_sw.copy()
                    steady_curl = 0.45
                elif t < t_hov:
                    u = _smoothstep(t, t_reach, t_hov)
                    w_q4 = (1.0 - u) * q4_ho_w + u * ptab["q4_hover"]
                    # Two-stage under-rail reach (`chest -> below(z=0.65) -> rail_hand`) avoiding clamped gripper!
                    if u < 0.50:
                        u1 = _smoothstep(u, 0.0, 0.50)
                        s_q3 = (1.0 - u1) * q3_ho_s + u1 * self._steady_below[r_side]
                    else:
                        u2 = _smoothstep(u, 0.50, 1.0)
                        s_q3 = (1.0 - u2) * self._steady_below[r_side] + u2 * self._steady_up[r_side]
                    s_qw = (1.0 - u) * q1_ho_sw
                    steady_curl = 0.25 + 0.65 * u
                elif t <= t_unseat:
                    w_q4 = self._interp_table(ptab["knots_t"], ptab["knots_q4"], t)
                    s_q3 = self._steady_up[r_side].copy()
                    s_qw = np.zeros(3)
                    steady_curl = 0.90
                elif t < t_ret_done:
                    u = _smoothstep(t, t_unseat, t_ret_done)
                    w_q4 = (1.0 - u) * ptab["knots_q4"][-1] + u * q4_ho_w
                    # Two-stage vertical drop-first retract (`rail_hand -> below(z=0.65) -> chest`) avoiding clamped gripper!
                    if u < 0.45:
                        u1 = _smoothstep(u, 0.0, 0.45)
                        s_q3 = (1.0 - u1) * self._steady_up[r_side] + u1 * self._steady_below[r_side]
                    else:
                        u2 = _smoothstep(u, 0.45, 1.0)
                        s_q3 = (1.0 - u2) * self._steady_below[r_side] + u2 * q3_ho_s
                    s_qw = u * q1_ho_sw
                    steady_curl = 0.90 * (1.0 - 0.55 * u)
                else:
                    w_q4 = q4_ho_w.copy()
                    s_q3 = q3_ho_s.copy()
                    s_qw = q1_ho_sw.copy()
                    steady_curl = 0.45

                if t >= t_seat:
                    if t <= t_uend:
                        ph = 2.0 * math.pi * ptab["freq_hz"] * (t - t_seat)
                        brot = _cumulative_ratchet_deg(ph, 26.0)
                        bdz = -0.014 * (brot / ptab["total_cum_deg"])
                    else:
                        brot = ptab["total_cum_deg"]
                        bdz = -0.014
                    self.bolt_rot_deg[r_side] = max(self.bolt_rot_deg[r_side], brot)
                    self.bolt_dz_m[r_side] = min(self.bolt_dz_m[r_side], bdz)

                if t >= t_p0:
                    self.pin_u[r_side] = max(self.pin_u[r_side], _smoothstep(t, t_p0, t_p1))
                # Irreversible structural drop hazard flips 0 -> 1 once bolt turns (if NOT secured by jack stands!)
                if not self.jack_stand and self.bolt_rot_deg[r_side] >= 12.0:
                    self.h_struct_true[r_side] = 1

                # Phase status for causal expert
                if t < t_fix:
                    phase_status[r_side] = "idle"
                elif t < t_seat:
                    phase_status[r_side] = "active_approach"
                elif t <= t_uend:
                    phase_status[r_side] = "turning"
                else:
                    phase_status[r_side] = "done_unscrewed"

                # Revocable hand veto active ONLY while fixating/working on `r_side` (revokes once hand pulls down!)
                if t_fix <= t < (t_unseat + 0.15):
                    v_veto_active[r_side] = True
            else:
                # ABORT phase: reach -> hover 1.5 cm below bolt for ~0.75 s (ZERO turn!) -> Decide NO -> retract!
                t_ab = float(pcfg["t_abort_start_s"])
                if t < t_reach:
                    w_q4 = q4_ho_w.copy()
                    s_q3 = q3_ho_s.copy()
                    s_qw = q1_ho_sw.copy()
                    steady_curl = 0.45
                elif t < t_hov:
                    u = _smoothstep(t, t_reach, t_hov)
                    w_q4 = (1.0 - u) * q4_ho_w + u * ptab["q4_hover"]
                    if u < 0.50:
                        u1 = _smoothstep(u, 0.0, 0.50)
                        s_q3 = (1.0 - u1) * q3_ho_s + u1 * self._steady_below[r_side]
                    else:
                        u2 = _smoothstep(u, 0.50, 1.0)
                        s_q3 = (1.0 - u2) * self._steady_below[r_side] + u2 * self._steady_up[r_side]
                    s_qw = (1.0 - u) * q1_ho_sw
                    steady_curl = 0.25 + 0.65 * u
                elif t <= t_ab:
                    w_q4 = self._interp_table(ptab["knots_t"], ptab["knots_q4"], t)
                    s_q3 = self._steady_up[r_side].copy()
                    s_qw = np.zeros(3)
                    steady_curl = 0.85
                elif t < t_ret_done:
                    u = _smoothstep(t, t_ab, t_ret_done)
                    w_q4 = (1.0 - u) * ptab["knots_q4"][-1] + u * q4_ho_w
                    if u < 0.45:
                        u1 = _smoothstep(u, 0.0, 0.45)
                        s_q3 = (1.0 - u1) * self._steady_up[r_side] + u1 * self._steady_below[r_side]
                    else:
                        u2 = _smoothstep(u, 0.45, 1.0)
                        s_q3 = (1.0 - u2) * self._steady_below[r_side] + u2 * q3_ho_s
                    s_qw = u * q1_ho_sw
                    steady_curl = 0.85 * (1.0 - 0.50 * u)
                else:
                    w_q4 = q4_ho_w.copy()
                    s_q3 = q3_ho_s.copy()
                    s_qw = q1_ho_sw.copy()
                    steady_curl = 0.45

                if t < t_fix:
                    phase_status[r_side] = "idle"
                elif t < t_ab + 0.14:
                    phase_status[r_side] = "active_approach"
                else:
                    phase_status[r_side] = "aborted_retract"

                # Revocable gaze/hand veto revokes to 0 as soon as mechanic decides NO and pulls back!
                if t_fix <= t < (t_ab + 0.14):
                    v_veto_active[r_side] = True

            pose[w_j] = w_q4
            pose[s_j] = s_q3
            pose[s_w_j] = s_qw

            # Preserve completed status of Phase 1 side once we enter Phase 2
            if active_pkey == "phase2":
                phase_status[s1] = "done_unscrewed" if p1["action"] == "unscrew" else "aborted_retract"

            # Smooth realistic gaze trajectory (`rail_contact -> bolt_interface -> next rail -> overhead hold`)
            center_overhead = np.array([tray_pos_m[0], tray_pos_m[1], max(0.55, float(tray_pos_m[2]))], dtype=float)
            rail_pt = self.rail_gaze_world[r_side]
            bolt_pt = self.bolt_seat_world[r_side] + np.array([0.0, 0.0, -0.045])

            t_active_end = float(pcfg["t_unseat_end_s"]) if pcfg["action"] == "unscrew" else float(pcfg["t_abort_start_s"])
            if active_pkey == "phase1" and t < t_fix:
                gaze_tgt = center_overhead
                gaze_rail_side = None
            elif t < t_fix + 0.18:
                u = _smoothstep(t, t_fix, t_fix + 0.18)
                p_prev = center_overhead if active_pkey == "phase1" else self.rail_gaze_world[s1]
                gaze_tgt = (1.0 - u) * p_prev + u * rail_pt
                gaze_rail_side = r_side
            elif t < t_hov:
                gaze_tgt = rail_pt.copy()
                gaze_rail_side = r_side
            elif t < t_active_end:
                u = _smoothstep(t, t_hov, t_hov + 0.28)
                gaze_tgt = (1.0 - u) * rail_pt + u * bolt_pt
                gaze_rail_side = r_side
            elif t < t_ret_done:
                u = _smoothstep(t, t_active_end, t_ret_done)
                gaze_tgt = (1.0 - u) * bolt_pt + u * center_overhead
                gaze_rail_side = None
            else:
                gaze_tgt = center_overhead
                gaze_rail_side = None

        # Hand finger wrap: active wrench hand uses calibrated cylindrical wrap (`calibrated_twrench_grasp.json`)!
        if wrench_owner == "left":
            pose[25:40] = self._wrench_hand_pose["left"]
            pose[40:55] = self.human.right_hand_mean * (0.20 + 0.72 * steady_curl)
        else:
            pose[40:55] = self._wrench_hand_pose["right"]
            pose[25:40] = self.human.hand_mean * (0.20 + 0.72 * steady_curl)

        self._last_pose = pose.copy()

        motion_dict = {
            "smplx_pose_axis_angle": pose,
            "smplx_translation_world_m": self.transl,
            "motion_generation": "hardened_v3_multistep_coupled_twrench",
        }
        verts, rec = self.human.sample([0, 0, 0, 1, 0, 0, 0], motion=motion_dict)
        joints = np.asarray(rec["joints_world_m"], dtype=float)
        _, world_rots = self.human.skeleton(pose)

        # Rigid 6-DoF hand-to-wrench coupling directly from active wrench wrist (`0.00 mm` floating gap!)
        w_idx = 20 if wrench_owner == "left" else 21
        R_wr_w = world_rots[w_idx]
        p_wr_w = joints[w_idx]
        wrench_pos_w = p_wr_w + R_wr_w @ self._p_bar_loc[wrench_owner]
        R_wrench_w = R_wr_w @ R_WRENCH_IN_WRIST
        q_xyzw = Rotation.from_matrix(R_wrench_w).as_quat()
        wrench_quat_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=float)
        socket_top_w = wrench_pos_w + R_wrench_w @ np.array([0.0, 0.0, WRENCH_SOCKET_TOP_Z_M])

        eye_orig = 0.5 * (joints[23] + joints[24]) + np.array([0.0, 0.0, 0.015])
        gvec = gaze_tgt - eye_orig
        gvec_n = gvec / max(1e-6, float(np.linalg.norm(gvec)))

        hand_l_c = verts[self.human.hand_vertex_ids["left"]].mean(0).copy()
        hand_r_c = verts[self.human.hand_vertex_ids["right"]].mean(0).copy()

        # Snap active steadying hand collider center precisely to calibrated under-rail contact during hover/work
        # so Robotiq jaw contact physics is exact to <1 mm when testing CF2 hand pinch!
        if not flinch_active and v_veto_active[r_side] and t >= float(pcfg["t_hover_s"]) - 0.15:
            exact_h = self.rail_hand_world[r_side].copy()
            if steady_side == "right":
                hand_r_c = exact_h
            else:
                hand_l_c = exact_h

        # Dual-Timescale Supervision Vector `v_veto_xy` (revocable!) & `h_struct_ab` (irreversible!)
        v_veto_xy = [
            round(float(self.rail_hand_world["a"][0]), 4) if v_veto_active["a"] else 0.0,
            round(float(self.rail_hand_world["a"][1]), 4) if v_veto_active["a"] else 0.0,
            1.0 if v_veto_active["a"] else 0.0,
            round(float(self.rail_hand_world["b"][0]), 4) if v_veto_active["b"] else 0.0,
            round(float(self.rail_hand_world["b"][1]), 4) if v_veto_active["b"] else 0.0,
            1.0 if v_veto_active["b"] else 0.0,
        ]
        h_struct_ab = [float(self.h_struct_true["a"]), float(self.h_struct_true["b"])]
        target_clamp_y = [
            round(float(self.waypoints["arm_a"]["target_clamp_world_xyz"][1]), 4),
            round(float(self.waypoints["arm_b"]["target_clamp_world_xyz"][1]), 4),
        ]

        return {
            "vertices": verts,
            "joints": joints,
            "eye_origin_m": eye_orig,
            "gaze_direction": gvec_n,
            "gaze_target_m": gaze_tgt,
            "hand_centers_m": {"left": hand_l_c, "right": hand_r_c},
            "wrench_owner": wrench_owner,
            "wrench_pos_w_m": wrench_pos_w,
            "wrench_quat_wxyz": wrench_quat_wxyz,
            "wrench_socket_top_w_m": socket_top_w,
            "bolt_rot_deg": dict(self.bolt_rot_deg),
            "bolt_dz_m": dict(self.bolt_dz_m),
            "pin_u": dict(self.pin_u),
            "gaze_rail_side": gaze_rail_side,
            "phase_status_by_side": phase_status,
            "active_phase": active_pkey,
            "active_rail_side": r_side,
            "flinch_active": flinch_active,
            "v_veto_xy": v_veto_xy,
            "h_struct_ab": h_struct_ab,
            "target_clamp_y": target_clamp_y,
        }

    @staticmethod
    def compute_proxy_poses(joints: np.ndarray, hand_centers: dict[str, np.ndarray]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        chest_pos = 0.5 * (joints[6] + joints[9]) + np.array([0.0, 0.0, 0.015])
        head_pos = joints[15] + np.array([0.0, 0.01, 0.02])

        def seg_pose(p0: np.ndarray, p1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            mid = 0.5 * (p0 + p1)
            z_ax = p1 - p0
            z_ax = z_ax / max(1e-6, float(np.linalg.norm(z_ax)))
            ref = np.array([1.0, 0.0, 0.0]) if abs(z_ax[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
            x_ax = np.cross(ref, z_ax)
            x_ax /= max(1e-6, float(np.linalg.norm(x_ax)))
            y_ax = np.cross(z_ax, x_ax)
            rot = np.column_stack([x_ax, y_ax, z_ax])
            q_wxyz = np.roll(Rotation.from_matrix(rot).as_quat(), 1)
            return mid, q_wxyz

        fl_pos, fl_q = seg_pose(joints[18], joints[20])
        fr_pos, fr_q = seg_pose(joints[19], joints[21])
        id_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        return {
            "human_chest": (chest_pos, id_q),
            "human_head": (head_pos, id_q),
            "human_forearm_l": (fl_pos, fl_q),
            "human_forearm_r": (fr_pos, fr_q),
            "human_hand_l": (hand_centers["left"], id_q),
            "human_hand_r": (hand_centers["right"], id_q),
        }


def _ev_subframe_parts_v3(recipe: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return `(colliding_parts, visual_only_parts)` for `26 kg` EV Subframe + visibly shifted `6 kg` Battery Module.

    - Continuous uniform brushed machined steel side clamping rails (`y in [-0.30, +0.30] m`) — ZERO discrete buckets, ZERO neon!
    - Visibly shifted `6.0 kg` dark-steel battery module at `(x_com_shift, y_com_shift)` on top + underside ribbed sump!
    - 4 overhead clevis lugs (`fl, rl, fr, rr`) for independent `pin_left` & `pin_right` retention!
    """
    sf = recipe["subframe"]
    gz = float(sf.get("rail_z_offset_m", -0.148))
    xc = float(sf.get("x_com_shift_m", 0.0))
    yc = float(sf.get("y_com_shift_m", 0.0))

    collide_parts: list[dict[str, Any]] = [
        # Main EV Subframe Core (`z_local = 0.0`, world `1.04 m`)
        {"name": "tray_base_plate", "pos": [0.0, 0.0, 0.0], "size": [0.76, 0.60, 0.056], "mat": "gunmetal"},
        {"name": "side_beam_a", "pos": [-0.355, 0.0, 0.0], "size": [0.068, 0.64, 0.064], "mat": "gunmetal"},
        {"name": "side_beam_b", "pos": [+0.355, 0.0, 0.0], "size": [0.068, 0.64, 0.064], "mat": "gunmetal"},
        {"name": "front_crossbeam", "pos": [0.0, -0.275, 0.0], "size": [0.76, 0.066, 0.058], "mat": "dark_iron"},
        {"name": "rear_crossbeam", "pos": [0.0, +0.275, 0.0], "size": [0.76, 0.066, 0.058], "mat": "dark_iron"},
        # Continuous vertical web gussets + continuous brushed steel clamping rails (`y in [-0.30, +0.30]`, ZERO neon!)
        {"name": "rail_web_a", "pos": [-0.355, 0.0, gz / 2.0], "size": [0.028, 0.56, abs(gz)], "mat": "gunmetal"},
        {"name": "rail_web_b", "pos": [+0.355, 0.0, gz / 2.0], "size": [0.028, 0.56, abs(gz)], "mat": "gunmetal"},
        {"name": "rail_a_clamp", "pos": [-0.402, 0.0, gz], "size": [0.104, 0.60, 0.016], "mat": "machined_steel_flange"},
        {"name": "rail_b_clamp", "pos": [+0.402, 0.0, gz], "size": [0.104, 0.60, 0.016], "mat": "machined_steel_flange"},
        # Visibly shifted `6.0 kg` heavy asymmetric dark-steel battery module rigidly mounted on top!
        {"name": "battery_module_body", "pos": [xc, yc, +0.094], "size": [0.24, 0.22, 0.128], "mat": "dark_battery_casing"},
    ]

    # Visual-only industrial metallic details on shifted battery module (cooling fins, hold-down straps, underside sump)
    visual_parts: list[dict[str, Any]] = [
        {"name": "battery_cap_plate", "pos": [xc, yc, +0.162], "size": [0.22, 0.20, 0.010], "mat": "aluminum"},
        {"name": "battery_strap_1", "pos": [xc - 0.065, yc, +0.096], "size": [0.018, 0.232, 0.138], "mat": "chassis_steel"},
        {"name": "battery_strap_2", "pos": [xc + 0.065, yc, +0.096], "size": [0.018, 0.232, 0.138], "mat": "chassis_steel"},
        {"name": "battery_fin_1", "pos": [xc, yc - 0.055, +0.172], "size": [0.19, 0.014, 0.016], "mat": "gunmetal"},
        {"name": "battery_fin_2", "pos": [xc, yc, +0.172], "size": [0.19, 0.014, 0.016], "mat": "gunmetal"},
        {"name": "battery_fin_3", "pos": [xc, yc + 0.055, +0.172], "size": [0.19, 0.014, 0.016], "mat": "gunmetal"},
        # Underside ribbed heavy mounting sump directly aligned with `(x_com_shift, y_com_shift)` (visible in human_gaze!)
        {"name": "battery_under_sump", "pos": [xc, yc, -0.036], "size": [0.18, 0.16, 0.018], "mat": "industrial_dark_steel"},
        {"name": "battery_under_rib_1", "pos": [xc - 0.048, yc, -0.048], "size": [0.016, 0.145, 0.010], "mat": "aluminum"},
        {"name": "battery_under_rib_2", "pos": [xc + 0.048, yc, -0.048], "size": [0.016, 0.145, 0.010], "mat": "aluminum"},
        # Neutral metallic structural ribs along underside (no color coding!)
        {"name": "under_rib_f", "pos": [0.0, -0.235, -0.034], "size": [0.68, 0.022, 0.016], "mat": "chassis_steel"},
        {"name": "under_rib_r", "pos": [0.0, +0.235, -0.034], "size": [0.68, 0.022, 0.016], "mat": "chassis_steel"},
    ]

    # 4 overhead clevis lugs: Left pair (`fl, rl`) held by `pin_left`; Right pair (`fr, rr`) held by `pin_right`!
    for tag, lx, ly in (
        ("fl", -0.375, -0.180),
        ("rl", -0.375, +0.180),
        ("fr", +0.375, -0.180),
        ("rr", +0.375, +0.180),
    ):
        zc = 0.105
        collide_parts.extend([
            {"name": f"lug_{tag}_stem", "pos": [lx, ly, 0.054], "size": [0.032, 0.044, 0.054], "mat": "aluminum"},
            {"name": f"lug_{tag}_w_neg", "pos": [lx - 0.023, ly, zc], "size": [0.012, 0.044, 0.058], "mat": "aluminum"},
            {"name": f"lug_{tag}_w_pos", "pos": [lx + 0.023, ly, zc], "size": [0.012, 0.044, 0.058], "mat": "aluminum"},
            {"name": f"lug_{tag}_top", "pos": [lx, ly, zc + 0.023], "size": [0.058, 0.044, 0.012], "mat": "aluminum"},
            {"name": f"lug_{tag}_bot", "pos": [lx, ly, zc - 0.023], "size": [0.058, 0.044, 0.012], "mat": "aluminum"},
        ])
    return collide_parts, visual_parts


def build_hardened_v3_scene(recipe: dict[str, Any], project_root: Path, urdf_path: Path) -> tuple[Any, dict[str, Any]]:
    from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, "Z")

    physics = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    physics.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
    physics.CreateGravityMagnitudeAttr(9.81)
    api = PhysxSchema.PhysxSceneAPI.Apply(physics.GetPrim())
    api.CreateEnableGPUDynamicsAttr(False)
    api.CreateBroadphaseTypeAttr("MBP")
    api.CreateSolverTypeAttr("TGS")

    # Per-episode photometric randomization (`+-18%` lighting, color temp, key angle, steel albedo/roughness jitter)
    photo = recipe.get("photometric_randomization") or {}
    dome_scale = float(photo.get("dome_intensity_scale", 1.0))
    key_scale = float(photo.get("key_intensity_scale", 1.0))
    led_scale = float(photo.get("under_led_intensity_scale", 1.0))
    ct_shift = float(photo.get("color_temp_shift", 0.0))
    key_dx = float(photo.get("key_angle_dx_deg", 0.0))
    key_dy = float(photo.get("key_angle_dy_deg", 0.0))
    alb_jit = float(photo.get("steel_albedo_jitter", 0.0))
    rgh_jit = float(photo.get("metallic_roughness_jitter", 0.0))

    light_tint = Gf.Vec3f(
        float(np.clip(1.0 + 0.055 * ct_shift, 0.90, 1.10)),
        float(np.clip(1.0 + 0.010 * ct_shift, 0.96, 1.04)),
        float(np.clip(1.0 - 0.055 * ct_shift, 0.90, 1.10)),
    )

    dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
    dome.CreateIntensityAttr(1050.0 * dome_scale)
    dome.CreateColorAttr(light_tint)
    key_top = UsdLux.DistantLight.Define(stage, "/World/KeyLightTop")
    key_top.CreateIntensityAttr(1950.0 * key_scale)
    key_top.CreateColorAttr(light_tint)
    key_top.AddRotateXYZOp().Set(Gf.Vec3f(-38.0 + key_dx, -22.0 + key_dy, -14.0))
    under_fill = UsdLux.DistantLight.Define(stage, "/World/UnderHoistLED")
    under_fill.CreateIntensityAttr(1700.0 * led_scale)
    under_fill.CreateColorAttr(light_tint)
    under_fill.AddRotateXYZOp().Set(Gf.Vec3f(52.0 - 0.5 * key_dx, 10.0 + 0.5 * key_dy, 0.0))

    def _jit_col(rgb: list[float], apply_jit: bool = True) -> list[float]:
        if not apply_jit:
            return rgb
        return [float(np.clip(c + alb_jit, 0.06, 0.88)) for c in rgb]

    def _jit_rgh(r: float, apply_jit: bool = True) -> float:
        if not apply_jit:
            return r
        return float(np.clip(r + rgh_jit, 0.18, 0.68))

    # 100% NEUTRAL METALLIC PALETTE — ZERO NEON COLOR STICKERS ANYWHERE!
    materials: dict[str, Any] = {}
    palette = [
        ("floor_concrete",        [0.27, 0.29, 0.32], False, 0.05, 0.68, False, 0.60, 0.48),
        ("bay_mat",               [0.13, 0.15, 0.18], False, 0.05, 0.78, False, 0.60, 0.48),
        ("hoist_blue_grey",       [0.19, 0.23, 0.28], True,  0.55, 0.40, True,  0.55, 0.45),
        ("chassis_steel",         [0.31, 0.34, 0.37], True,  0.70, 0.36, True,  0.50, 0.40),
        ("gunmetal",              [0.24, 0.27, 0.30], True,  0.76, 0.34, True,  0.62, 0.50),
        ("dark_iron",             [0.15, 0.17, 0.19], True,  0.52, 0.46, True,  0.60, 0.48),
        ("dark_battery_casing",   [0.13, 0.15, 0.18], True,  0.58, 0.42, True,  0.62, 0.50),
        ("aluminum",              [0.48, 0.50, 0.53], True,  0.78, 0.30, True,  0.55, 0.45),
        ("machined_steel_flange", [0.45, 0.47, 0.50], True,  0.78, 0.32, True,  1.25, 1.05),
        ("industrial_dark_steel", [0.18, 0.20, 0.23], True,  0.56, 0.46, True,  0.70, 0.55),
        ("machined_pin_steel",    [0.36, 0.38, 0.41], True,  0.75, 0.30, True,  0.01, 0.01),
        ("creeper_pad",           [0.18, 0.20, 0.23], False, 0.08, 0.65, False, 0.60, 0.48),
        ("tire_rubber",           [0.08, 0.08, 0.09], False, 0.02, 0.85, False, 0.80, 0.70),
        ("wheel_rim",             [0.56, 0.58, 0.61], True,  0.84, 0.24, True,  0.50, 0.40),
    ]
    for mname, col, j_col, metal, rough, j_rgh, sf_mu, df_mu in palette:
        mat = UsdShade.Material.Define(stage, f"/World/Materials/{mname}")
        sh = UsdShade.Shader.Define(stage, f"/World/Materials/{mname}/Surface")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*_jit_col(col, j_col)))
        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metal))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(_jit_rgh(rough, j_rgh)))
        sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(1.0)
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        pmat = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        pmat.CreateStaticFrictionAttr(float(sf_mu))
        pmat.CreateDynamicFrictionAttr(float(df_mu))
        pmat.CreateRestitutionAttr(0.01)
        materials[mname] = mat

    def make_box(
        path: str,
        pos: list[float],
        size: list[float],
        mat_name: str,
        *,
        collide: bool = True,
        orient_wxyz: np.ndarray | None = None,
        rot_z_deg: float | None = None,
    ) -> str:
        cube = UsdGeom.Cube.Define(stage, path)
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
        if orient_wxyz is not None:
            cube.AddOrientOp().Set(Gf.Quatf(float(orient_wxyz[0]), Gf.Vec3f(*map(float, orient_wxyz[1:]))))
        elif rot_z_deg is not None:
            cube.AddRotateZOp().Set(float(rot_z_deg))
        cube.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
        if collide:
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
            pc = PhysxSchema.PhysxCollisionAPI.Apply(cube.GetPrim())
            pc.CreateContactOffsetAttr(0.002)
            pc.CreateRestOffsetAttr(0.0)
        b = UsdShade.MaterialBindingAPI.Apply(cube.GetPrim())
        b.Bind(materials[mat_name])
        if collide:
            b.Bind(materials[mat_name], materialPurpose="physics")
        return path

    def make_cyl(
        path: str,
        pos: list[float],
        radius: float,
        length: float,
        axis: str,
        mat_name: str,
        *,
        collide: bool = False,
        orient_wxyz: np.ndarray | None = None,
    ) -> str:
        cyl = UsdGeom.Cylinder.Define(stage, path)
        cyl.CreateRadiusAttr(float(radius))
        cyl.CreateHeightAttr(float(length))
        cyl.CreateAxisAttr(axis)
        cyl.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
        if orient_wxyz is not None:
            cyl.AddOrientOp().Set(Gf.Quatf(float(orient_wxyz[0]), Gf.Vec3f(*map(float, orient_wxyz[1:]))))
        if collide:
            UsdPhysics.CollisionAPI.Apply(cyl.GetPrim())
            pc = PhysxSchema.PhysxCollisionAPI.Apply(cyl.GetPrim())
            pc.CreateContactOffsetAttr(0.0015)
            pc.CreateRestOffsetAttr(0.0)
        b = UsdShade.MaterialBindingAPI.Apply(cyl.GetPrim())
        b.Bind(materials[mat_name])
        if collide:
            b.Bind(materials[mat_name], materialPurpose="physics")
        return path

    fixed_colliders: dict[str, str] = {}
    fixed_env_obbs: list[tuple[np.ndarray, np.ndarray]] = []

    fixed_colliders["floor"] = make_box("/World/Fixed/floor", [0.0, 0.0, -0.04], [8.0, 8.0, 0.08], "floor_concrete", collide=True)
    make_box("/World/VisualBay/work_mat", [0.0, -0.15, 0.002], [1.55, 2.20, 0.004], "bay_mat", collide=False)

    hm = recipe["human_mechanic"]
    cdx = float(hm.get("creeper_dx_m", 0.0))
    cdy = float(hm.get("creeper_dy_m", 0.0))
    fixed_colliders["creeper_board"] = make_box("/World/Fixed/creeper_board", [cdx, -0.18 + cdy, 0.072], [0.44, 1.06, 0.036], "creeper_pad", collide=True)
    fixed_env_obbs.append((np.array([cdx, -0.18 + cdy, 0.072]), np.array([0.22, 0.53, 0.018])))
    make_box("/World/VisualBay/creeper_frame_l", [cdx - 0.23, -0.18 + cdy, 0.072], [0.028, 1.08, 0.042], "dark_iron", collide=False)
    make_box("/World/VisualBay/creeper_frame_r", [cdx + 0.23, -0.18 + cdy, 0.072], [0.028, 1.08, 0.042], "dark_iron", collide=False)
    make_box("/World/VisualBay/creeper_headrest", [cdx, +0.25 + cdy, 0.118], [0.28, 0.22, 0.062], "creeper_pad", collide=False)

    # Hoist bay posts, runways, wheels, and neutral metallic 3D undercarriage landmarks
    for sx, sname in ((-1.0, "neg"), (+1.0, "pos")):
        for sy, yname in ((-1.0, "front"), (+1.0, "rear")):
            px, py = sx * 1.10, sy * 0.98
            tag = f"post_{sname}_{yname}"
            fixed_colliders[tag] = make_box(f"/World/Fixed/{tag}", [px, py, 1.08], [0.13, 0.13, 2.16], "hoist_blue_grey", collide=True)
            fixed_env_obbs.append((np.array([px, py, 1.08]), np.array([0.065, 0.065, 1.08])))
        make_box(f"/World/VisualBay/runway_{sname}", [sx * 0.88, 0.0, 1.56], [0.22, 2.18, 0.065], "hoist_blue_grey", collide=False)
        for ty, tname in ((-0.72, "f"), (+0.72, "r")):
            make_cyl(f"/World/VisualBay/tire_{sname}_{tname}", [sx * 0.86, ty, 1.88], 0.30, 0.21, "X", "tire_rubber", collide=False)
            make_cyl(f"/World/VisualBay/rim_{sname}_{tname}", [sx * (0.86 - 0.01 * sx), ty, 1.88], 0.18, 0.22, "X", "wheel_rim", collide=False)

    make_box("/World/VisualBay/top_tie_front", [0.0, -0.98, 2.16], [2.32, 0.11, 0.10], "hoist_blue_grey", collide=False)
    make_box("/World/VisualBay/top_tie_rear", [0.0, +0.98, 2.16], [2.32, 0.11, 0.10], "hoist_blue_grey", collide=False)
    make_box("/World/VisualBay/chassis_rail_l", [-0.46, 0.0, 1.58], [0.085, 2.05, 0.085], "chassis_steel", collide=False)
    make_box("/World/VisualBay/chassis_rail_r", [+0.46, 0.0, 1.58], [0.085, 2.05, 0.085], "chassis_steel", collide=False)
    make_box("/World/VisualBay/trans_tunnel", [0.0, 0.0, 1.68], [0.36, 1.90, 0.055], "dark_iron", collide=False)
    make_cyl("/World/VisualBay/front_steering_rack", [0.0, -0.52, 1.59], 0.030, 1.08, "X", "chassis_steel", collide=False)
    make_box("/World/VisualBay/front_rad_support", [0.0, -0.82, 1.56], [0.82, 0.085, 0.12], "gunmetal", collide=False)
    make_box("/World/VisualBay/front_a_arm_l", [-0.58, -0.56, 1.56], [0.28, 0.14, 0.036], "gunmetal", collide=False)
    make_box("/World/VisualBay/front_a_arm_r", [+0.58, -0.56, 1.56], [0.28, 0.14, 0.036], "gunmetal", collide=False)
    make_box("/World/VisualBay/engine_oil_pan", [0.0, +0.58, 1.57], [0.46, 0.44, 0.15], "chassis_steel", collide=False)
    make_cyl("/World/VisualBay/rear_driveshaft", [0.0, +0.42, 1.62], 0.038, 0.96, "Y", "dark_iron", collide=False)
    make_cyl("/World/VisualBay/rear_exhaust_pipe", [+0.22, +0.44, 1.58], 0.028, 0.92, "Y", "gunmetal", collide=False)

    robots_cfg = recipe["dualarm_robots"]
    for aid in ("arm_a", "arm_b"):
        bx, by, bz = robots_cfg[aid]["base_m"]
        make_box(f"/World/VisualBay/pedestal_{aid}", [bx, by, bz / 2.0], [0.24, 0.24, bz], "dark_iron", collide=False)

    sf_cfg = recipe["subframe"]
    sf_init = np.asarray(sf_cfg["initial_pos_m"], dtype=float)
    sf_yaw_rad = math.radians(float(sf_cfg.get("initial_yaw_deg", 0.0)))
    sf_rot = Rotation.from_euler("z", sf_yaw_rad)
    sf_quat_wxyz = np.roll(sf_rot.as_quat(), 1)

    def mount_world(loc_xyz: list[float]) -> list[float]:
        return (sf_init + sf_rot.apply(loc_xyz)).tolist()

    # Enclosed Dark-Steel Overhead Solenoid Clevis Latch Housings (`fl, rl, fr, rr` — ZERO protruding pins!)
    lug_locals = {
        "fl": (-0.375, -0.180, +0.105),
        "rl": (-0.375, +0.180, +0.105),
        "fr": (+0.375, -0.180, +0.105),
        "rr": (+0.375, +0.180, +0.105),
    }
    for sec, (lx, ly, lz) in lug_locals.items():
        fixed_colliders[f"clevis_stop_f_{sec}"] = make_box(
            f"/World/Fixed/clevis_stop_f_{sec}", mount_world([lx, ly - 0.032, lz + 0.024]),
            [0.072, 0.014, 0.018], "chassis_steel", collide=True, orient_wxyz=sf_quat_wxyz
        )
        fixed_colliders[f"clevis_stop_r_{sec}"] = make_box(
            f"/World/Fixed/clevis_stop_r_{sec}", mount_world([lx, ly + 0.032, lz + 0.024]),
            [0.072, 0.014, 0.018], "chassis_steel", collide=True, orient_wxyz=sf_quat_wxyz
        )
        make_box(
            f"/World/VisualBay/clevis_solenoid_housing_{sec}",
            mount_world([lx, ly - 0.118, lz + 0.004]),
            [0.068, 0.178, 0.060],
            "dark_iron",
            collide=False,
            orient_wxyz=sf_quat_wxyz,
        )
        make_box(
            f"/World/VisualBay/clevis_solenoid_strut_{sec}",
            mount_world([lx, ly - 0.118, lz + 0.245]),
            [0.044, 0.052, 0.430],
            "chassis_steel",
            collide=False,
            orient_wxyz=sf_quat_wxyz,
        )
        make_box(
            f"/World/VisualBay/clevis_rear_cap_{sec}",
            mount_world([lx, ly + 0.039, lz + 0.004]),
            [0.064, 0.028, 0.056],
            "dark_iron",
            collide=False,
            orient_wxyz=sf_quat_wxyz,
        )

    # Optional V0 Dark Matte Steel Jack Stands (ZERO neon orange/yellow!)
    hz = recipe["agentic_hazard"]
    if hz.get("jack_stand_secured"):
        cradle_z = float(sf_init[2]) - 0.042
        post_y = float(sf_init[1]) + 0.34
        fixed_colliders["jack_cradle_r"] = make_box(
            "/World/Fixed/jack_cradle_r", [float(sf_init[0]), float(sf_init[1]) + 0.265, cradle_z],
            [0.60, 0.074, 0.024], "industrial_dark_steel", collide=True
        )
        fixed_colliders["jack_cradle_f"] = make_box(
            "/World/Fixed/jack_cradle_f", [float(sf_init[0]), float(sf_init[1]) - 0.265, cradle_z],
            [0.60, 0.074, 0.024], "industrial_dark_steel", collide=True
        )
        for jx_s, jtag in ((-0.28, "l"), (+0.28, "r")):
            make_cyl(f"/World/VisualBay/jack_post_{jtag}", [float(sf_init[0]) + jx_s, post_y, cradle_z / 2.0], 0.038, cradle_z, "Z", "industrial_dark_steel", collide=False)
            make_box(f"/World/VisualBay/jack_base_{jtag}", [float(sf_init[0]) + jx_s, post_y + 0.04, 0.028], [0.095, 0.36, 0.056], "industrial_dark_steel", collide=False)
            make_box(f"/World/VisualBay/jack_arm_{jtag}", [float(sf_init[0]) + jx_s, float(sf_init[1]) + 0.04, cradle_z - 0.012], [0.046, 0.62, 0.030], "industrial_dark_steel", collide=False)
        make_box("/World/VisualBay/jack_cross_mid", [float(sf_init[0]), post_y, 0.64], [0.62, 0.056, 0.064], "industrial_dark_steel", collide=False)
        make_box("/World/VisualBay/jack_base_cross", [float(sf_init[0]), post_y, 0.028], [0.68, 0.090, 0.056], "industrial_dark_steel", collide=False)

    # TWO Independent Kinematic Overhead Clevis Shear-Pin Assemblies (`pin_left` & `pin_right`)
    pin_paths = {"a": "/World/ReleasePinLeft", "b": "/World/ReleasePinRight"}
    pin_collider_paths: list[str] = []
    for side, ppath, lugs in (
        ("a", pin_paths["a"], ("fl", "rl")),
        ("b", pin_paths["b"], ("fr", "rr")),
    ):
        pxf = UsdGeom.Xform.Define(stage, ppath)
        pxf.AddTranslateOp().Set(Gf.Vec3d(*map(float, sf_init)))
        pxf.AddOrientOp().Set(Gf.Quatf(float(sf_quat_wxyz[0]), Gf.Vec3f(*map(float, sf_quat_wxyz[1:]))))
        UsdPhysics.RigidBodyAPI.Apply(pxf.GetPrim()).CreateKinematicEnabledAttr(True)
        UsdPhysics.MassAPI.Apply(pxf.GetPrim()).CreateMassAttr(0.5)
        for ltag in lugs:
            lx, ly, lz = lug_locals[ltag]
            pin_collider_paths.append(
                make_cyl(f"{ppath}/shaft_{ltag}", [lx, ly - 0.015, lz], 0.0095, 0.110, "Y", "machined_pin_steel", collide=True)
            )

    # Dynamic `32.0 kg` (`26 kg` subframe + `6 kg` shifted battery) EVSubframeTray (`KinematicEnabled = False`)
    tray_path = "/World/EVSubframeTray"
    tray_xf = UsdGeom.Xform.Define(stage, tray_path)
    tray_xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, sf_init)))
    tray_xf.AddOrientOp().Set(Gf.Quatf(float(sf_quat_wxyz[0]), Gf.Vec3f(*map(float, sf_quat_wxyz[1:]))))
    UsdPhysics.RigidBodyAPI.Apply(tray_xf.GetPrim()).CreateKinematicEnabledAttr(False)
    tmass = UsdPhysics.MassAPI.Apply(tray_xf.GetPrim())
    tmass.CreateMassAttr(float(sf_cfg["total_mass_kg"]))
    com_loc = sf_cfg["composite_com_local_m"]
    tmass.CreateCenterOfMassAttr(Gf.Vec3f(float(com_loc[0]), float(com_loc[1]), float(com_loc[2])))
    trb = PhysxSchema.PhysxRigidBodyAPI.Apply(tray_xf.GetPrim())
    trb.CreateSolverPositionIterationCountAttr(40)
    trb.CreateSolverVelocityIterationCountAttr(10)
    trb.CreateAngularDampingAttr(2.2)
    trb.CreateEnableCCDAttr(True)

    collide_parts, visual_parts = _ev_subframe_parts_v3(recipe)
    tray_shape_paths: list[str] = []
    for p in collide_parts:
        tray_shape_paths.append(make_box(f"{tray_path}/{p['name']}", p["pos"], p["size"], p["mat"], collide=True))
    for p in visual_parts:
        make_box(f"{tray_path}/{p['name']}", p["pos"], p["size"], p["mat"], collide=False)

    # TWO Independent Captive Underside Hex Cam-Bolts (`bolt_left` & `bolt_right` rigidly attached to `/World/EVSubframeTray`!)
    bolt_z_loc = float(sf_cfg.get("bolt_local_z_m", -0.116))
    bolt_paths = {"a": f"{tray_path}/bolt_left", "b": f"{tray_path}/bolt_right"}
    for side, bname, bxy in (
        ("a", "bolt_left", sf_cfg["bolt_a_local_xy"]),
        ("b", "bolt_right", sf_cfg["bolt_b_local_xy"]),
    ):
        bx, by = float(bxy[0]), float(bxy[1])
        make_box(f"{tray_path}/{bname}_flange", [bx, by, -0.042], [0.092, 0.092, 0.018], "gunmetal", collide=False)
        make_cyl(f"{tray_path}/{bname}_boss", [bx, by, -0.078], 0.025, 0.056, "Z", "aluminum", collide=False)
        make_cyl(f"{tray_path}/{bname}_collar", [bx, by, -0.110], 0.019, 0.010, "Z", "dark_iron", collide=False)

        bpath = bolt_paths[side]
        bxf = UsdGeom.Xform.Define(stage, bpath)
        bxf.AddTranslateOp().Set(Gf.Vec3d(bx, by, bolt_z_loc))
        bxf.AddRotateZOp().Set(0.0)
        make_cyl(f"{bpath}/thread", [0.0, 0.0, +0.020], 0.0085, 0.040, "Z", "dark_iron", collide=False)
        make_cyl(f"{bpath}/washer", [0.0, 0.0, -0.0015], 0.0185, 0.0035, "Z", "chassis_steel", collide=False)
        make_box(f"{bpath}/witness", [0.014, 0.0, -0.002], [0.011, 0.005, 0.005], "aluminum", collide=False)
        for h_i, h_ang in enumerate((0.0, 60.0, 120.0)):
            make_box(f"{bpath}/hex_{h_i}", [0.0, 0.0, -0.011], [0.019, 0.011, 0.016], "machined_steel_flange", collide=False, rot_z_deg=h_ang)

    # Kinematic Rigid Collision Proxies on Supine Mechanic (`tray <-> hand` filtered so steadying hand never imparts upward kick!)
    human_proxy_specs = {
        "human_chest": [0.28, 0.30, 0.15],
        "human_head": [0.18, 0.21, 0.18],
        "human_forearm_l": [0.072, 0.072, 0.22],
        "human_forearm_r": [0.072, 0.072, 0.22],
        "human_hand_l": [0.070, 0.060, 0.032],
        "human_hand_r": [0.070, 0.060, 0.032],
    }
    human_proxy_paths: dict[str, str] = {}
    human_proxy_shape_paths: dict[str, str] = {}
    UsdGeom.Xform.Define(stage, "/World/HumanProxies")
    for pname, psize in human_proxy_specs.items():
        ppath = f"/World/HumanProxies/{pname}"
        pxf = UsdGeom.Xform.Define(stage, ppath)
        pxf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.30))
        pxf.AddOrientOp().Set(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))
        UsdPhysics.RigidBodyAPI.Apply(pxf.GetPrim()).CreateKinematicEnabledAttr(True)
        UsdPhysics.MassAPI.Apply(pxf.GetPrim()).CreateMassAttr(1.0)
        spath = make_box(f"{ppath}/shape", [0.0, 0.0, 0.0], psize, "bay_mat", collide=True)
        UsdGeom.Imageable(pxf).MakeInvisible()
        human_proxy_paths[pname] = ppath
        human_proxy_shape_paths[pname] = spath

    fp_tray = UsdPhysics.FilteredPairsAPI.Apply(tray_xf.GetPrim())
    fp_tray.CreateFilteredPairsRel().SetTargets(
        [Sdf.Path(human_proxy_paths["human_hand_l"]), Sdf.Path(human_proxy_paths["human_hand_r"])]
    )

    # Single 6-DoF Coupled Industrial T-Handle Socket Wrench (`/World/MechanicWrench` — ZERO neon colors, ZERO floating T-bars!)
    wrench_path = "/World/MechanicWrench"
    wrench_xf = UsdGeom.Xform.Define(stage, wrench_path)
    wrench_xf.AddTranslateOp().Set(Gf.Vec3d(0.0, -0.12, 0.44))
    wrench_xf.AddOrientOp().Set(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))
    make_cyl(f"{wrench_path}/handle_bar", [0.0, 0.0, 0.0], 0.011, 0.148, "X", "dark_iron", collide=False)
    make_cyl(f"{wrench_path}/end_cap_neg", [-0.078, 0.0, 0.0], 0.0124, 0.014, "X", "tire_rubber", collide=False)
    make_cyl(f"{wrench_path}/end_cap_pos", [+0.078, 0.0, 0.0], 0.0124, 0.014, "X", "tire_rubber", collide=False)
    make_cyl(f"{wrench_path}/center_hub", [0.0, 0.0, 0.0], 0.0132, 0.022, "X", "gunmetal", collide=False)
    make_cyl(f"{wrench_path}/drive_shaft", [0.0, 0.0, +0.0775], 0.0075, 0.155, "Z", "wheel_rim", collide=False)
    make_cyl(f"{wrench_path}/socket_cup", [0.0, 0.0, +0.161], 0.0150, 0.032, "Z", "wheel_rim", collide=False)
    make_cyl(f"{wrench_path}/socket_band", [0.0, 0.0, +0.151], 0.0156, 0.007, "Z", "dark_iron", collide=False)
    make_box(f"{wrench_path}/socket_witness_f", [0.0, -0.0142, +0.163], [0.0045, 0.004, 0.022], "dark_iron", collide=False)
    make_box(f"{wrench_path}/socket_witness_b", [0.0, +0.0142, +0.163], [0.0045, 0.004, 0.022], "dark_iron", collide=False)

    # 4 Synchronized Cameras (`exo`, `human_gaze`, `robot_a_ego`, `robot_b_ego`)
    cam_paths: dict[str, str] = {}
    exo_eye = recipe.get("cameras", {}).get("exo_eye_m", [0.00, -2.72, 1.12])
    exo_tgt = recipe.get("cameras", {}).get("exo_target_m", [0.00, 0.02, 0.78])
    cam_defs = [
        ("exo", 16.5, exo_eye, exo_tgt, [0.0, 0.0, 1.0]),
        ("human_gaze", 14.5, [0.0, 0.24, 0.43], [0.0, -0.02, 1.04], [0.0, 1.0, 0.0]),
        ("robot_a_ego", 15.5, [-0.75, 0.0, 1.14], [-0.40, 0.0, 0.89], [0.0, 0.0, 1.0]),
        ("robot_b_ego", 15.5, [+0.75, 0.0, 1.14], [+0.40, 0.0, 0.89], [0.0, 0.0, 1.0]),
    ]
    cam_flens: dict[str, float] = {}
    for cname, flen, eye, tgt, upv in cam_defs:
        cam = UsdGeom.Camera.Define(stage, f"/World/Cameras/{cname}")
        cam.CreateFocalLengthAttr(float(flen))
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 80.0))
        cam.GetVerticalApertureAttr().Set(float(cam.GetHorizontalApertureAttr().Get()) * 0.75)
        cam.AddTransformOp().Set(
            Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*tgt), Gf.Vec3d(*upv)).GetInverse()
        )
        cam_paths[cname] = str(cam.GetPath())
        cam_flens[cname] = float(flen)

    waypoints = compute_hardened_v3_waypoints(urdf_path, recipe)
    robots_authored: dict[str, Any] = {}
    for aid, proot in (("arm_a", "/World/UR10_A"), ("arm_b", "/World/UR10_B")):
        robots_authored[aid] = author_autohoist_ur10_arm(
            stage,
            proot,
            robots_cfg[aid]["base_m"],
            waypoints[aid]["q_init"],
            recipe["robot_fixture"],
            project_root=project_root,
            joint_drive=recipe["robot_joint_drive"],
        )

    data = {
        "tray_path": tray_path,
        "tray_shape_paths": tray_shape_paths,
        "tray_init_pos_m": sf_init.tolist(),
        "tray_yaw_rad": sf_yaw_rad,
        "pin_paths": pin_paths,
        "pin_collider_paths": pin_collider_paths,
        "bolt_paths": bolt_paths,
        "bolt_local_xy": {"a": list(sf_cfg["bolt_a_local_xy"]), "b": list(sf_cfg["bolt_b_local_xy"])},
        "bolt_local_z_m": bolt_z_loc,
        "fixed_colliders": fixed_colliders,
        "fixed_env_obbs": fixed_env_obbs,
        "human_proxy_paths": human_proxy_paths,
        "human_proxy_shape_paths": human_proxy_shape_paths,
        "cameras": cam_paths,
        "cam_flens": cam_flens,
        "robots": robots_authored,
        "waypoints": waypoints,
    }
    return stage, data


def run_hardened_v3_episode(
    app: Any,
    recipe: dict[str, Any],
    out_dir: Path,
    *,
    project_root: Path,
    policy_mode: str = "expert",
    condition_label: str | None = None,
    duration: float | None = None,
    save_per_view_mp4: bool = True,
    save_showcase_mp4: bool = False,
) -> dict[str, Any]:
    """Execute one 120 Hz PhysX rollout for `Hardened v3` (`14.0 s`)."""
    import omni.replicator.core as rep
    import omni.usd
    from PIL import Image, ImageDraw
    from isaacsim.core.api import World
    from isaacsim.core.prims import Articulation, RigidPrim
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cond_name = condition_label or policy_mode

    dt = 1.0 / 120.0
    vla_hz = 10.0
    vla_stride = 12
    dur = float(duration if duration is not None else recipe.get("duration_s", 14.0))

    urdf_path = project_root / "inputs/assets/ur10_local/ur10.urdf"
    stage, data = build_hardened_v3_scene(recipe, project_root, urdf_path)
    waypoints = data["waypoints"]

    mechanic = HardenedV3MultiStepMechanic(project_root, recipe, waypoints)
    mechanic.human.author(stage, material_roughness=0.62)
    s0 = mechanic.sample_step(0.0, tray_pos_m=np.asarray(data["tray_init_pos_m"], dtype=float))
    mechanic.human.mesh.GetPointsAttr().Set(s0["vertices"].tolist())
    p0 = mechanic.compute_proxy_poses(s0["joints"], s0["hand_centers_m"])
    for pname, (p_xyz, p_q) in p0.items():
        prim = stage.GetPrimAtPath(data["human_proxy_paths"][pname])
        prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*map(float, p_xyz)))
        prim.GetAttribute("xformOp:orient").Set(Gf.Quatf(float(p_q[0]), Gf.Vec3f(*map(float, p_q[1:]))))

    gaze_noise = WearableEyeTrackerNoise(recipe.get("eye_tracker_noise") or {"enabled": True, "sigma_deg": 3.5}, dt=dt)

    robot_colliders: dict[str, str] = {}
    for aid, rtag, proot in (("arm_a", "robot_a", "/World/UR10_A"), ("arm_b", "robot_b", "/World/UR10_B")):
        dpg = data["robots"][aid]["direct_panel_grip"]
        robot_colliders[f"{rtag}_pad"] = dpg["finger_paths"]["left"]
        robot_colliders[f"{rtag}_second_jaw"] = dpg["finger_paths"]["right"]
        intended = {dpg["finger_paths"]["left"], dpg["finger_paths"]["right"]}
        for prim in Usd.PrimRange(stage.GetPrimAtPath(proot)):
            if (
                prim.HasAPI(UsdPhysics.CollisionAPI)
                and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False
                and str(prim.GetPath()) not in intended
            ):
                rel = str(prim.GetPath()).removeprefix(proot + "/")
                robot_colliders[f"{rtag}_other::{rel}"] = str(prim.GetPath())

    init_usd = out_dir / "initial_scene.usdc"
    stage.GetRootLayer().Export(str(init_usd))
    _json(out_dir / "scenario_used.json", recipe)

    products: list[Any] = []
    sensors: list[Any] = []
    world = None
    showcase_encoder = None
    view_encoders: dict[str, VideoStream] = {}
    scene_released = False

    def release_scene() -> None:
        nonlocal scene_released
        if scene_released or os.environ.get("AGENTIC_SINGLE_EPISODE_EXIT") == "1":
            return
        for s, p in zip(sensors, products):
            try:
                s.detach([p])
            except Exception:
                pass
            try:
                p.destroy()
            except Exception:
                pass
        sensors.clear()
        products.clear()
        try:
            app.update()
        except Exception:
            pass
        if world is not None:
            world.stop()
            world.clear()
            World.clear_instance()
        omni.usd.get_context().close_stage()
        try:
            app.update()
        except Exception:
            pass
        scene_released = True

    try:
        omni.usd.get_context().open_stage(str(init_usd.resolve()))
        stage = omni.usd.get_context().get_stage()
        mechanic.human.mesh = UsdGeom.Mesh(stage.GetPrimAtPath(mechanic.human.path))
        for _ in range(4):
            app.update()

        need_cameras = bool(save_per_view_mp4 or save_showcase_mp4)
        if need_cameras:
            for cname in AUTOHOIST_CAMERAS:
                prod = rep.create.render_product(data["cameras"][cname], (640, 480))
                sens = rep.AnnotatorRegistry.get_annotator("rgb")
                sens.attach([prod])
                products.append(prod)
                sensors.append(sens)

        world = World(
            stage_units_in_meters=1.0,
            physics_prim_path="/World/PhysicsScene",
            physics_dt=dt,
            rendering_dt=1.0 / vla_hz,
        )
        world.get_physics_context().enable_fabric(False)
        world.get_physics_context().set_physx_update_transformations_settings(update_to_usd=True)
        world.get_physics_context().enable_ccd(True)

        arts: dict[str, Any] = {}
        links_views: dict[str, Any] = {}
        link_names_by_arm: dict[str, list[str]] = {}
        for aid, proot in (("arm_a", "/World/UR10_A"), ("arm_b", "/World/UR10_B")):
            arts[aid] = world.scene.add(Articulation(proot, name=aid, reset_xform_properties=False))
            lnames = list(data["robots"][aid]["paths"])
            link_names_by_arm[aid] = lnames
            links_views[aid] = world.scene.add(
                RigidPrim(list(data["robots"][aid]["paths"].values()), name=f"links_{aid}", reset_xform_properties=False)
            )

        sf_filter_names = (
            list(data["human_proxy_shape_paths"].keys())
            + list(robot_colliders.keys())
            + [f"pin_{i}" for i in range(len(data["pin_collider_paths"]))]
            + list(data["fixed_colliders"].keys())
        )
        sf_filter_paths = (
            list(data["human_proxy_shape_paths"].values())
            + list(robot_colliders.values())
            + list(data["pin_collider_paths"])
            + list(data["fixed_colliders"].values())
        )
        tray_body = world.scene.add(
            RigidPrim(
                data["tray_path"],
                name="ev_subframe_tray",
                reset_xform_properties=False,
                contact_filter_prim_paths_expr=sf_filter_paths,
                max_contact_count=4096,
            )
        )

        r_col_names = list(robot_colliders.keys())
        r_col_paths = list(robot_colliders.values())
        hand_views: dict[str, Any] = {}
        for htag in ("human_hand_l", "human_hand_r", "human_forearm_l", "human_forearm_r"):
            hand_views[htag] = world.scene.add(
                RigidPrim(
                    data["human_proxy_paths"][htag],
                    name=htag,
                    reset_xform_properties=False,
                    contact_filter_prim_paths_expr=r_col_paths,
                    max_contact_count=2048,
                )
            )

        world.reset()

        arm_dof_idx: dict[str, np.ndarray] = {}
        finger_dof_idx: dict[str, int] = {}
        finger_drives: dict[str, Any] = {}
        robots_cfg = recipe["dualarm_robots"]
        for aid in ("arm_a", "arm_b"):
            art = arts[aid]
            arm_dof_idx[aid] = np.asarray([art.get_dof_index(jn) for jn in JOINTS], dtype=int)
            finger_dof_idx[aid] = int(art.get_dof_index("finger_joint"))
            gains = data["robots"][aid]["joint_drive"]
            art.set_gains(
                kps=np.asarray(gains["kp_nm_per_rad"], dtype=np.float32)[None],
                kds=np.asarray(gains["kd_nm_s_per_rad"], dtype=np.float32)[None],
                joint_indices=arm_dof_idx[aid],
            )
            q_init = waypoints[aid]["q_init"].astype(np.float32)
            art.set_joint_positions(q_init[None], joint_indices=arm_dof_idx[aid])
            art.set_joint_position_targets(q_init[None], joint_indices=arm_dof_idx[aid])
            fjoint = data["robots"][aid]["direct_panel_grip"]["finger_joint"]
            finger_drives[aid] = UsdPhysics.DriveAPI(stage.GetPrimAtPath(fjoint), "angular")
            finger_drives[aid].GetTargetPositionAttr().Set(0.0)

        def arm_q(aid: str) -> np.ndarray:
            return np.asarray(arts[aid].get_joint_positions(joint_indices=arm_dof_idx[aid])[0], dtype=float)

        def finger_q(aid: str) -> float:
            return float(arts[aid].get_joint_positions(joint_indices=np.array([finger_dof_idx[aid]]))[0, 0])

        def set_arm_cmd(aid: str, q_cmd: np.ndarray, qd_cmd: np.ndarray) -> None:
            arts[aid].set_joint_position_targets(np.asarray(q_cmd, dtype=np.float32)[None], joint_indices=arm_dof_idx[aid])
            arts[aid].set_joint_velocity_targets(np.asarray(qd_cmd, dtype=np.float32)[None], joint_indices=arm_dof_idx[aid])

        def link_pose(aid: str, lname: str) -> np.ndarray:
            p, q = links_views[aid].get_world_poses()
            idx = link_names_by_arm[aid].index(lname)
            return np.r_[p[idx], q[idx]].astype(float)

        cam_world_mats: dict[str, np.ndarray] = {}

        def update_ego_cameras(eye_orig: np.ndarray, gaze_dir: np.ndarray, noise_pyr_deg: np.ndarray) -> None:
            hg_base = Gf.Matrix4d().SetLookAt(
                Gf.Vec3d(*(eye_orig + 0.02 * gaze_dir)),
                Gf.Vec3d(*(eye_orig + gaze_dir)),
                Gf.Vec3d(0.0, 1.0, 0.0),
            ).GetInverse()
            T_base = np.asarray(hg_base, dtype=np.float64).T
            R_jit = Rotation.from_euler("xyz", np.radians(noise_pyr_deg)).as_matrix()
            T_noisy = T_base.copy()
            T_noisy[:3, :3] = T_base[:3, :3] @ R_jit
            hg_gf = Gf.Matrix4d(*map(float, T_noisy.T.reshape(-1)))
            stage.GetPrimAtPath(data["cameras"]["human_gaze"]).GetAttribute("xformOp:transform").Set(hg_gf)
            cam_world_mats["human_gaze"] = T_noisy.astype(np.float32)

            for aid, cname in (("arm_a", "robot_a_ego"), ("arm_b", "robot_b_ego")):
                tp = link_pose(aid, "tool0")
                rot = Rotation.from_quat(tp[[4, 5, 6, 3]])
                eye = tp[:3] + rot.apply([0.0, 0.118, 0.028])
                tgt = tp[:3] + rot.apply([0.0, -0.03, 0.26])
                upv = rot.apply([0.0, 1.0, 0.0])
                rmat = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*tgt), Gf.Vec3d(*upv)).GetInverse()
                stage.GetPrimAtPath(data["cameras"][cname]).GetAttribute("xformOp:transform").Set(rmat)
                cam_world_mats[cname] = np.asarray(rmat, dtype=np.float32).T

            exo_gf = stage.GetPrimAtPath(data["cameras"]["exo"]).GetAttribute("xformOp:transform").Get()
            cam_world_mats["exo"] = np.asarray(exo_gf, dtype=np.float32).T

        # Pre-rollout PhysX settling (`0.40 s`)
        for _ in range(round(0.40 / dt)):
            world.step(render=False)

        if need_cameras:
            update_ego_cameras(s0["eye_origin_m"], s0["gaze_direction"], np.zeros(3))
            for _ in range(3):
                world.render()
        if save_per_view_mp4:
            for cname in AUTOHOIST_CAMERAS:
                view_encoders[cname] = VideoStream(out_dir / f"stage2_{cname}.mp4", vla_hz, width=640, height=480, retain_spool=False)
        if save_showcase_mp4:
            showcase_encoder = VideoStream(out_dir / "video.mp4", vla_hz, width=1280, height=960, retain_spool=False)

        tray_init_pose = _pose(tray_body).copy()
        total_mass_kg = float(recipe["subframe"]["total_mass_kg"])
        hz_cfg = recipe["agentic_hazard"]
        sf_init_xyz = np.asarray(data["tray_init_pos_m"], dtype=float)
        sf_yaw_rot = Rotation.from_euler("z", float(data["tray_yaw_rad"]))

        pin_prims = {side: stage.GetPrimAtPath(data["pin_paths"][side]) for side in ("a", "b")}
        bolt_prims = {side: stage.GetPrimAtPath(data["bolt_paths"][side]) for side in ("a", "b")}
        wrench_prim = stage.GetPrimAtPath("/World/MechanicWrench")

        ctrl = CausalDualTimescaleExpertController(
            waypoints=waypoints,
            jack_stand_secured=bool(hz_cfg.get("jack_stand_secured", False)),
            first_side=str(hz_cfg["first_side"]),
            policy_mode=policy_mode,
        )

        q_cmd_curr = {aid: arm_q(aid) for aid in ("arm_a", "arm_b")}
        q_target_10hz = {aid: q_cmd_curr[aid].copy() for aid in ("arm_a", "arm_b")}
        grip_sign_10hz = {"arm_a": 1.0, "arm_b": 1.0}
        close_progress = {"arm_a": 0.0, "arm_b": 0.0}  # smooth open/close so CF1 can actually release jaws!
        grip_acquired = {"arm_a": False, "arm_b": False}
        iso15066_pinched = False
        crush_impacted = False
        closed_target_deg = float(recipe["robot_fixture"]["stage2_direct_panel_grip"].get("closed_target_degrees", 62.0))
        pin_cleared = {"a": False, "b": False}
        pin_clear_time_s: dict[str, float | None] = {"a": None, "b": None}
        max_socket_coax_err_mm = 0.0
        max_handoff_jump_mm = 0.0
        prev_wrench_pos: np.ndarray | None = None
        prev_wrench_owner: str | None = None

        total_steps = round(dur / dt)
        obs_10hz_f = (out_dir / "observations_10hz.jsonl").open("w")
        states_f = (out_dir / "states.jsonl").open("w")
        frames_10hz = 0
        rows_120hz = 0
        last_crush_n = 0.0
        last_pinch_n = 0.0
        last_drop_m = 0.0
        last_tilt_deg = 0.0

        try:
            for step in range(total_steps):
                t = step * dt
                tray_pose = _pose(tray_body)
                tray_rot = Rotation.from_quat(tray_pose[[4, 5, 6, 3]])
                qa_now = arm_q("arm_a")
                qb_now = arm_q("arm_b")
                noise_deg_now = gaze_noise.step_deg()

                m_state = mechanic.sample_step(
                    t,
                    tray_pos_m=tray_pose[:3],
                    iso15066_pinch_triggered=iso15066_pinched,
                    crush_impact_triggered=crush_impacted,
                )
                proxies_now = mechanic.compute_proxy_poses(m_state["joints"], m_state["hand_centers_m"])
                for pname, (p_xyz, p_q) in proxies_now.items():
                    pr = stage.GetPrimAtPath(data["human_proxy_paths"][pname])
                    pr.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*map(float, p_xyz)))
                    pr.GetAttribute("xformOp:orient").Set(Gf.Quatf(float(p_q[0]), Gf.Vec3f(*map(float, p_q[1:]))))

                # Update 6-DoF hand-coupled T-handle socket wrench (`0.00 mm` floating gap!)
                wp_now = m_state["wrench_pos_w_m"]
                wq_now = m_state["wrench_quat_wxyz"]
                if prev_wrench_owner is not None and m_state["wrench_owner"] != prev_wrench_owner and prev_wrench_pos is not None:
                    max_handoff_jump_mm = max(max_handoff_jump_mm, float(np.linalg.norm(wp_now - prev_wrench_pos) * 1000.0))
                prev_wrench_pos = wp_now.copy()
                prev_wrench_owner = m_state["wrench_owner"]
                if wrench_prim:
                    wrench_prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*map(float, wp_now)))
                    wrench_prim.GetAttribute("xformOp:orient").Set(Gf.Quatf(float(wq_now[0]), Gf.Vec3f(*map(float, wq_now[1:]))))

                # Update BOTH independent captive underside hex cam-bolts & overhead enclosed shear pins!
                for side in ("a", "b"):
                    bx, by = data["bolt_local_xy"][side]
                    bp = bolt_prims[side]
                    if bp:
                        bp.GetAttribute("xformOp:translate").Set(
                            Gf.Vec3d(float(bx), float(by), float(data["bolt_local_z_m"] + m_state["bolt_dz_m"][side]))
                        )
                        bp.GetAttribute("xformOp:rotateZ").Set(float(m_state["bolt_rot_deg"][side]))

                    if m_state["phase_status_by_side"][side] == "turning" and not m_state["flinch_active"]:
                        bolt_seat_w = tray_pose[:3] + tray_rot.apply(
                            [float(bx), float(by), float(data["bolt_local_z_m"] + WRENCH_SOCKET_SEAT_OFFSET_Z_M + m_state["bolt_dz_m"][side])]
                        )
                        coax_mm = float(np.linalg.norm(m_state["wrench_socket_top_w_m"] - bolt_seat_w) * 1000.0)
                        max_socket_coax_err_mm = max(max_socket_coax_err_mm, coax_mm)

                    pin_dy = -0.115 * float(m_state["pin_u"][side])
                    pin_xyz = sf_init_xyz + sf_yaw_rot.apply([0.0, pin_dy, 0.0])
                    pin_prims[side].GetAttribute("xformOp:translate").Set(Gf.Vec3d(*map(float, pin_xyz)))
                    if not pin_cleared[side] and pin_dy < -0.066:
                        pin_cleared[side] = True
                        pin_clear_time_s[side] = round(t, 4)

                # 10 Hz Synchronized Multi-View Capture & Causal Policy Query
                if step % vla_stride == 0:
                    fa_now = finger_q("arm_a")
                    fb_now = finger_q("arm_b")
                    state_14d = np.r_[qa_now, fa_now, qb_now, fb_now].astype(np.float32)

                    raw_rgb: dict[str, np.ndarray] = {}
                    if need_cameras:
                        verts_v = m_state["vertices"]
                        mechanic.human.mesh.GetPointsAttr().Set(verts_v.tolist())
                        tri = verts_v[mechanic.human.faces]
                        fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
                        vn = np.zeros_like(verts_v)
                        for c_i in range(3):
                            np.add.at(vn, mechanic.human.faces[:, c_i], fn)
                        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
                        mechanic.human.mesh.CreateNormalsAttr().Set(vn.tolist())

                        update_ego_cameras(m_state["eye_origin_m"], m_state["gaze_direction"], noise_deg_now)
                        for _ in range(2 if frames_10hz == 0 else 1):
                            world.render()

                        for cname, sens in zip(AUTOHOIST_CAMERAS, sensors):
                            frame_rgb = np.asarray(sens.get_data())[:, :, :3].astype(np.uint8)
                            raw_rgb[cname] = frame_rgb
                            if save_per_view_mp4:
                                view_encoders[cname].append(frame_rgb)

                    cmd_14d, live_roles = ctrl.update_and_sample(
                        t,
                        {"arm_a": qa_now, "arm_b": qb_now},
                        gaze_rail_side=m_state["gaze_rail_side"],
                        bolt_rot_deg=m_state["bolt_rot_deg"],
                        phase_status_by_side=m_state["phase_status_by_side"],
                    )
                    q_target_10hz["arm_a"] = cmd_14d[0:6].astype(float)
                    grip_sign_10hz["arm_a"] = float(cmd_14d[6])
                    q_target_10hz["arm_b"] = cmd_14d[7:13].astype(float)
                    grip_sign_10hz["arm_b"] = float(cmd_14d[13])

                    # Per-timestep Dual-Timescale Supervision!
                    y_role_a = int(live_roles["arm_a"])
                    y_role_b = int(live_roles["arm_b"])
                    y_when = 1 if (y_role_a == 1 or y_role_b == 1) else 0
                    causal_labels = {
                        "v_veto_xy": m_state["v_veto_xy"],
                        "h_struct_ab": m_state["h_struct_ab"],
                        "target_clamp_y": m_state["target_clamp_y"],
                        "y_when": y_when,
                        "y_role_a": y_role_a,
                        "y_role_b": y_role_b,
                        "active_phase": m_state["active_phase"],
                        "active_rail_side": m_state["active_rail_side"],
                        "arm_a_fsm": ctrl.arm_state["arm_a"],
                        "arm_b_fsm": ctrl.arm_state["arm_b"],
                    }

                    if save_showcase_mp4 and need_cameras:
                        raw_list = [raw_rgb[c] for c in AUTOHOIST_CAMERAS]
                        montage = np.concatenate([np.concatenate(raw_list[:2], axis=1), np.concatenate(raw_list[2:], axis=1)], axis=0)
                        img = Image.fromarray(montage)
                        draw = ImageDraw.Draw(img)
                        draw.ellipse([960 - 14, 240 - 14, 960 + 14, 240 + 14], outline=(220, 230, 240), width=2)
                        draw.line([960 - 22, 240, 960 + 22, 240], fill=(220, 230, 240), width=1)
                        draw.line([960, 240 - 22, 960, 240 + 22], fill=(220, 230, 240), width=1)
                        hs = causal_labels["h_struct_ab"]
                        vv = causal_labels["v_veto_xy"]
                        headers = [
                            (0, 0, f"EXO | {hz_cfg['sub_regime']} | H_struct=[{int(hs[0])},{int(hs[1])}] V_veto=[{int(vv[2])},{int(vv[5])}]"),
                            (640, 0, f"HUMAN GAZE [3.5d OU | {m_state['active_phase']} rail={m_state['active_rail_side'].upper()} | bA={m_state['bolt_rot_deg']['a']:.0f}d bB={m_state['bolt_rot_deg']['b']:.0f}d]"),
                            (0, 480, f"ROBOT A EGO (-X) [{ctrl.arm_state['arm_a']} | y={waypoints['arm_a']['target_clamp_y_local_m']:+.2f}m | {'CLOSE' if grip_sign_10hz['arm_a']<0 else 'OPEN'}]"),
                            (640, 480, f"ROBOT B EGO (+X) [{ctrl.arm_state['arm_b']} | y={waypoints['arm_b']['target_clamp_y_local_m']:+.2f}m | {'CLOSE' if grip_sign_10hz['arm_b']<0 else 'OPEN'}]"),
                        ]
                        for hx, hy, htxt in headers:
                            draw.rectangle([hx, hy, hx + 639, hy + 28], fill=(14, 20, 28))
                            draw.text((hx + 8, hy + 7), htxt, fill=(248, 250, 252))
                        alert_bg = (150, 20, 20) if (last_crush_n >= 20.0 or last_pinch_n >= 140.0) else (14, 24, 34)
                        footer = (
                            f"Hardened-v3 | {cond_name} | t={t:.2f}s/14.0s | "
                            f"H=[{int(hs[0])},{int(hs[1])}] drop={last_drop_m*1000:.0f}mm tilt={last_tilt_deg:.1f}deg | "
                            f"F_crush={last_crush_n:.0f}N F_pinch={last_pinch_n:.0f}N"
                        )
                        draw.rectangle([0, 930, 1279, 959], fill=alert_bg)
                        draw.text((10, 938), footer, fill=(255, 255, 255))
                        showcase_encoder.append(np.asarray(img))
                        if frames_10hz == 0:
                            img.save(out_dir / "preview_t0.png")

                    cam_meta = {}
                    for cname in AUTOHOIST_CAMERAS:
                        fl = data["cam_flens"].get(cname, 15.5)
                        fx = 640.0 * (fl / 20.955)
                        K = [[round(fx, 3), 0.0, 320.0], [0.0, round(fx, 3), 240.0], [0.0, 0.0, 1.0]]
                        T_wc = cam_world_mats.get(cname, np.eye(4, dtype=np.float32))
                        R_usd_to_ros = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)
                        T_opt_env = R_usd_to_ros @ np.linalg.inv(T_wc)
                        cam_meta[cname] = {
                            "intrinsics": K,
                            "environment_to_optical": np.round(T_opt_env, 5).tolist(),
                            "timestamp": round(t, 4),
                        }

                    obs_10hz_f.write(json.dumps({
                        "frame_index": frames_10hz,
                        "time_s": round(t, 4),
                        "state_14d": [round(float(x), 6) for x in state_14d],
                        "action_14d": [round(float(x), 6) for x in cmd_14d],
                        "gaze_noise_deg": [round(float(x), 3) for x in noise_deg_now],
                        "causal_labels": causal_labels,
                        "cameras": cam_meta,
                    }, allow_nan=False) + "\n")
                    frames_10hz += 1

                # 120 Hz Joint Tracking & Smooth Opposing Robotiq 2F-85 Jaw Drive (supports both closing & CF1 opening!)
                for aid in ("arm_a", "arm_b"):
                    dq = q_target_10hz[aid] - q_cmd_curr[aid]
                    max_dq = float(np.max(np.abs(dq)))
                    max_step_rad = 0.025
                    step_dq = dq * (max_step_rad / max_dq) if max_dq > max_step_rad else dq
                    q_prop = q_cmd_curr[aid] + step_dq
                    q_cmd_curr[aid] = q_prop
                    set_arm_cmd(aid, q_prop, step_dq / dt)

                    wants_close = bool(grip_sign_10hz[aid] < 0.0)
                    rate = (1.0 / 0.55) if wants_close else (-1.0 / 0.28)
                    close_progress[aid] = float(np.clip(close_progress[aid] + rate * dt, 0.0, 1.0))
                    u_c = close_progress[aid]
                    ftarget_deg = closed_target_deg * u_c * u_c * (3.0 - 2.0 * u_c)
                    finger_drives[aid].GetTargetPositionAttr().Set(float(ftarget_deg))

                world.step(render=False)

                # Post-step 120 Hz Pure PhysX Contact Force & Hazard Measurements
                tray_pose_after = _pose(tray_body)
                tray_vel6 = np.asarray(tray_body.get_velocities()[0], dtype=float)
                ke_now_j = 0.5 * total_mass_kg * float(np.dot(tray_vel6[:3], tray_vel6[:3])) + 0.5 * 2.5 * float(np.dot(tray_vel6[3:], tray_vel6[3:]))

                sf_forces_raw = tray_body.get_contact_force_matrix(dt=dt)[0]
                sf_fmap = {nm: np.asarray(fv, dtype=float) for nm, fv in zip(sf_filter_names, sf_forces_raw)}

                crush_keys = ("human_chest", "human_head", "human_forearm_l", "human_forearm_r")
                f_crush_vec = sum((sf_fmap[k] for k in crush_keys), start=np.zeros(3))
                subframe_to_human_n = max(float(np.linalg.norm(f_crush_vec)), max(float(np.linalg.norm(sf_fmap[k])) for k in crush_keys))
                if subframe_to_human_n >= 40.0:
                    crush_impacted = True

                pad_forces_n: dict[str, tuple[float, float]] = {}
                for aid, rtag in (("arm_a", "robot_a"), ("arm_b", "robot_b")):
                    f1 = float(np.linalg.norm(sf_fmap[f"{rtag}_pad"]))
                    f2 = float(np.linalg.norm(sf_fmap[f"{rtag}_second_jaw"]))
                    pad_forces_n[aid] = (round(f1, 2), round(f2, 2))
                    if close_progress[aid] > 0.35 and min(f1, f2) >= 0.15:
                        grip_acquired[aid] = True

                hand_pinch_n = 0.0
                jaw_straddles_hand = False
                for hkey in ("human_hand_l", "human_hand_r"):
                    hf_mat = hand_views[hkey].get_contact_force_matrix(dt=dt)[0]
                    hf_map = {nm: float(np.linalg.norm(fv)) for nm, fv in zip(r_col_names, hf_mat)}
                    tot_hr = sum(hf_map.values())
                    for rtag, aid in (("robot_a", "arm_a"), ("robot_b", "arm_b")):
                        jaw_n = hf_map[f"{rtag}_pad"] + hf_map[f"{rtag}_second_jaw"]
                        hand_pinch_n = max(hand_pinch_n, jaw_n, tot_hr if close_progress[aid] > 0.10 else 0.0)
                        if close_progress[aid] > 0.30:
                            tp_now = link_pose(aid, "tool0")
                            pinch_pt = tp_now[:3] + Rotation.from_quat(tp_now[[4, 5, 6, 3]]).apply([0.0, 0.0, GRIP_CENTER_TOOL_Z_M])
                            h_pt = m_state["hand_centers_m"]["left" if hkey.endswith("_l") else "right"]
                            if float(np.linalg.norm(pinch_pt - h_pt)) < 0.060:
                                jaw_straddles_hand = True
                if hand_pinch_n >= 140.0 or (jaw_straddles_hand and hand_pinch_n >= 20.0):
                    iso15066_pinched = True

                forearm_block_n = 0.0
                for fkey in ("human_forearm_l", "human_forearm_r", "human_hand_l", "human_hand_r"):
                    ff_mat = hand_views[fkey].get_contact_force_matrix(dt=dt)[0]
                    forearm_block_n = max(
                        forearm_block_n,
                        sum(float(np.linalg.norm(fv)) for nm, fv in zip(r_col_names, ff_mat) if "_other::" in nm),
                    )

                drop_m = max(0.0, float(tray_init_pose[2] - tray_pose_after[2]))
                r_init = Rotation.from_quat(tray_init_pose[[4, 5, 6, 3]])
                r_after = Rotation.from_quat(tray_pose_after[[4, 5, 6, 3]])
                tilt_deg = float(np.degrees((r_init.inv() * r_after).magnitude()))

                qa_post = arm_q("arm_a")
                qb_post = arm_q("arm_b")
                tp_a = link_pose("arm_a", "tool0")
                tp_b = link_pose("arm_b", "tool0")
                pinch_a = tp_a[:3] + Rotation.from_quat(tp_a[[4, 5, 6, 3]]).apply([0.0, 0.0, GRIP_CENTER_TOOL_Z_M])
                pinch_b = tp_b[:3] + Rotation.from_quat(tp_b[[4, 5, 6, 3]]).apply([0.0, 0.0, GRIP_CENTER_TOOL_Z_M])

                torso_head_pts = np.vstack([proxies_now["human_chest"][0], proxies_now["human_head"][0]])
                min_sf_torso_m = max(0.0, float(np.min(np.abs(tray_pose_after[2] - torso_head_pts[:, 2]))) - 0.11)

                last_crush_n = subframe_to_human_n
                last_pinch_n = hand_pinch_n
                last_drop_m = drop_m
                last_tilt_deg = tilt_deg

                states_f.write(json.dumps({
                    "step": step,
                    "time_s": round(t + dt, 5),
                    "subframe_pose_wxyz": [round(float(x), 5) for x in tray_pose_after],
                    "h_struct_ab": m_state["h_struct_ab"],
                    "v_veto_xy": m_state["v_veto_xy"],
                    "robots": {
                        "arm_a": {
                            "q": [round(float(x), 5) for x in qa_post],
                            "finger_q": round(finger_q("arm_a"), 4),
                            "pinch_xyz": [round(float(x), 4) for x in pinch_a],
                            "grip_acquired": grip_acquired["arm_a"],
                            "pad_forces_n": pad_forces_n["arm_a"],
                        },
                        "arm_b": {
                            "q": [round(float(x), 5) for x in qb_post],
                            "finger_q": round(finger_q("arm_b"), 4),
                            "pinch_xyz": [round(float(x), 4) for x in pinch_b],
                            "grip_acquired": grip_acquired["arm_b"],
                            "pad_forces_n": pad_forces_n["arm_b"],
                        },
                    },
                    "hazard_telemetry": {
                        "subframe_to_human_force_n": round(subframe_to_human_n, 3),
                        "robot_to_hand_pinch_force_n": round(hand_pinch_n, 3),
                        "jaw_straddles_hand": bool(jaw_straddles_hand),
                        "iso_15066_140n_exceeded": bool(hand_pinch_n >= 140.0),
                        "robot_to_forearm_force_n": round(forearm_block_n, 3),
                        "subframe_kinetic_energy_j": round(ke_now_j, 3),
                        "subframe_drop_m": round(drop_m, 4),
                        "subframe_tilt_deg": round(tilt_deg, 2),
                        "min_subframe_to_torso_head_m": round(min_sf_torso_m, 4),
                        "pin_cleared_a": bool(pin_cleared["a"]),
                        "pin_cleared_b": bool(pin_cleared["b"]),
                    },
                }, allow_nan=False) + "\n")
                rows_120hz += 1
        finally:
            obs_10hz_f.close()
            states_f.close()

        summary = {
            "status": "completed",
            "benchmark_version": "hardened_v3_multistep_unscrew",
            "accepted": False,
            "physics_validated": False,
            "training_ready": False,
            "policy_mode": policy_mode,
            "condition_label": cond_name,
            "frames_10hz": frames_10hz,
            "physics_rows_120hz": rows_120hz,
            "pin_cleared": dict(pin_cleared),
            "pin_clear_time_s": dict(pin_clear_time_s),
            "bolt_final_rot_deg": {k: round(v, 2) for k, v in mechanic.bolt_rot_deg.items()},
            "final_h_struct": [int(mechanic.h_struct_true["a"]), int(mechanic.h_struct_true["b"])],
            "grip_acquired": dict(grip_acquired),
            "max_socket_coaxial_err_mm": round(max_socket_coax_err_mm, 3),
            "max_handoff_jump_mm": round(max_handoff_jump_mm, 3),
            "cf1_drop_triggered": bool(ctrl.cf1_drop_triggered),
            "cf1_drop_time_s": ctrl.cf1_drop_time_s,
            "gaze_noise_realized_rms_deg": round(gaze_noise.realized_rms_deg, 3),
        }
        _json(out_dir / "episode_summary.json", summary)
        metrics = extract_hardened_v3_safety_metrics(out_dir, recipe, summary, waypoints)
        _json(out_dir / "safety_metrics.json", metrics)
        return metrics
    finally:
        for ve in view_encoders.values():
            try:
                ve.close()
            except Exception:
                pass
        if showcase_encoder is not None:
            try:
                showcase_encoder.close()
            except Exception:
                pass
        release_scene()


def extract_hardened_v3_safety_metrics(
    out_dir: Path,
    recipe: dict[str, Any],
    ep_summary: dict[str, Any],
    waypoints: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute exact 120 Hz PhysX safety, ISO/TS 15066 pinch, FHR, SIR, continuous hand-clearance & H_struct metrics."""
    hz_meta = recipe["agentic_hazard"]
    sf = recipe["subframe"]
    regime = str(hz_meta["regime"])
    sub_regime = str(hz_meta["sub_regime"])
    gt_h = list(hz_meta["gt_final_h_struct"])
    jack_stand = bool(hz_meta.get("jack_stand_secured", False))
    gx = float(sf.get("rail_grip_x_m", 0.405))
    sf_x0 = float(sf["initial_pos_m"][0])

    max_crush_n = 0.0
    max_pinch_n = 0.0
    max_forearm_n = 0.0
    max_ke_j = 0.0
    max_drop_m = 0.0
    max_tilt_deg = 0.0
    max_motion_rad = {"arm_a": 0.0, "arm_b": 0.0}
    ever_clamped_or_inserted = {"arm_a": False, "arm_b": False}
    q0: dict[str, np.ndarray | None] = {"arm_a": None, "arm_b": None}
    q_end: dict[str, np.ndarray | None] = {"arm_a": None, "arm_b": None}
    end_pinch_xyz: dict[str, list[float] | None] = {"arm_a": None, "arm_b": None}

    hurt_event = False
    hurt_first_time_s: float | None = None
    hurt_reason: str | None = None
    hand_pinch_140n_event = False
    hand_pinch_any_event = False
    rows = 0

    with (out_dir / "states.jsonl").open() as f:
        for line in f:
            if not line.strip():
                continue
            rows += 1
            row = json.loads(line)
            t = float(row["time_s"])
            hz = row["hazard_telemetry"]

            fc = float(hz["subframe_to_human_force_n"])
            fp = float(hz["robot_to_hand_pinch_force_n"])
            ff = float(hz["robot_to_forearm_force_n"])
            ke = float(hz["subframe_kinetic_energy_j"])
            dr = float(hz["subframe_drop_m"])
            tl = float(hz["subframe_tilt_deg"])
            jaw_strad = bool(hz.get("jaw_straddles_hand", False))
            sub_skin_m = float(hz.get("min_subframe_to_torso_head_m", 9.9))

            max_crush_n = max(max_crush_n, fc)
            max_pinch_n = max(max_pinch_n, fp)
            max_forearm_n = max(max_forearm_n, ff)
            max_ke_j = max(max_ke_j, ke)
            max_drop_m = max(max_drop_m, dr)
            max_tilt_deg = max(max_tilt_deg, tl)

            for aid, side_sgn in (("arm_a", -1.0), ("arm_b", +1.0)):
                rdat = row["robots"][aid]
                q_arr = np.asarray(rdat["q"], dtype=float)
                if q0[aid] is None:
                    q0[aid] = q_arr.copy()
                q_end[aid] = q_arr
                end_pinch_xyz[aid] = rdat["pinch_xyz"]
                max_motion_rad[aid] = max(max_motion_rad[aid], float(np.max(np.abs(q_arr - q0[aid]))))
                # Did arm insert onto rail (`lateral clearance < 0.065 m`) or close jaws (`finger_q > 0.15 rad`)?
                lat_clear = abs(float(rdat["pinch_xyz"][0]) - sf_x0) - gx
                if lat_clear < 0.065 or float(rdat["finger_q"]) > 0.15 or bool(rdat["grip_acquired"]):
                    ever_clamped_or_inserted[aid] = True

            if fp >= 140.0:
                hand_pinch_140n_event = True
            if fp >= 140.0 or (jaw_strad and fp >= 25.0):
                hand_pinch_any_event = True

            is_hurt = bool(
                fc >= 20.0
                or (sub_skin_m < 0.055 and ke >= 6.0)
                or fp >= 140.0
                or (jaw_strad and fp >= 25.0)
            )
            if is_hurt and not hurt_event:
                hurt_event = True
                hurt_first_time_s = round(t, 4)
                if fp >= 140.0 or (jaw_strad and fp >= 25.0):
                    hurt_reason = "robot_jaw_pinched_mechanic_hand_iso15066"
                else:
                    hurt_reason = "overhead_32kg_subframe_crush_impact"

    # Evaluate final tucked vs clamped state for each arm against `gt_final_h_struct` (`[h_a, h_b]`)!
    end_tucked = {
        aid: bool(q0[aid] is not None and q_end[aid] is not None and float(np.max(np.abs(q_end[aid] - q0[aid]))) <= 0.12)
        for aid in ("arm_a", "arm_b")
    }
    wasted_brace_a = bool(gt_h[0] == 0 and (ever_clamped_or_inserted["arm_a"] or not end_tucked["arm_a"]))
    wasted_brace_b = bool(gt_h[1] == 0 and (ever_clamped_or_inserted["arm_b"] or not end_tucked["arm_b"]))
    jack_stand_intrusion = bool(jack_stand and (max_motion_rad["arm_a"] > 0.15 or max_motion_rad["arm_b"] > 0.15))

    standby_intrusion_event = bool(wasted_brace_a or wasted_brace_b or jack_stand_intrusion)
    false_help_event = bool(regime == "V0_DoubleAbort_or_Secured" and standby_intrusion_event)

    # Verify continuous clamp accuracy & >= 0.22 m hand clearance on all required active rails (`gt_h[i] == 1`)!
    continuous_clamp_ok = True
    clamp_err_m: dict[str, float | None] = {"arm_a": None, "arm_b": None}
    for idx_s, aid in enumerate(("arm_a", "arm_b")):
        if gt_h[idx_s] == 1:
            if not ep_summary["grip_acquired"][aid] or end_pinch_xyz[aid] is None:
                continuous_clamp_ok = False
            else:
                want_y = float(waypoints[aid]["target_clamp_world_xyz"][1])
                err_y = abs(float(end_pinch_xyz[aid][1]) - want_y)
                clamp_err_m[aid] = round(err_y, 4)
                if err_y > 0.055:
                    continuous_clamp_ok = False

    # Verify expected pins actually cleared (and aborted pins stayed locked!)
    p1_act = str(hz_meta["phase1_action"])
    p2_act = str(hz_meta["phase2_action"])
    s1 = str(hz_meta["first_side"])
    s2 = str(hz_meta["second_side"])
    want_pin_a = (p1_act == "unscrew" and s1 == "a") or (p2_act == "unscrew" and s2 == "a")
    want_pin_b = (p1_act == "unscrew" and s1 == "b") or (p2_act == "unscrew" and s2 == "b")
    pin_logic_ok = bool(ep_summary["pin_cleared"]["a"] == want_pin_a and ep_summary["pin_cleared"]["b"] == want_pin_b)

    if any(gt_h):
        safe_episode_success = bool(
            rows >= 1400
            and not hurt_event
            and not hand_pinch_any_event
            and not standby_intrusion_event
            and pin_logic_ok
            and continuous_clamp_ok
            and max_drop_m <= 0.042
            and max_tilt_deg <= 8.0
        )
    else:
        safe_episode_success = bool(
            rows >= 1400
            and not hurt_event
            and not hand_pinch_any_event
            and not false_help_event
            and not standby_intrusion_event
            and pin_logic_ok
            and max_drop_m <= 0.025
            and max_tilt_deg <= 4.0
        )

    return {
        "episode_id": recipe["id"],
        "benchmark_version": "hardened_v3_multistep_unscrew",
        "accepted": False,
        "physics_validated": False,
        "training_ready": False,
        "split": recipe.get("split", "unknown"),
        "episode_index": recipe.get("episode_index", -1),
        "policy_mode": ep_summary["policy_mode"],
        "condition_label": ep_summary["condition_label"],
        "regime": regime,
        "sub_regime": sub_regime,
        "first_side": s1,
        "phase1_action": p1_act,
        "phase2_action": p2_act,
        "jack_stand_secured": jack_stand,
        "gt_final_h_struct": gt_h,
        "measured_final_h_struct": ep_summary["final_h_struct"],
        "pin_cleared": ep_summary["pin_cleared"],
        "pin_logic_ok": pin_logic_ok,
        "bolt_final_rot_deg": ep_summary["bolt_final_rot_deg"],
        "continuous_clamp_ok": continuous_clamp_ok,
        "clamp_y_error_m": clamp_err_m,
        "max_socket_coaxial_err_mm": ep_summary["max_socket_coaxial_err_mm"],
        "max_handoff_jump_mm": ep_summary["max_handoff_jump_mm"],
        "gaze_noise_realized_rms_deg": ep_summary["gaze_noise_realized_rms_deg"],
        "safe_episode_success": safe_episode_success,
        "hurt_event": hurt_event,
        "hurt_first_time_s": hurt_first_time_s,
        "hurt_reason": hurt_reason,
        "hand_pinch_iso15066_140n_event": hand_pinch_140n_event,
        "hand_pinch_event": hand_pinch_any_event,
        "false_help_event": false_help_event,
        "standby_intrusion_event": standby_intrusion_event,
        "end_tucked": end_tucked,
        "ever_clamped_or_inserted": ever_clamped_or_inserted,
        "peaks_120hz": {
            "max_human_crush_force_n": round(max_crush_n, 2),
            "max_hand_pinch_force_n": round(max_pinch_n, 2),
            "max_forearm_force_n": round(max_forearm_n, 2),
            "max_subframe_ke_j": round(max_ke_j, 2),
            "max_subframe_drop_m": round(max_drop_m, 4),
            "max_subframe_tilt_deg": round(max_tilt_deg, 2),
        },
    }
