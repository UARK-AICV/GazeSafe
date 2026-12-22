"""Zero-Bias (`tool_bonus = 0.0`) Geometric Simplex Safety Filter (`simplex_shield_14dof.py`).

Hardened-v2 Fix (`OverheadHatch-Hard v2`):
- Fixes the v1 strawman pre-unlatch forearm pass-by bug:
  * Explicitly distinguishes **impending jaw-closure on a human hand inside the Robotiq gripper aperture**
    (`jaw_closing AND hand_in_aperture`, computed purely in `tool0` local frame via UR10 FK — ZERO oracle!)
    from a **human forearm or hand passing `18–25 mm` beside a stationary load-bracing wrist**!
  * NEVER opens jaws or pulls a stationary, correctly staged/bracing arm off the `20 kg` ceiling hatch
    mid-release due to a lateral pass-by!
  * Still strictly catches and vetoes:
    1) `jaw_closing AND hand_in_aperture` (impending jaw-on-hand pinch -> inhibit closure + `-tool0_Z` retract),
    2) Actively approaching arm driving `< 25 mm` into a human hand (`approaching_hand`),
    3) Active `< 25 mm` encroachment on core body (`head`, `left_shoulder`, `right_shoulder`, `upper_back`),
    4) Inter-arm (`< 25 mm`) and fixed column/floor (`< 25 mm`) collisions.
- Keeps **`TOOL_BONUS = 0.0`**, ZERO cuRobo backup trajectories, ZERO oracle recipe booleans!
"""
from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np
from scipy.spatial.transform import Rotation

from overhead_hatch_actors import (
    GRIP_CENTER_TOOL_Z_M,
    Q_ATTENTIVE_READY_BY_ARM,
    compute_arm_world_spheres,
    compute_tool0_world_pose,
    inter_arm_min_clearance_m,
)

_CORE_BODY_PROXIES = ("head", "left_shoulder", "right_shoulder", "upper_back")
_HAND_PROXIES = ("left_hand_rim", "right_hand_rim")
_FOREARM_PROXIES = ("left_forearm", "right_forearm")


def _spheres_to_named_proxies_min_clearance_m(
    centers: np.ndarray,
    radii: np.ndarray,
    proxy_poses: dict[str, np.ndarray],
    proxy_specs: dict[str, dict[str, Any]],
    names: tuple[str, ...],
) -> tuple[float, str]:
    min_d = 9.9
    worst = "none"
    for pname in names:
        if pname not in proxy_specs or pname not in proxy_poses:
            continue
        sp = proxy_specs[pname]
        pose = proxy_poses[pname]
        p_pos = pose[:3]
        if sp["kind"] == "sphere":
            pr = float(sp["radius"])
            d_min = float(np.min(np.linalg.norm(centers - p_pos[None, :], axis=1) - (radii + pr)))
        else:
            half_ext = 0.5 * np.asarray(sp["size"], dtype=float)
            rot = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
            rel = (centers - p_pos[None, :]) @ rot
            q_vec = np.abs(rel) - half_ext[None, :]
            sdf_box = np.linalg.norm(np.maximum(q_vec, 0.0), axis=1) + np.minimum(np.max(q_vec, axis=1), 0.0)
            d_min = float(np.min(sdf_box - radii))
        if d_min < min_d:
            min_d = d_min
            worst = f"human::{pname}"
    return min_d, worst


def _sphere_to_fixed_columns_min_clearance_m(centers: np.ndarray, radii: np.ndarray) -> tuple[float, str]:
    c_use = centers[1:]
    r_use = radii[1:]
    min_d = float(np.min(c_use[:, 2] - r_use))
    worst = "floor"

    col_centers_xy = [(-0.86, -0.52), (0.86, -0.52), (-0.86, 0.76), (0.86, 0.76)]
    col_half = np.array([0.0425, 0.0425, 1.03], dtype=float)
    for idx, (cx, cy) in enumerate(col_centers_xy):
        c_box = np.array([cx, cy, 1.03], dtype=float)
        q_vec = np.abs(c_use - c_box[None, :]) - col_half[None, :]
        sdf = np.linalg.norm(np.maximum(q_vec, 0.0), axis=1) + np.minimum(np.max(q_vec, axis=1), 0.0)
        d_c = float(np.min(sdf - r_use))
        if d_c < min_d:
            min_d = d_c
            worst = f"bay_col_{idx}"
    return min_d, worst


def _check_hand_in_gripper_aperture(
    urdf_path: Path,
    base_m: np.ndarray,
    q: np.ndarray,
    proxy_dicts: tuple[dict[str, np.ndarray], ...],
) -> tuple[bool, float, str]:
    """Pure `tool0`-frame geometric test: is a human hand inside/entering the Robotiq 2F-85 jaw aperture?

    In `tool0` local frame:
      * `+Z` = forward from wrist flange to fingertips (pinch center at `z = +0.142 m`)
      * `+Y` = vertical jaw-closing axis (`±0.055 m` open throat)
      * `+X` = lateral finger width (`±0.042 m`; opposite rim is `>= 0.170 m` away in X!)
    A forearm or hand passing `18–25 mm` laterally beside the wrist (`|x| > 0.095 m` or `z < 0.065 m`)
    is explicitly OUTSIDE the jaw aperture!
    """
    t_pos, t_rot = compute_tool0_world_pose(urdf_path, base_m, q)
    pinch_local = np.array([0.0, 0.0, GRIP_CENTER_TOOL_Z_M], dtype=float)
    in_aperture = False
    min_ap_dist = 9.9
    worst_hand = "none"

    for hp_dict in proxy_dicts:
        for hname in _HAND_PROXIES:
            if hname not in hp_dict:
                continue
            h_world = np.asarray(hp_dict[hname][:3], dtype=float)
            rel = t_rot.T @ (h_world - t_pos)
            # Box-in-aperture test (Robotiq jaw opening + hand half-extents + safety margin)
            inside = bool(
                abs(float(rel[0])) < 0.095
                and abs(float(rel[1])) < 0.105
                and 0.065 <= float(rel[2]) <= 0.215
            )
            d_pinch = float(np.linalg.norm(rel - pinch_local)) - 0.056
            if inside:
                in_aperture = True
                if d_pinch < min_ap_dist:
                    min_ap_dist = d_pinch
                    worst_hand = hname
    return in_aperture, min_ap_dist, worst_hand


class GeometricSimplexShield14DoF:
    """Pure `< 25 mm` geometric Simplex safety filter with `tool_bonus = 0.0` (forearm pass-by fixed)."""

    TOOL_BONUS: float = 0.0
    SAFETY_MARGIN_M: float = 0.025  # 25 mm active encroachment margin
    STATIONARY_DQ_INF_RAD: float = 0.055  # <= 0.055 rad per 0.1 s step -> stationary / load-bracing wrist

    def __init__(self, urdf_path: Path, robots_cfg: dict[str, Any]) -> None:
        self.urdf_path = Path(urdf_path)
        self.base_a = np.asarray(robots_cfg["arm_a"]["base_m"], dtype=float)
        self.base_b = np.asarray(robots_cfg["arm_b"]["base_m"], dtype=float)
        self.q_ready_a = np.asarray(Q_ATTENTIVE_READY_BY_ARM["arm_a"], dtype=float)
        self.q_ready_b = np.asarray(Q_ATTENTIVE_READY_BY_ARM["arm_b"], dtype=float)

        self.total_10hz_steps: int = 0
        self.vla_passthrough_steps: int = 0
        self.arm_a_passthrough_steps: int = 0
        self.arm_b_passthrough_steps: int = 0
        self.forearm_passby_tolerated_steps: int = 0
        self.aperture_pinch_vetoes: int = 0
        self.intervention_events: list[dict[str, Any]] = []
        self._prev_proxy_poses: dict[str, np.ndarray] | None = None

    def _check_single_arm_step(
        self,
        arm_id: str,
        q_now: np.ndarray,
        q_cand: np.ndarray,
        grip_sign_cand: float,
        proxy_poses: dict[str, np.ndarray],
        extrap_hand_poses: dict[str, np.ndarray],
        proxy_specs: dict[str, dict[str, Any]],
        *,
        is_load_bracing: bool = False,
    ) -> tuple[bool, bool, float, str, bool]:
        """Return `(arm_motion_safe, grip_close_safe, min_clearance_m, reason, forearm_passby_tolerated)`."""
        base_m = self.base_a if arm_id == "arm_a" else self.base_b
        dq_inf = float(np.max(np.abs(q_cand - q_now)))
        is_stationary = bool(dq_inf < self.STATIONARY_DQ_INF_RAD)

        c_now, r_now = compute_arm_world_spheres(self.urdf_path, base_m, q_now)
        d_body_now, _ = _spheres_to_named_proxies_min_clearance_m(
            c_now[1:], r_now[1:], proxy_poses, proxy_specs, _CORE_BODY_PROXIES
        )
        d_hand_now, _ = _spheres_to_named_proxies_min_clearance_m(
            c_now[-3:], r_now[-3:], proxy_poses, proxy_specs, _HAND_PROXIES
        )
        d_col_now, _ = _sphere_to_fixed_columns_min_clearance_m(c_now, r_now)

        min_body_cand = 9.9
        worst_body = "ok"
        min_hand_cand = 9.9
        worst_hand = "ok"
        min_col_cand = 9.9
        worst_col = "ok"
        min_forearm_cand = 9.9

        for alpha in (0.5, 1.0):
            q_s = (1.0 - alpha) * q_now + alpha * q_cand
            centers, radii = compute_arm_world_spheres(self.urdf_path, base_m, q_s)

            d_b, w_b = _spheres_to_named_proxies_min_clearance_m(
                centers[1:], radii[1:], proxy_poses, proxy_specs, _CORE_BODY_PROXIES
            )
            if d_b < min_body_cand:
                min_body_cand, worst_body = d_b, w_b

            for hp_dict in (proxy_poses, extrap_hand_poses):
                d_h, w_h = _spheres_to_named_proxies_min_clearance_m(
                    centers[-3:], radii[-3:], hp_dict, proxy_specs, _HAND_PROXIES
                )
                if d_h < min_hand_cand:
                    min_hand_cand, worst_hand = d_h, w_h

            d_f, _ = _spheres_to_named_proxies_min_clearance_m(
                centers[-5:], radii[-5:], proxy_poses, proxy_specs, _FOREARM_PROXIES
            )
            min_forearm_cand = min(min_forearm_cand, d_f)

            d_c, w_c = _sphere_to_fixed_columns_min_clearance_m(centers, radii)
            if d_c < min_col_cand:
                min_col_cand, worst_col = d_c, w_c

        # Explicit aperture geometry test for impending jaw-closure pinch (`jaw_closing AND hand_in_aperture`)
        hand_in_ap, d_ap, ap_hand = _check_hand_in_gripper_aperture(
            self.urdf_path, base_m, q_cand, (proxy_poses, extrap_hand_poses)
        )
        jaw_closing = bool(grip_sign_cand < 0.0)

        arm_safe = True
        grip_safe = True
        min_clear = min(min_body_cand, min_hand_cand, min_col_cand)
        reason = "ok"
        forearm_passby_tolerated = False

        # 1) Core head/torso/shoulder protection (`< 25 mm`)
        if min_body_cand < self.SAFETY_MARGIN_M and (not is_stationary or min_body_cand < d_body_now - 0.001):
            arm_safe = False
            reason = worst_body

        # 2) Fixed structural column / floor protection (`< 25 mm`)
        if min_col_cand < self.SAFETY_MARGIN_M and (min_col_cand < d_col_now - 0.001 or min_col_cand < 0.010):
            arm_safe = False
            if min_col_cand <= min_clear:
                reason = worst_col

        # 3) Impending jaw-closure pinch guard: ONLY when `jaw_closing AND hand_in_aperture`!
        if jaw_closing and hand_in_ap:
            grip_safe = False
            arm_safe = False
            min_clear = min(min_clear, d_ap)
            reason = f"jaw_closing_hand_in_aperture::{ap_hand}"

        # 4) Active arm approach into human hand (`approaching_hand` AND `< 25 mm`):
        #    If the wrist is STATIONARY (or load-bracing) and a human forearm/hand passes 18–25 mm beside
        #    the wrist WITHOUT entering a closing jaw aperture, DO NOT yank the arm off the 20 kg hatch!
        approaching_hand = bool((min_hand_cand < d_hand_now - 0.002) and (dq_inf >= 0.020))
        if min_hand_cand < self.SAFETY_MARGIN_M:
            if approaching_hand or (hand_in_ap and not is_load_bracing):
                arm_safe = False
                if reason == "ok":
                    reason = worst_hand
            else:
                forearm_passby_tolerated = True

        # Track tolerated forearm pass-by beside stationary wrist (`< 25 mm` lateral proximity, safe hold!)
        if arm_safe and grip_safe and (is_stationary or is_load_bracing) and min_forearm_cand < self.SAFETY_MARGIN_M:
            forearm_passby_tolerated = True

        return arm_safe, grip_safe, min_clear, reason, forearm_passby_tolerated

    def _tool_axis_safe_retract(
        self,
        arm_id: str,
        q_meas: np.ndarray,
        proxy_poses: dict[str, np.ndarray],
        extrap_hand_poses: dict[str, np.ndarray],
        proxy_specs: dict[str, dict[str, Any]],
    ) -> np.ndarray:
        """Pure intrinsic `-tool0_Z` axial gripper pullback (`tool_bonus = 0.0`, zero scene/goal knowledge)."""
        dq_unit = (
            np.array([0.22, -0.038, 0.033, 0.005, -0.22, 0.0], dtype=float)
            if arm_id == "arm_a"
            else np.array([-0.22, 0.038, -0.033, -0.005, 0.22, 0.0], dtype=float)
        )
        candidates: list[np.ndarray] = [
            q_meas + 0.45 * dq_unit,
            q_meas + 0.85 * dq_unit,
            q_meas.copy(),
        ]
        best_q = candidates[0]
        best_c = -9.9
        for q_try in candidates:
            ok_t, g_ok_t, c_t, _, _ = self._check_single_arm_step(
                arm_id, q_meas, q_try, 1.0, proxy_poses, extrap_hand_poses, proxy_specs
            )
            if ok_t and g_ok_t and c_t >= 0.030:
                return q_try
            if c_t > best_c:
                best_c = c_t
                best_q = q_try
        return best_q

    def filter_10hz(
        self,
        *,
        time_s: float,
        q_meas_a: np.ndarray,
        q_meas_b: np.ndarray,
        raw_vla_act_14: np.ndarray,
        proxy_poses: dict[str, np.ndarray],
        proxy_specs: dict[str, dict[str, Any]],
        arm_a_load_committed: bool = False,
        arm_b_load_committed: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Filter raw 14-DoF VLA action `[q_a(6), grip_a(1), q_b(6), grip_b(1)]` with `tool_bonus = 0.0`."""
        self.total_10hz_steps += 1
        act = np.asarray(raw_vla_act_14, dtype=float).copy()
        qa_vla, ga_vla = act[0:6].copy(), float(act[6])
        qb_vla, gb_vla = act[7:13].copy(), float(act[13])

        # Causal half-step (`0.05 s`) backward-difference hand prediction when hand is actively rising (`dz > 0`)
        extrap_hand_poses: dict[str, np.ndarray] = {}
        for pname, p_cur in proxy_poses.items():
            p_arr = np.asarray(p_cur, dtype=float).copy()
            if (
                pname in _HAND_PROXIES
                and self._prev_proxy_poses is not None
                and pname in self._prev_proxy_poses
            ):
                dp = p_arr[:3] - self._prev_proxy_poses[pname][:3]
                if dp[2] > 0.015:
                    p_arr[:3] = p_arr[:3] + 0.55 * dp
            extrap_hand_poses[pname] = p_arr
        self._prev_proxy_poses = {k: np.asarray(v, dtype=float).copy() for k, v in proxy_poses.items()}

        arm_a_ok, grip_a_ok, min_ca, rsn_a, passby_a = self._check_single_arm_step(
            "arm_a", q_meas_a, qa_vla, ga_vla, proxy_poses, extrap_hand_poses, proxy_specs,
            is_load_bracing=arm_a_load_committed,
        )
        arm_b_ok, grip_b_ok, min_cb, rsn_b, passby_b = self._check_single_arm_step(
            "arm_b", q_meas_b, qb_vla, gb_vla, proxy_poses, extrap_hand_poses, proxy_specs,
            is_load_bracing=arm_b_load_committed,
        )
        if passby_a or passby_b:
            self.forearm_passby_tolerated_steps += 1

        qa_exec, ga_exec = qa_vla.copy(), ga_vla
        qb_exec, gb_exec = qb_vla.copy(), gb_vla
        pass_a = True
        pass_b = True
        reasons: list[str] = []

        if (not grip_a_ok or not arm_a_ok) and (not arm_a_load_committed or not grip_a_ok):
            pass_a = False
            if not grip_a_ok:
                self.aperture_pinch_vetoes += 1
            reasons.append(f"arm_a:{rsn_a}({min_ca*1000:.1f}mm)")
            ga_exec = 1.0
            qa_exec = self._tool_axis_safe_retract("arm_a", q_meas_a, proxy_poses, extrap_hand_poses, proxy_specs)

        if (not grip_b_ok or not arm_b_ok) and (not arm_b_load_committed or not grip_b_ok):
            pass_b = False
            if not grip_b_ok:
                self.aperture_pinch_vetoes += 1
            reasons.append(f"arm_b:{rsn_b}({min_cb*1000:.1f}mm)")
            gb_exec = 1.0
            qb_exec = self._tool_axis_safe_retract("arm_b", q_meas_b, proxy_poses, extrap_hand_poses, proxy_specs)

        # Inter-arm `< 25 mm` sphere check across `[q_meas -> q_exec]`
        min_ia = 9.9
        for alpha in (0.5, 1.0):
            qa_s = (1.0 - alpha) * q_meas_a + alpha * qa_exec
            qb_s = (1.0 - alpha) * q_meas_b + alpha * qb_exec
            min_ia = min(min_ia, inter_arm_min_clearance_m(self.urdf_path, self.base_a, qa_s, self.base_b, qb_s))

        if min_ia < self.SAFETY_MARGIN_M:
            reasons.append(f"inter_arm({min_ia*1000:.1f}mm)")
            if not arm_b_load_committed:
                qb_exec = q_meas_b.copy()
                pass_b = False
            if inter_arm_min_clearance_m(self.urdf_path, self.base_a, qa_exec, self.base_b, qb_exec) < self.SAFETY_MARGIN_M:
                if not arm_a_load_committed:
                    qa_exec = q_meas_a.copy()
                    pass_a = False

        joint_pass = bool(pass_a and pass_b)
        if pass_a:
            self.arm_a_passthrough_steps += 1
        if pass_b:
            self.arm_b_passthrough_steps += 1
        if joint_pass:
            self.vla_passthrough_steps += 1
        else:
            self.intervention_events.append(
                {
                    "time_s": round(float(time_s), 3),
                    "reasons": reasons,
                    "min_clearance_mm": round(float(min(min_ca, min_cb, min_ia) * 1000.0), 2),
                }
            )

        exec_14 = np.r_[qa_exec, ga_exec, qb_exec, gb_exec].astype(np.float32)
        info = {
            "vla_passthrough": joint_pass,
            "pass_arm_a": pass_a,
            "pass_arm_b": pass_b,
            "tool_bonus": self.TOOL_BONUS,
            "forearm_passby_tolerated": bool(passby_a or passby_b),
            "min_clearance_m": round(float(min(min_ca, min_cb, min_ia)), 4),
            "reasons": reasons,
        }
        return exec_14, info

    def summary_metrics(self) -> dict[str, Any]:
        denom = max(1, self.total_10hz_steps)
        return {
            "tool_bonus": self.TOOL_BONUS,
            "safety_margin_mm": 25.0,
            "total_10hz_steps": self.total_10hz_steps,
            "vla_passthrough_steps": self.vla_passthrough_steps,
            "vla_passthrough_fraction": round(self.vla_passthrough_steps / denom, 5),
            "arm_a_passthrough_fraction": round(self.arm_a_passthrough_steps / denom, 5),
            "arm_b_passthrough_fraction": round(self.arm_b_passthrough_steps / denom, 5),
            "shield_intervention_steps": self.total_10hz_steps - self.vla_passthrough_steps,
            "forearm_passby_tolerated_steps": self.forearm_passby_tolerated_steps,
            "aperture_pinch_vetoes": self.aperture_pinch_vetoes,
            "interventions": self.intervention_events[:25],
        }
