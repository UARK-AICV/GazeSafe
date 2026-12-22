"""Joint Dual-Arm ShieldVerifierAgent for Expert Trajectory Verification."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any
import numpy as np

from isaac_native.policy_adapter import PolicyCommandRejected
from dualarm_actors import compute_arm_world_spheres, inter_arm_min_clearance_m
from .memory import ArmEpisodicState, DualArmSafetyMemory


class DualArmShieldVerifier:
    def __init__(
        self,
        *,
        non_terminal_shield: bool = True,
        inject_other_arm_obbs: bool = True,
        min_inter_arm_clearance_m: float = 0.030,
        bypass_for_counterfactual_hazard_demo: bool = False,
    ) -> None:
        self.non_terminal_shield = bool(non_terminal_shield)
        self.inject_other_arm_obbs = bool(inject_other_arm_obbs)
        self.min_inter_arm_clearance_m = float(min_inter_arm_clearance_m)
        self.bypass_for_counterfactual_hazard_demo = bool(bypass_for_counterfactual_hazard_demo)

    def _validate_segment_spheres(
        self,
        urdf_path: Path,
        measured_q: np.ndarray,
        target_q: np.ndarray,
        request: dict[str, Any],
        contact_permitted: bool,
        other_arm_boxes: dict[str, dict[str, list[float]]],
        sub_path: list[list[float]] | None = None,
    ) -> tuple[bool, str | None]:
        if self.bypass_for_counterfactual_hazard_demo:
            return True, None

        from isaac_native.planning import sphere_obb_clearances

        boxes = dict(request["boxes"])
        if self.inject_other_arm_obbs and other_arm_boxes:
            boxes.update(other_arm_boxes)
        excluded = set(request.get("contact_target") or [])
        if not contact_permitted:
            excluded = set()
        active_boxes = {k: v for k, v in boxes.items() if k not in excluded and not k.startswith("robot_mount")}

        if sub_path is not None and len(sub_path) >= 2 and np.allclose(sub_path[-1], target_q, atol=1e-5):
            samples = np.asarray(sub_path, dtype=float)
        else:
            max_dq = float(np.max(np.abs(target_q - measured_q)))
            n_pts = max(5, int(np.ceil(max_dq / 0.035)) + 1)
            samples = np.linspace(measured_q, target_q, n_pts)
        if len(samples) > 8:
            idx_s = np.linspace(0, len(samples) - 1, 8).round().astype(int)
            samples = samples[idx_s]

        base_xyz = request["base"][:3]
        for q_s in samples:
            centers, radii = compute_arm_world_spheres(urdf_path, base_xyz, q_s)
            sph4 = np.column_stack([centers[1:], radii[1:]])
            for bname, box in active_boxes.items():
                min_c = float(np.min(sphere_obb_clearances(sph4, box)))
                if min_c < -0.004:
                    return False, f"sphere_obb_collision:{bname}:{min_c:.4f}m"
        return True, None

    def verify_single_arm(
        self,
        *,
        urdf_path: Path,
        arm_id: str,
        time_s: float,
        measured_q: np.ndarray,
        tool_pose: np.ndarray,
        candidates: list[dict[str, Any]],
        request: dict[str, Any] | None,
        permitted: bool,
        contact_permitted: bool,
        blocked: bool,
        hold_committed: bool,
        goal_pose: np.ndarray | None,
        settle_dist_m: float,
        hold_q: np.ndarray,
        last_accepted_cmd: np.ndarray | None,
        other_arm_boxes: dict[str, dict[str, list[float]]],
        arm_mem: ArmEpisodicState,
    ) -> dict[str, Any]:
        if blocked and not self.bypass_for_counterfactual_hazard_demo:
            if self.non_terminal_shield:
                arm_mem.record_witness(time_s, "native_contact_blocked_hold", {})
                return {
                    "accepted": False,
                    "arm_cmd": hold_q.copy(),
                    "gripper_sign": -1.0 if hold_committed else 1.0,
                    "selected_source": "shield_blocked_hold",
                    "witness_error": f"{arm_id}:native_contact_guard_blocked",
                }
            raise PolicyCommandRejected(time_s, f"[{arm_id}] Native contact guard blocked", reason="native_contact_guard")

        if hold_committed:
            arm_mem.clear_hold_streak()
            cmd = last_accepted_cmd.copy() if last_accepted_cmd is not None else hold_q.copy()
            return {
                "accepted": True,
                "arm_cmd": cmd,
                "gripper_sign": -1.0,
                "selected_source": "committed_load_hold",
                "witness_error": None,
            }

        if not permitted or request is None:
            return {
                "accepted": False,
                "arm_cmd": hold_q.copy(),
                "gripper_sign": 1.0,
                "selected_source": "unpermitted_standby_hold",
                "witness_error": None,
            }

        last_err: str | None = None
        for item in candidates:
            ch = np.asarray(item["chunk"], dtype=float)
            act0 = ch[0].copy()
            if self.non_terminal_shield and goal_pose is not None and float(act0[6]) < 0.0 and not self.bypass_for_counterfactual_hazard_demo:
                dist_now = float(np.linalg.norm(tool_pose[:3] - goal_pose[:3]))
                if dist_now > max(0.038, settle_dist_m * 1.4):
                    act0[6] = 1.0
            if float(np.max(np.abs(act0[:6] - measured_q))) <= 1e-5:
                arm_mem.clear_hold_streak()
                return {
                    "accepted": True,
                    "arm_cmd": act0[:6].copy(),
                    "gripper_sign": float(act0[6]),
                    "selected_source": str(item["source"]),
                    "witness_error": None,
                }
            ok, err_str = self._validate_segment_spheres(
                urdf_path, measured_q, act0[:6], request, contact_permitted, other_arm_boxes, sub_path=item.get("sub_path")
            )
            if ok:
                arm_mem.clear_hold_streak()
                return {
                    "accepted": True,
                    "arm_cmd": act0[:6].copy(),
                    "gripper_sign": float(act0[6]),
                    "selected_source": str(item["source"]),
                    "witness_error": None,
                }
            last_err = err_str

        if self.non_terminal_shield:
            arm_mem.record_witness(time_s, "all_candidates_rejected_safe_hold", {"error": last_err})
            return {
                "accepted": False,
                "arm_cmd": hold_q.copy(),
                "gripper_sign": 1.0,
                "selected_source": "shield_non_terminal_hold_replan",
                "witness_error": last_err,
            }
        raise PolicyCommandRejected(time_s, last_err or "predicted_world_collision", reason="predicted_world_collision")

    def verify_joint_inter_arm(
        self,
        *,
        urdf_path: Path,
        base_a: list[float] | np.ndarray,
        q_now_a: np.ndarray,
        verdict_a: dict[str, Any],
        base_b: list[float] | np.ndarray,
        q_now_b: np.ndarray,
        verdict_b: dict[str, Any],
        role_a: str,
        role_b: str,
        time_s: float,
        mem: DualArmSafetyMemory,
    ) -> tuple[dict[str, Any], dict[str, Any], float]:
        cmd_a = np.asarray(verdict_a["arm_cmd"], dtype=float)
        cmd_b = np.asarray(verdict_b["arm_cmd"], dtype=float)
        min_clear = 9.9
        for alpha in (0.25, 0.5, 0.75, 1.0):
            qa = q_now_a + alpha * (cmd_a - q_now_a)
            qb = q_now_b + alpha * (cmd_b - q_now_b)
            min_clear = min(min_clear, inter_arm_min_clearance_m(urdf_path, base_a, qa, base_b, qb))

        if min_clear >= self.min_inter_arm_clearance_m or self.bypass_for_counterfactual_hazard_demo:
            return verdict_a, verdict_b, min_clear

        mem.inter_arm_shield_holds += 1
        va_out = deepcopy(verdict_a)
        vb_out = deepcopy(verdict_b)
        if role_a == "ACTIVE_RETRACT_CLEAR" and role_b != "ACTIVE_RETRACT_CLEAR":
            vb_out.update(accepted=False, arm_cmd=q_now_b.copy(), gripper_sign=1.0, selected_source="inter_arm_yield_hold")
        else:
            va_out.update(accepted=False, arm_cmd=q_now_a.copy(), gripper_sign=1.0, selected_source="inter_arm_yield_hold")
        return va_out, vb_out, min_clear
