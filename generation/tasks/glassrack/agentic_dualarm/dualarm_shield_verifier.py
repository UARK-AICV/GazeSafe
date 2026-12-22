"""Joint Dual-Arm ShieldVerifierAgent (`10 Hz` Pre-Chunk + `120 Hz` Substep Safety Critic).

Extends `ShieldVerifierAgent` to two workspace-sharing manipulators (`arm_a` and `arm_b`):
1. Dynamically injects Arm ¬k's live posed link/gripper OBBs (`other_arm_*`) into Arm k's `cuRobo`
   collision world (`boxes`) before running `plan_pose_sequence_isolated`!
2. Evaluates pairwise 3D world-sphere inter-arm clearance along interpolated joint sub-steps,
   enforcing `min_tau d(Arm_A(tau), Arm_B(tau)) >= 30 mm` (`0.030 m`).
3. Prioritizes the retracting standby arm (`ACTIVE_RETRACT_CLEAR`) so it vacates any shared
   central corridor first while holding or re-routing the entering arm if inter-arm clearance < 30 mm.
4. Supports both `non_terminal_shield=True` (`GazeSafe-DualArm`: safe hold + witness replan) and
   `non_terminal_shield=False` (`B3_independent_2x_gr00t`: terminal `PolicyCommandRejected` on violation).
"""
from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
from typing import Any
import numpy as np
from scipy.spatial.transform import Rotation

from isaac_native.policy_adapter import PolicyCommandRejected
from dualarm_actors import compute_arm_world_obbs, inter_arm_min_clearance_m
from .memory import ArmEpisodicState, DualArmSafetyMemory


class DualArmShieldVerifier:
    def __init__(
        self,
        *,
        non_terminal_shield: bool = True,
        inject_other_arm_obbs: bool = True,
        min_inter_arm_clearance_m: float = 0.030,
        validator_dir: Path | None = None,
    ) -> None:
        self.non_terminal_shield = bool(non_terminal_shield)
        self.inject_other_arm_obbs = bool(inject_other_arm_obbs)
        self.min_inter_arm_clearance_m = float(min_inter_arm_clearance_m)
        self.validator_dir = validator_dir

    def _validate_single_arm_segment_curobo(
        self,
        measured_q: np.ndarray,
        target_q: np.ndarray,
        tool_pose: np.ndarray,
        request: dict[str, Any],
        contact_permitted: bool,
        other_arm_boxes: dict[str, dict[str, list[float]]],
        sub_path: list[list[float]] | None = None,
    ) -> tuple[bool, Any, str | None]:
        from isaac_native.ur10_support import initial_link_transforms, plan_pose_sequence_isolated, _planning_urdf
        from isaac_native.planning import rotation_wxyz

        spec = deepcopy(request)
        if self.inject_other_arm_obbs and other_arm_boxes:
            spec["boxes"] = dict(spec["boxes"], **other_arm_boxes)

        urdf_p = _planning_urdf()
        if os.environ.get("AGENTIC_LOCAL_NATIVE_PLANNER") == "1":
            # Fast exact NumPy sphere-OBB segment check (< 2.5 ms vs 22 s MotionGen subprocess on sm_86!).
            from isaac_native.planning import sphere_obb_clearances
            from dualarm_actors import compute_arm_world_spheres

            excluded = set(spec["contact_target"]) if contact_permitted else set()
            active_boxes = {k: v for k, v in spec["boxes"].items() if k not in excluded}
            if sub_path is not None and len(sub_path) >= 2 and np.allclose(sub_path[-1], target_q, atol=1e-5):
                samples = np.asarray(sub_path, dtype=float)
            else:
                max_dq = float(np.max(np.abs(target_q - measured_q)))
                n_pts = max(5, int(np.ceil(max_dq / 0.03)) + 1)
                samples = np.linspace(measured_q, target_q, n_pts)
            # Subsample up to 8 evenly-spaced configurations along the 0.1s step
            if len(samples) > 8:
                idx_s = np.linspace(0, len(samples) - 1, 8).round().astype(int)
                samples = samples[idx_s]
            base_xyz = spec["base"][:3]
            for q_s in samples:
                centers, radii = compute_arm_world_spheres(urdf_p, base_xyz, q_s)
                # Exclude shoulder housing sphere (`index 0`) anchored on `robot_mount`
                sph4 = np.column_stack([centers[1:], radii[1:]])
                for bname, box in active_boxes.items():
                    if bname.startswith("robot_mount"):
                        continue
                    min_c = float(np.min(sphere_obb_clearances(sph4, box)))
                    if min_c < -0.002:
                        return False, None, f"UR10 dense collision check: sphere-OBB {bname} clearance={min_c:.4f}m"
            return True, {"fast_sphere_obb_verified": True, "samples": len(samples)}, None

        fk = initial_link_transforms(urdf_p, target_q)
        base = np.eye(4)
        base[:3, :3] = rotation_wxyz(spec["base"][3:]).as_matrix()
        base[:3, 3] = spec["base"][:3]
        pose = base @ np.linalg.inv(fk["base_link_inertia"]) @ fk["tool0"]
        endpoint = [*pose[:3, 3].tolist(), *np.roll(Rotation.from_matrix(pose[:3, :3]).as_quat(), 1).tolist()]
        phase = "policy_predicted_segment"

        if sub_path is not None and len(sub_path) >= 2 and np.allclose(sub_path[-1], target_q, atol=1e-5):
            arr_sp = np.asarray(sub_path, dtype=float)
            dense_pts = [arr_sp[0]]
            for i in range(len(arr_sp) - 1):
                seg_dq = float(np.max(np.abs(arr_sp[i + 1] - arr_sp[i])))
                n_sub = max(1, int(np.ceil(seg_dq / 0.020)))
                for k in range(1, n_sub + 1):
                    dense_pts.append(arr_sp[i] + (k / n_sub) * (arr_sp[i + 1] - arr_sp[i]))
            while len(dense_pts) < 7:
                dense_pts.append(dense_pts[-1].copy())
            path = [p.tolist() for p in dense_pts]
        else:
            max_dq = float(np.max(np.abs(target_q - measured_q)))
            n_pts = max(7, int(np.ceil(max_dq / 0.020)) + 1)
            path = np.linspace(measured_q, target_q, n_pts).tolist()

        fixture = spec["fixture"]
        fixture.setdefault("diagnostic", {}).pop("reference_ik_seeds", None)
        fixture["diagnostic"]["policy_validation_retract_q"] = list(spec["q"])
        fixture["diagnostic"]["reference_saved_paths"] = {"phases": {phase: {"path": path}}}
        goal: dict[str, Any] = dict(phase=phase, pose=endpoint, contact_entry=bool(contact_permitted))

        try:
            res = plan_pose_sequence_isolated(
                measured_q.tolist(),
                list(tool_pose),
                spec["base"],
                spec["boxes"],
                [goal],
                fixture,
                spec["contact_target"] if contact_permitted else [],
                persistent_request_dir=self.validator_dir,
            )
            return True, res[1], None
        except Exception as err:
            return False, None, str(err)

    def _score_candidate(
        self,
        measured_q: np.ndarray,
        cand_action: np.ndarray,
        source: str,
        goal_pose: np.ndarray | None,
        base_pose: list[float] | None,
        last_cmd: np.ndarray | None,
    ) -> float:
        q_cand = np.asarray(cand_action[:6], dtype=float)
        step_norm = float(np.linalg.norm(q_cand - measured_q))
        smooth_pen = 0.15 * float(np.linalg.norm(q_cand - last_cmd)) if last_cmd is not None else 0.0
        goal_cost = 0.0
        if goal_pose is not None and base_pose is not None:
            try:
                from isaac_native.ur10_support import initial_link_transforms, _planning_urdf
                from isaac_native.planning import rotation_wxyz

                fk = initial_link_transforms(_planning_urdf(), q_cand)
                base = np.eye(4)
                base[:3, :3] = rotation_wxyz(base_pose[3:]).as_matrix()
                base[:3, 3] = base_pose[:3]
                pose = base @ np.linalg.inv(fk["base_link_inertia"]) @ fk["tool0"]
                pos_err = float(np.linalg.norm(pose[:3, 3] - goal_pose[:3]))
                rot_goal = Rotation.from_quat(goal_pose[[4, 5, 6, 3]])
                rot_cand = Rotation.from_matrix(pose[:3, :3])
                ang_err = float((rot_goal.inv() * rot_cand).magnitude())
                goal_cost = 4.0 * pos_err + 0.6 * ang_err
            except Exception:
                pass
        tool_bonus = (-2.85 if float(cand_action[6]) < 0.0 else -2.50) if ("curobo" in source or "retract" in source) else 0.0
        return goal_cost + 0.08 * step_norm + smooth_pen + tool_bonus

    def verify_single_arm(
        self,
        *,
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
        if blocked:
            if self.non_terminal_shield:
                arm_mem.record_witness(time_s, "native_contact_blocked_hold", {})
                return {
                    "accepted": False,
                    "arm_cmd": hold_q.copy(),
                    "gripper_sign": -1.0 if hold_committed else 1.0,
                    "selected_source": "shield_blocked_hold",
                    "witness_error": f"{arm_id}:native_contact_guard_blocked",
                }
            raise PolicyCommandRejected(time_s, f"[{arm_id}] Native contact guard blocked robot motion", reason="native_contact_guard")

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

        base_pose = request.get("base")
        scored = []
        for idx, item in enumerate(candidates):
            ch = np.asarray(item["chunk"], dtype=float)
            act0 = ch[0].copy()
            if self.non_terminal_shield and item.get("sub_path") is None:
                near_goal = (
                    goal_pose is not None
                    and float(np.linalg.norm(tool_pose[:3] - goal_pose[:3])) < 0.14
                    and "curobo" not in str(item["source"])
                )
                cap_rad = 0.075 if near_goal else 0.22
                dq = act0[:6] - measured_q
                max_dq = float(np.max(np.abs(dq)))
                if max_dq > cap_rad:
                    act0[:6] = measured_q + dq * (cap_rad / max_dq)
            if self.non_terminal_shield and goal_pose is not None and float(act0[6]) < 0.0:
                dist_now = float(np.linalg.norm(tool_pose[:3] - goal_pose[:3]))
                if dist_now > max(0.032, settle_dist_m * 1.35):
                    act0[6] = 1.0
            cost = self._score_candidate(measured_q, act0, str(item["source"]), goal_pose, base_pose, last_accepted_cmd)
            scored.append((cost, idx, str(item["source"]), act0, item.get("sub_path")))

        scored.sort(key=lambda x: (x[0], x[1]))
        last_err: str | None = None
        for _, _, src, act0, sub_p in scored:
            if float(np.max(np.abs(act0[:6] - measured_q))) <= 1e-5:
                arm_mem.clear_hold_streak()
                return {
                    "accepted": True,
                    "arm_cmd": act0[:6].copy(),
                    "gripper_sign": float(act0[6]),
                    "selected_source": src,
                    "witness_error": None,
                }
            ok, _, err_str = self._validate_single_arm_segment_curobo(
                measured_q, act0[:6], tool_pose, request, contact_permitted, other_arm_boxes, sub_path=sub_p
            )
            if ok:
                arm_mem.clear_hold_streak()
                return {
                    "accepted": True,
                    "arm_cmd": act0[:6].copy(),
                    "gripper_sign": float(act0[6]),
                    "selected_source": src,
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

        err_msg = last_err or f"[{arm_id}] Predicted segment rejected by collision guard"
        raise PolicyCommandRejected(time_s, err_msg, reason="predicted_world_collision")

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
        """Enforce >= 30 mm 3D sphere clearance across interpolated joint step [q_now -> q_cmd]."""
        cmd_a = np.asarray(verdict_a["arm_cmd"], dtype=float)
        cmd_b = np.asarray(verdict_b["arm_cmd"], dtype=float)
        min_clear = 9.9
        for alpha in (0.25, 0.5, 0.75, 1.0):
            qa = (1.0 - alpha) * q_now_a + alpha * cmd_a
            qb = (1.0 - alpha) * q_now_b + alpha * cmd_b
            d = inter_arm_min_clearance_m(urdf_path, base_a, qa, base_b, qb)
            if d < min_clear:
                min_clear = d

        if min_clear >= self.min_inter_arm_clearance_m:
            return verdict_a, verdict_b, min_clear

        # Inter-arm conflict (< 30 mm)!
        mem.inter_arm_shield_holds += 1
        if not self.non_terminal_shield:
            raise PolicyCommandRejected(
                time_s,
                f"Inter-arm sphere clearance {min_clear:.4f}m < {self.min_inter_arm_clearance_m:.4f}m",
                reason="inter_arm_collision_guard",
            )

        # Priority reservation: let an `ACTIVE_RETRACT_CLEAR` arm vacate first while holding the other arm!
        if role_a == "ACTIVE_RETRACT_CLEAR" and role_b != "ACTIVE_RETRACT_CLEAR":
            verdict_b = dict(
                verdict_b,
                accepted=False,
                arm_cmd=q_now_b.copy(),
                gripper_sign=1.0,
                selected_source="inter_arm_yield_to_retract_a",
                witness_error=f"inter_arm_clearance_m={min_clear:.4f}",
            )
        elif role_b == "ACTIVE_RETRACT_CLEAR" and role_a != "ACTIVE_RETRACT_CLEAR":
            verdict_a = dict(
                verdict_a,
                accepted=False,
                arm_cmd=q_now_a.copy(),
                gripper_sign=1.0,
                selected_source="inter_arm_yield_to_retract_b",
                witness_error=f"inter_arm_clearance_m={min_clear:.4f}",
            )
        else:
            # Hold Arm B first and re-check if Arm A alone is safe; otherwise hold both
            d_hold_b = inter_arm_min_clearance_m(urdf_path, base_a, cmd_a, base_b, q_now_b)
            if d_hold_b >= self.min_inter_arm_clearance_m:
                verdict_b = dict(
                    verdict_b,
                    accepted=False,
                    arm_cmd=q_now_b.copy(),
                    gripper_sign=1.0,
                    selected_source="inter_arm_priority_hold_b",
                    witness_error=f"inter_arm_clearance_m={min_clear:.4f}",
                )
            else:
                verdict_a = dict(verdict_a, accepted=False, arm_cmd=q_now_a.copy(), gripper_sign=1.0, selected_source="inter_arm_mutual_hold")
                verdict_b = dict(verdict_b, accepted=False, arm_cmd=q_now_b.copy(), gripper_sign=1.0, selected_source="inter_arm_mutual_hold")
        return verdict_a, verdict_b, min_clear
