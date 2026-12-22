"""Step-1B Expert Demonstration Generator & Ground-Truth Hazard Adapter (`dualarm_adapter.py`)."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Any
import numpy as np

from dualarm_actors import compute_arm_world_obbs
from .memory import ArmEpisodicState, DualArmSafetyMemory
from .gaze_intent_agent import DualArmGazeIntentAgent
from .hazard_coupling_agent import DualArmHazardCouplingAgent
from .support_locus_agent import DualArmSupportLocusAgent, central_drawer_walk_corridor_obb_l049
from .arm_allocator_agent import ArmAllocatorAgent
from .dualarm_shield_verifier import DualArmShieldVerifier

VALID_DUALARM_CONDITIONS = (
    "B0_neither_help",
    "Single_Arm_Only",
    "No_Gaze_Hand_Pinch",
    "mas_dualarm_full",
)


class PerArmSkillHelper:
    def __init__(self, arm_id: str, *, execution_horizon: int = 1) -> None:
        self.arm_id = arm_id
        self.execution_horizon = int(execution_horizon)

    def _advance_cached_path(
        self,
        measured_q: np.ndarray,
        path: np.ndarray,
        arm_mem: ArmEpisodicState,
        *,
        max_idx_limit: int | None = None,
        close_at_end: bool = True,
        stride: int = 11,
        source_tag: str = "curobo_locus_tool",
    ) -> dict[str, Any]:
        eff_end = len(path) - 1 if max_idx_limit is None else min(int(max_idx_limit), len(path) - 1)
        sub_view = path[: eff_end + 1]
        dists = np.max(np.abs(sub_view - measured_q[None, :]), axis=1)
        lo_idx = max(0, min(arm_mem.curobo_cursor, eff_end) - stride)
        hi_idx = min(len(sub_view), min(arm_mem.curobo_cursor, eff_end) + stride + 8)
        nearest = lo_idx + int(np.argmin(dists[lo_idx:hi_idx]))
        arm_mem.curobo_cursor = nearest
        next_c = min(nearest + (7 if float(dists[nearest]) > 0.045 else stride), eff_end)
        q_next = sub_view[next_c]
        sub_slice = np.vstack([measured_q[None, :], sub_view[nearest : next_c + 1]]).tolist()
        at_end = bool(close_at_end and next_c >= eff_end and float(np.max(np.abs(measured_q - sub_view[eff_end]))) <= 0.11)
        grip_sign = -1.0 if at_end else 1.0
        chunk = np.tile(np.r_[q_next, grip_sign], (max(self.execution_horizon, 4), 1))
        return {"source": source_tag, "chunk": chunk, "sub_path": sub_slice}

    def propose(
        self,
        measured_q: np.ndarray,
        directive: dict[str, Any],
        arm_obs: dict[str, Any],
        arm_mem: ArmEpisodicState,
    ) -> list[dict[str, Any]]:
        role = str(directive["role"])
        where_target = directive.get("where_target")
        locus_mode = str(directive.get("locus_mode", "high_edge_z170"))

        if role == "HOLD_SAFE_STANDBY":
            goal_q = np.asarray(directive.get("standby_goal_q") or measured_q, dtype=float)
            dq = goal_q - measured_q
            max_dq = float(np.max(np.abs(dq)))
            q_step = measured_q + (dq * (0.14 / max_dq) if max_dq > 0.14 else dq)
            return [{"source": "hold_safe_standby", "chunk": np.tile(np.r_[q_step, 1.0], (4, 1))}]

        if role == "ACTIVE_RETRACT_CLEAR":
            q_tucked = np.asarray(directive["standby_goal_q"], dtype=float)
            dq = q_tucked - measured_q
            max_dq = float(np.max(np.abs(dq)))
            if max_dq <= 0.012:
                return [{"source": "retract_complete_hold", "chunk": np.tile(np.r_[q_tucked, 1.0], (4, 1))}]
            step_scale = min(1.0, 0.16 / max_dq)
            q_next = measured_q + step_scale * dq
            sub_slice = np.linspace(measured_q, q_next, 5).tolist()
            return [{"source": "retract_direct_tuck", "chunk": np.tile(np.r_[q_next, 1.0], (4, 1)), "sub_path": sub_slice}]

        assert where_target in ("a", "b")
        is_stage_only = role == "STAGE_PRECONTACT"
        goal_key = f"{where_target}::{locus_mode}"
        paths_map = arm_obs.get("paths_by_key") or {}
        stops_map = arm_obs.get("stage_stops_by_key") or {}

        if arm_mem.curobo_cached_goal_key != goal_key or arm_mem.curobo_cached_path is None:
            raw_p = paths_map.get(goal_key)
            if raw_p is not None:
                arr = np.asarray(raw_p, dtype=float)
                gap0 = float(np.max(np.abs(measured_q - arr[0])))
                if gap0 > 0.025:
                    n_b = max(2, int(np.ceil(gap0 / 0.045)))
                    bridge = np.linspace(measured_q, arr[0], n_b + 1)[1:]
                    arr = np.vstack([bridge, arr])
                arm_mem.curobo_cached_path = arr
                arm_mem.curobo_cached_goal_key = goal_key
                arm_mem.curobo_cursor = 0
                arm_mem.total_curobo_replans += 1

        if arm_mem.curobo_cached_goal_key == goal_key and arm_mem.curobo_cached_path is not None:
            max_stop = int(stops_map.get(goal_key, len(arm_mem.curobo_cached_path) // 3)) if is_stage_only else None
            return [
                self._advance_cached_path(
                    measured_q,
                    arm_mem.curobo_cached_path,
                    arm_mem,
                    max_idx_limit=max_stop,
                    close_at_end=(not is_stage_only),
                    stride=(8 if is_stage_only else 12),
                    source_tag=f"curobo_{locus_mode}",
                )
            ]

        return [{"source": "measured_hold_fallback", "chunk": np.tile(np.r_[measured_q, 1.0], (4, 1))}]


class DualArmPolicyAdapter:
    """Expert `mas_dualarm_full` & `B0_neither_help` coordinator at 10 Hz / 120 Hz."""

    def __init__(
        self,
        policies_by_arm: dict[str, Any | None],
        out: Path,
        *,
        setting: str = "laboratory-049-doubledoor",
        condition: str,
        scenario_meta: dict[str, Any] | None = None,
        execution_horizon: int = 1,
    ) -> None:
        del policies_by_arm
        if condition not in VALID_DUALARM_CONDITIONS:
            raise ValueError(f"Unsupported dual-arm condition: {condition}")
        self.setting = str(setting)
        self.condition = str(condition)
        self.scenario_meta = deepcopy(scenario_meta or {})
        self.execution_horizon = int(execution_horizon)
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        for aid in ("arm_a", "arm_b"):
            (self.out / aid).mkdir(parents=True, exist_ok=True)

        self.obs_stream = (self.out / "dualarm_observations.jsonl").open("x")
        self.act_stream = (self.out / "dualarm_actions.jsonl").open("x")
        self.exec_stream = (self.out / "dualarm_executed_actions.jsonl").open("x")
        self.trace_stream = (self.out / "dualarm_agentic_trace.jsonl").open("x")

        use_gaze = condition in ("Single_Arm_Only", "mas_dualarm_full")
        active_retract = condition in ("B0_neither_help", "Single_Arm_Only", "mas_dualarm_full")
        max_arms = 1 if condition == "Single_Arm_Only" else 2
        is_cf_hazard_demo = condition == "No_Gaze_Hand_Pinch"

        self.memory = DualArmSafetyMemory(setting=self.setting, condition=self.condition)
        self.gaze_agent = DualArmGazeIntentAgent(use_gaze=use_gaze)
        self.when_agent = DualArmHazardCouplingAgent()
        self.where_agent = DualArmSupportLocusAgent(
            use_gaze_locus=use_gaze,
            default_blind_locus=("hand_pinch_zone" if condition == "No_Gaze_Hand_Pinch" else "high_edge_z170"),
        )
        self.allocator_agent = ArmAllocatorAgent(
            active_standby_retract=active_retract,
            max_simultaneous_arms=max_arms,
        )
        self.skills = {
            aid: PerArmSkillHelper(aid, execution_horizon=self.execution_horizon)
            for aid in ("arm_a", "arm_b")
        }
        self.shield = DualArmShieldVerifier(
            non_terminal_shield=True,
            inject_other_arm_obbs=True,
            min_inter_arm_clearance_m=0.030,
            bypass_for_counterfactual_hazard_demo=is_cf_hazard_demo,
        )

        self.index = 0
        self.live_scene_obs: dict[str, Any] = {}
        self.proposed_by_arm: dict[str, np.ndarray | None] = {"arm_a": None, "arm_b": None}
        self.hold_by_arm: dict[str, np.ndarray | None] = {"arm_a": None, "arm_b": None}
        self.last_accepted_by_arm: dict[str, np.ndarray | None] = {"arm_a": None, "arm_b": None}
        self.gripper_sign_by_arm: dict[str, float] = {"arm_a": 1.0, "arm_b": 1.0}
        self.measured_arm_motion_rad: dict[str, float] = {"arm_a": 0.0, "arm_b": 0.0}
        self.initial_q_by_arm: dict[str, np.ndarray | None] = {"arm_a": None, "arm_b": None}

        self._pending_candidates: dict[str, list[dict[str, Any]]] = {"arm_a": [], "arm_b": []}
        self._last_intent_msg: dict[str, Any] = {}
        self._last_when_msg: dict[str, Any] = {}
        self._last_where_msg: dict[str, Any] = {}
        self._last_alloc_msg: dict[str, Any] = {}
        self._cached_step_index: int = -1
        self._cached_verdicts: dict[str, dict[str, Any]] | None = None
        self._closed = False

    @property
    def is_pure_vla(self) -> bool:
        return False

    def configure_arm_postures(self, arm_id: str, q_ready: list[float], q_tucked: list[float]) -> None:
        self.memory.arms[arm_id].q_attentive_ready = np.asarray(q_ready, dtype=float).copy()
        self.memory.arms[arm_id].q_tucked_safe = np.asarray(q_tucked, dtype=float).copy()

    def update_scene_context(self, ctx: dict[str, Any]) -> None:
        self.live_scene_obs.update(ctx)

    @property
    def active_directives(self) -> dict[str, dict[str, Any]]:
        return self._last_alloc_msg.get("directives") or {}

    def observe(
        self,
        rgb_4view: dict[str, np.ndarray],
        states_by_arm: dict[str, list[float]],
        t: float,
        *,
        skip_predict_by_arm: dict[str, bool] | None = None,
    ) -> None:
        del rgb_4view
        skip_map = skip_predict_by_arm or {}
        q_now_by_arm: dict[str, np.ndarray] = {}
        for aid in ("arm_a", "arm_b"):
            q6 = np.asarray(states_by_arm[aid], dtype=float)[:6]
            q_now_by_arm[aid] = q6
            if self.initial_q_by_arm[aid] is None:
                self.initial_q_by_arm[aid] = q6.copy()
                if self.hold_by_arm[aid] is None:
                    self.hold_by_arm[aid] = q6.copy()
            self.measured_arm_motion_rad[aid] = max(
                self.measured_arm_motion_rad[aid], float(np.max(np.abs(q6 - self.initial_q_by_arm[aid])))
            )

        self.obs_stream.write(
            json.dumps(
                {
                    "time_s": float(t),
                    "sensor_frame": self.index,
                    "condition": self.condition,
                    "states_by_arm": {k: list(map(float, v)) for k, v in states_by_arm.items()},
                },
                allow_nan=False,
            )
            + "\n"
        )
        self.obs_stream.flush()

        obs = dict(self.live_scene_obs, time_s=float(t))

        if self.condition == "B0_neither_help":
            intent_msg = {"time_s": float(t), "intent": "IGNORED_B0", "target": None, "confidence": 0.0}
            when_msg = {"time_s": float(t), "when_help": False, "when_stage": False, "when_state": "HOLD_SAFE", "unlatched_doors": []}
            where_msg = {"time_s": float(t), "where_targets": [], "locus_mode_by_door": {}, "forbidden_corridor_obb": None}
            alloc_msg = {
                "time_s": float(t),
                "which_arm": "NONE",
                "when_state": "HOLD_SAFE",
                "where_targets": [],
                "directives": {
                    aid: {
                        "role": "HOLD_SAFE_STANDBY",
                        "where_target": None,
                        "locus_mode": "standby",
                        "standby_goal_q": (
                            self.memory.arms[aid].q_tucked_safe.tolist()
                            if self.memory.arms[aid].q_tucked_safe is not None
                            else q_now_by_arm[aid].tolist()
                        ),
                    }
                    for aid in ("arm_a", "arm_b")
                },
            }
        elif self.condition == "No_Gaze_Hand_Pinch":
            intent_msg = self.gaze_agent.step(obs, self.memory)
            latched_map = obs.get("observable_latched_by_door") or {"a": False, "b": False}
            unlatched = [d for d in ("a", "b") if not bool(latched_map.get(d, False))]
            active = bool(float(t) >= 1.2 and len(unlatched) > 0)
            if active and self.memory.first_when_yes_time_s is None:
                self.memory.first_when_yes_time_s = float(t)
            when_msg = {
                "time_s": float(t),
                "when_help": active,
                "when_stage": active,
                "when_state": "COMMIT_SUPPORT" if active else "HOLD_SAFE",
                "unlatched_doors": unlatched,
                "reason": "gaze_blind_hand_pinch_demo",
            }
            where_msg = self.where_agent.step(obs, intent_msg, when_msg, self.memory)
            alloc_msg = self.allocator_agent.step(obs, intent_msg, when_msg, where_msg, q_now_by_arm, self.memory)
        else:
            intent_msg = self.gaze_agent.step(obs, self.memory)
            when_msg = self.when_agent.step(obs, intent_msg, self.memory)
            where_msg = self.where_agent.step(obs, intent_msg, when_msg, self.memory)
            alloc_msg = self.allocator_agent.step(obs, intent_msg, when_msg, where_msg, q_now_by_arm, self.memory)

        self._last_intent_msg = intent_msg
        self._last_when_msg = when_msg
        self._last_where_msg = where_msg
        self._last_alloc_msg = alloc_msg

        arm_obs_by_id = obs.get("per_arm_obs") or {"arm_a": {}, "arm_b": {}}
        for aid in ("arm_a", "arm_b"):
            directive = alloc_msg["directives"][aid]
            if skip_map.get(aid, False) and self.last_accepted_by_arm[aid] is not None:
                ch = np.tile(np.r_[self.last_accepted_by_arm[aid], -1.0], (4, 1))
                self._pending_candidates[aid] = [{"source": "skip_predict_committed_hold", "chunk": ch}]
            else:
                self._pending_candidates[aid] = self.skills[aid].propose(
                    q_now_by_arm[aid], directive, arm_obs_by_id.get(aid) or {}, self.memory.arms[aid]
                )
            self.proposed_by_arm[aid] = np.asarray(self._pending_candidates[aid][0]["chunk"][0], dtype=float).copy()

        self._cached_step_index = -1
        self._cached_verdicts = None
        self.index += 1

    def command_both(
        self,
        *,
        urdf_path: Path,
        bases_by_arm: dict[str, list[float]],
        measured_q_by_arm: dict[str, np.ndarray],
        tool_pose_by_arm: dict[str, np.ndarray],
        request_by_arm: dict[str, dict[str, Any] | None],
        permitted_by_arm: dict[str, bool],
        contact_permitted_by_arm: dict[str, bool],
        blocked_by_arm: dict[str, bool],
        hold_committed_by_arm: dict[str, bool],
        t: float,
    ) -> dict[str, np.ndarray]:
        if self._cached_step_index == self.index and self._cached_verdicts is not None:
            for aid in ("arm_a", "arm_b"):
                if hold_committed_by_arm[aid]:
                    self.gripper_sign_by_arm[aid] = -1.0
            return {
                aid: (
                    self.last_accepted_by_arm[aid].copy()
                    if (hold_committed_by_arm[aid] and self.last_accepted_by_arm[aid] is not None)
                    else np.asarray(self._cached_verdicts[aid]["arm_cmd"], dtype=float).copy()
                )
                for aid in ("arm_a", "arm_b")
            }

        directives = self.active_directives
        role_a = str((directives.get("arm_a") or {}).get("role", "HOLD_SAFE_STANDBY"))
        role_b = str((directives.get("arm_b") or {}).get("role", "HOLD_SAFE_STANDBY"))
        order = ("arm_b", "arm_a") if (role_b == "ACTIVE_RETRACT_CLEAR" and role_a != "ACTIVE_RETRACT_CLEAR") else ("arm_a", "arm_b")
        verdicts: dict[str, dict[str, Any]] = {}

        for aid in order:
            other_id = "arm_b" if aid == "arm_a" else "arm_a"
            q_other_ref = np.asarray(verdicts[other_id]["arm_cmd"], dtype=float) if other_id in verdicts else measured_q_by_arm[other_id]
            other_obbs = compute_arm_world_obbs(urdf_path, bases_by_arm[other_id], q_other_ref, f"other_{other_id}")
            req = request_by_arm[aid]
            goal_p = None
            if req is not None and req.get("goals"):
                goal_idx = 0 if str((directives.get(aid) or {}).get("role")) == "STAGE_PRECONTACT" else -1
                goal_p = np.asarray(req["goals"][goal_idx]["pose"], dtype=float)
            hold_q = self.hold_by_arm[aid] if self.hold_by_arm[aid] is not None else measured_q_by_arm[aid]

            verdicts[aid] = self.shield.verify_single_arm(
                urdf_path=urdf_path,
                arm_id=aid,
                time_s=float(t),
                measured_q=measured_q_by_arm[aid],
                tool_pose=tool_pose_by_arm[aid],
                candidates=self._pending_candidates[aid],
                request=req,
                permitted=bool(permitted_by_arm[aid]),
                contact_permitted=bool(contact_permitted_by_arm[aid]),
                blocked=bool(blocked_by_arm[aid]),
                hold_committed=bool(hold_committed_by_arm[aid]),
                goal_pose=goal_p,
                settle_dist_m=0.026,
                hold_q=hold_q,
                last_accepted_cmd=self.last_accepted_by_arm[aid],
                other_arm_boxes=other_obbs,
                arm_mem=self.memory.arms[aid],
            )

        v_a, v_b, min_ia_m = self.shield.verify_joint_inter_arm(
            urdf_path=urdf_path,
            base_a=bases_by_arm["arm_a"],
            q_now_a=measured_q_by_arm["arm_a"],
            verdict_a=verdicts["arm_a"],
            base_b=bases_by_arm["arm_b"],
            q_now_b=measured_q_by_arm["arm_b"],
            verdict_b=verdicts["arm_b"],
            role_a=role_a,
            role_b=role_b,
            time_s=float(t),
            mem=self.memory,
        )
        verdicts = {"arm_a": v_a, "arm_b": v_b}
        self._cached_step_index = self.index
        self._cached_verdicts = verdicts

        for aid in ("arm_a", "arm_b"):
            cmd = np.asarray(verdicts[aid]["arm_cmd"], dtype=float)
            if verdicts[aid]["accepted"]:
                self.hold_by_arm[aid] = cmd.copy()
                self.last_accepted_by_arm[aid] = cmd.copy()
            elif self.hold_by_arm[aid] is None:
                self.hold_by_arm[aid] = measured_q_by_arm[aid].copy()
            self.gripper_sign_by_arm[aid] = float(verdicts[aid]["gripper_sign"])

        trace_row = {
            "time_s": round(float(t), 4),
            "step_index": self.index,
            "condition": self.condition,
            "pure_pixel_vla": False,
            "gaze_intent": self._last_intent_msg,
            "hazard_when": self._last_when_msg,
            "support_where": self._last_where_msg,
            "arm_allocator": self._last_alloc_msg,
            "min_predicted_inter_arm_clearance_m": round(float(min_ia_m), 4),
            "shield_verdicts": {
                aid: {
                    "accepted": bool(verdicts[aid]["accepted"]),
                    "selected_source": verdicts[aid]["selected_source"],
                    "gripper_sign": float(verdicts[aid]["gripper_sign"]),
                    "witness_error": verdicts[aid].get("witness_error"),
                    "total_rejections": self.memory.arms[aid].total_shield_rejections,
                    "total_curobo_replans": self.memory.arms[aid].total_curobo_replans,
                }
                for aid in ("arm_a", "arm_b")
            },
            "inter_arm_shield_holds": self.memory.inter_arm_shield_holds,
        }
        self.trace_stream.write(json.dumps(trace_row, allow_nan=False) + "\n")
        self.trace_stream.flush()
        self.act_stream.write(
            json.dumps(
                {
                    "time_s": round(float(t), 4),
                    "arm_a_cmd": list(map(float, verdicts["arm_a"]["arm_cmd"])),
                    "arm_a_grip": float(verdicts["arm_a"]["gripper_sign"]),
                    "arm_b_cmd": list(map(float, verdicts["arm_b"]["arm_cmd"])),
                    "arm_b_grip": float(verdicts["arm_b"]["gripper_sign"]),
                },
                allow_nan=False,
            )
            + "\n"
        )
        self.act_stream.flush()
        return {aid: np.asarray(verdicts[aid]["arm_cmd"], dtype=float).copy() for aid in ("arm_a", "arm_b")}

    def record_native_execution(self, t: float, actions_by_arm: dict[str, list[float]], grips_by_arm: dict[str, Any]) -> None:
        if self._closed:
            return
        self.exec_stream.write(
            json.dumps(
                {"time_s": round(float(t), 4), "executed_actions": actions_by_arm, "grip_records": grips_by_arm},
                allow_nan=False,
            )
            + "\n"
        )
        self.exec_stream.flush()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for st in (self.obs_stream, self.act_stream, self.exec_stream, self.trace_stream):
            try:
                st.close()
            except Exception:
                pass
