"""Unified DualArmPolicyAdapter implementing all 6 Multi-Arm Pilot Conditions.

Conditions (`VALID_DUALARM_CONDITIONS`):
1. `B0_neither_help`          — Both arms parked at `q_tucked_safe` (`WHEN=NO`, `WHICH=NONE`); establishes
                                pure environmental hurt/startle ground truth without robot interference.
2. `B1_oracle_right_arm`      — Counterfactual optimal arm (`gt_which_arm`) braces `gt_where` on time while
                                `gt_standby_arm` actively retracts to `q_tucked_safe`.
3. `B2_wrong_arm`             — Counterfactual inverted `WHICH_ARM`: right `WHEN` and `WHERE`, but the
                                opposite-side wrong arm (`¬gt_which_arm`) attempts cross-midline reach while
                                the human-side arm stays in `q_attentive_ready`!
4. `B3_independent_2x_gr00t`  — Two uncoordinated single-arm `GR00T N1.6` policies (each fed its own 3-view
                                slice `(exo, human_gaze, robot_k_ego)` + `state_k in R^7`, no `ArmAllocator`,
                                no `WHEN` restraint gate, terminal collision guard).
5. `mas_dualarm_naive_standby`— Ablation: `WHEN + WHERE + WHICH_ARM` enabled, WITHOUT active standby retract
                                or inter-arm OBB/tube reservation (leaves non-acting arm at `q_attentive_ready`
                                or frozen mid-stage after a gaze switch!).
6. `mas_dualarm_full`         — Full `GazeSafe-DualArm`: `GazeIntent` -> `HazardCoupling` (`WHEN`) ->
                                `SupportLocus` (`WHERE`) -> `ArmAllocator` (`WHICH_ARM` + `ACTIVE_RETRACT_CLEAR`) ->
                                `DualArmShieldVerifier` (cross-arm OBBs + 30 mm sphere shield + witness replan).
"""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
from typing import Any
import numpy as np

from dualarm_actors import compute_arm_world_obbs
from .memory import ArmEpisodicState, DualArmSafetyMemory
from .gaze_intent_agent import DualArmGazeIntentAgent
from .hazard_coupling_agent import DualArmHazardCouplingAgent
from .support_locus_agent import DualArmSupportLocusAgent, extraction_corridor_obb_l029
from .arm_allocator_agent import ArmAllocatorAgent
from .dualarm_shield_verifier import DualArmShieldVerifier

VALID_DUALARM_CONDITIONS = (
    "B0_neither_help",
    "B1_oracle_right_arm",
    "B2_wrong_arm",
    "B3_independent_2x_gr00t",
    "mas_dualarm_naive_standby",
    "mas_dualarm_full",
)


class PerArmSkillHelper:
    """Per-arm hybrid VLA + callable cuRobo trajectory generator (`STAGE`, `COMMIT`, `RETRACT`)."""

    def __init__(
        self,
        arm_id: str,
        policy: Any | None,
        *,
        num_vla_samples: int = 3,
        allow_curobo_tool: bool = True,
        execution_horizon: int = 1,
    ) -> None:
        self.arm_id = arm_id
        self.policy = policy
        self.num_vla_samples = int(num_vla_samples)
        self.allow_curobo_tool = bool(allow_curobo_tool)
        self.execution_horizon = int(execution_horizon)

    def observe_vla(self, rgb_slice: dict[str, np.ndarray], state7: list[float], t: float) -> None:
        if self.policy is not None:
            self.policy.observe(rgb_slice, state7, float(t))

    def _advance_cached_path(
        self,
        measured_q: np.ndarray,
        path: np.ndarray,
        arm_mem: ArmEpisodicState,
        *,
        max_idx_limit: int | None = None,
        close_at_end: bool = True,
        stride: int = 10,
        source_tag: str = "curobo_locus_tool",
    ) -> dict[str, Any]:
        eff_end = len(path) - 1 if max_idx_limit is None else min(int(max_idx_limit), len(path) - 1)
        sub_view = path[: eff_end + 1]
        dists = np.max(np.abs(sub_view - measured_q[None, :]), axis=1)
        cur_clamped = min(max(0, arm_mem.curobo_cursor), eff_end)
        # Never regress cursor when tracking cleanly; break ties toward the furthest forward duplicate waypoint!
        lo_idx = cur_clamped if float(dists[cur_clamped]) <= 0.055 else max(0, cur_clamped - stride)
        hi_idx = min(len(sub_view), cur_clamped + stride + 18)
        win_dists = dists[lo_idx:hi_idx]
        min_d = float(np.min(win_dists))
        near_ties = np.where(win_dists <= min_d + 1.5e-3)[0]
        nearest = lo_idx + int(near_ties[-1])
        arm_mem.curobo_cursor = nearest

        step_adv = 6 if min_d > 0.040 else stride
        next_c = min(nearest + step_adv, eff_end)
        # Skip past any zero-velocity dwell plateau between CuRobo segments while bounding per-tick joint step <= 0.16 rad
        while next_c < eff_end and float(np.max(np.abs(sub_view[next_c] - measured_q))) < 0.025:
            next_c += 1
        while next_c > nearest + 1 and float(np.max(np.abs(sub_view[next_c] - measured_q))) > 0.165:
            next_c -= 1

        q_next = sub_view[next_c]
        arm_mem.curobo_cursor = next_c if float(np.max(np.abs(q_next - measured_q))) < 1e-4 else nearest
        sub_slice = np.vstack([measured_q[None, :], sub_view[nearest : next_c + 1]]).tolist()
        at_end = bool(close_at_end and next_c >= eff_end and float(np.max(np.abs(measured_q - sub_view[eff_end]))) <= 0.085)
        grip_sign = -1.0 if at_end else 1.0
        chunk = np.tile(np.r_[q_next, grip_sign], (max(self.execution_horizon, 4), 1))
        return {"source": source_tag, "chunk": chunk, "sub_path": sub_slice}

    def propose(
        self,
        measured_q: np.ndarray,
        tool_pose: np.ndarray,
        directive: dict[str, Any],
        arm_obs: dict[str, Any],
        arm_mem: ArmEpisodicState,
        *,
        monolithic_only: bool = False,
    ) -> list[dict[str, Any]]:
        role = str(directive["role"])
        where_target = directive.get("where_target")

        if monolithic_only:
            if self.policy is not None:
                arr = np.asarray(self.policy.predict(), dtype=float)
                return [{"source": f"monolithic_gr00t_{self.arm_id}", "chunk": arr}]
            chunk = np.tile(np.r_[measured_q, 1.0], (4, 1))
            return [{"source": "missing_policy_hold", "chunk": chunk}]

        # 1. Passive safe standby hold
        if role == "HOLD_SAFE_STANDBY":
            goal_q = np.asarray(directive.get("standby_goal_q") or measured_q, dtype=float)
            dq = goal_q - measured_q
            max_dq = float(np.max(np.abs(dq)))
            q_step = measured_q + (dq * (0.14 / max_dq) if max_dq > 0.14 else dq)
            chunk = np.tile(np.r_[q_step, 1.0], (4, 1))
            return [{"source": "hold_safe_standby", "chunk": chunk}]

        # 2. Active Stay-Clear Retraction toward `q_tucked_safe`
        if role == "ACTIVE_RETRACT_CLEAR":
            q_tucked = np.asarray(directive["standby_goal_q"], dtype=float)
            dq = q_tucked - measured_q
            max_dq = float(np.max(np.abs(dq)))
            if max_dq <= 0.015:
                chunk = np.tile(np.r_[q_tucked, 1.0], (4, 1))
                return [{"source": "retract_complete_hold", "chunk": chunk}]
            # Smooth bounded retract step (<= 0.16 rad/tick) + optional cuRobo retract path if witness occurred
            retract_paths = arm_obs.get("retract_paths") or {}
            if arm_mem.curobo_cached_goal_key == "tucked_safe" and arm_mem.curobo_cached_path is not None:
                return [
                    self._advance_cached_path(
                        measured_q,
                        arm_mem.curobo_cached_path,
                        arm_mem,
                        close_at_end=False,
                        stride=12,
                        source_tag="curobo_active_retract",
                    )
                ]
            if "tucked_safe" in retract_paths and retract_paths["tucked_safe"] is not None and arm_mem.consecutive_shield_holds > 0:
                arr = np.asarray(retract_paths["tucked_safe"], dtype=float)
                arm_mem.curobo_cached_path = arr
                arm_mem.curobo_cached_goal_key = "tucked_safe"
                arm_mem.curobo_cursor = 0
                arm_mem.total_curobo_replans += 1
                return [
                    self._advance_cached_path(
                        measured_q,
                        arr,
                        arm_mem,
                        close_at_end=False,
                        stride=12,
                        source_tag="curobo_active_retract",
                    )
                ]
            step_scale = min(1.0, 0.16 / max_dq)
            q_next = measured_q + step_scale * dq
            sub_slice = np.linspace(measured_q, q_next, 5).tolist()
            chunk = np.tile(np.r_[q_next, 1.0], (4, 1))
            return [{"source": "retract_direct_tuck", "chunk": chunk, "sub_path": sub_slice}]

        # 3. `STAGE_PRECONTACT` or `ACTIVE_SUPPORT` toward `where_target` (`'a'` or `'b'`)
        assert where_target in ("a", "b")
        is_stage_only = role == "STAGE_PRECONTACT"
        candidates: list[dict[str, Any]] = []

        if self.policy is not None and not is_stage_only:
            n_q = 1 if not self.allow_curobo_tool else max(1, self.num_vla_samples)
            predict_multi = getattr(self.policy, "predict_multi", None)
            if callable(predict_multi) and n_q > 1:
                for k_idx, ch in enumerate(predict_multi(n_q)):
                    arr = np.asarray(ch, dtype=float)
                    if arr.ndim == 2 and arr.shape[1] == 7 and np.isfinite(arr).all():
                        candidates.append({"source": f"vla_sample_{k_idx}", "chunk": arr})
            else:
                arr = np.asarray(self.policy.predict(), dtype=float)
                if arr.ndim == 2 and arr.shape[1] == 7 and np.isfinite(arr).all():
                    candidates.append({"source": "vla_nominal", "chunk": arr})

        if self.allow_curobo_tool:
            pre_map = arm_obs.get("curobo_paths_by_target") or {}
            stage_idx_map = arm_obs.get("curobo_stage_stop_by_target") or {}
            goal_key = f"target_{where_target}"

            if arm_mem.curobo_cached_goal_key != goal_key or arm_mem.curobo_cached_path is None:
                raw_p = pre_map.get(where_target)
                if raw_p is not None:
                    arr = np.asarray(raw_p, dtype=float)
                    nearest0 = int(np.argmin(np.max(np.abs(arr - measured_q[None, :]), axis=1)))
                    gap0 = float(np.max(np.abs(measured_q - arr[0])))
                    offset_shift = 0
                    if nearest0 == 0 and gap0 > 0.04:
                        n_bridge = max(2, int(np.ceil(gap0 / 0.05)))
                        bridge = np.linspace(measured_q, arr[0], n_bridge + 1)[1:]
                        offset_shift = len(bridge)
                        arr = np.vstack([bridge, arr])
                    arm_mem.curobo_cached_path = arr
                    arm_mem.curobo_cached_goal_key = goal_key
                    arm_mem.curobo_cursor = 0
                    arm_mem.total_curobo_replans += 1
                    arm_obs["_bridge_offset_" + where_target] = offset_shift
                else:
                    # Live cuRobo call if not precomputed (e.g. after gaze switch from displaced pose!)
                    live_req = (arm_obs.get("live_plan_requests_by_target") or {}).get(where_target)
                    if live_req is not None:
                        try:
                            from isaac_native.ur10_support import plan_pose_sequence_isolated

                            fix_copy = deepcopy(live_req["fixture"])
                            fix_copy.setdefault("diagnostic", {}).pop("reference_saved_paths", None)
                            if os.environ.get("AGENTIC_LOCAL_NATIVE_PLANNER") == "1":
                                fix_copy["diagnostic"]["planner_backend"] = "native"
                            fix_copy["diagnostic"]["planner_num_trajopt_seeds"] = 6
                            res = plan_pose_sequence_isolated(
                                measured_q.tolist(),
                                tool_pose.tolist(),
                                live_req["base"],
                                live_req["boxes"],
                                live_req["goals"],
                                fix_copy,
                                live_req.get("contact_target", []),
                            )
                            arr = np.asarray(res[0], dtype=float)
                            if arr.ndim == 2 and arr.shape[1] == 6 and len(arr) >= 2:
                                arm_mem.curobo_cached_path = arr
                                arm_mem.curobo_cached_goal_key = goal_key
                                arm_mem.curobo_cursor = 0
                                arm_mem.total_curobo_replans += 1
                                segs = res[1].get("segments", [])
                                if segs:
                                    stage_idx_map[where_target] = max(0, int(segs[0].get("samples", len(arr) // 3)) - 1)
                        except Exception:
                            pass

            if arm_mem.curobo_cached_goal_key == goal_key and arm_mem.curobo_cached_path is not None:
                base_stop = stage_idx_map.get(where_target)
                bridge_off = int(arm_obs.get("_bridge_offset_" + where_target, 0))
                max_stop = (
                    (int(base_stop) + bridge_off if base_stop is not None else max(1, len(arm_mem.curobo_cached_path) // 3))
                    if is_stage_only
                    else None
                )
                curobo_cand = self._advance_cached_path(
                    measured_q,
                    arm_mem.curobo_cached_path,
                    arm_mem,
                    max_idx_limit=max_stop,
                    close_at_end=(not is_stage_only),
                    stride=(8 if is_stage_only else 10),
                    source_tag=("curobo_outer_stage" if is_stage_only else "curobo_locus_tool"),
                )
                if arm_mem.consecutive_shield_holds > 0 or is_stage_only:
                    candidates.insert(0, curobo_cand)
                else:
                    candidates.append(curobo_cand)

        if not candidates:
            chunk = np.tile(np.r_[measured_q, 1.0], (4, 1))
            candidates.append({"source": "measured_hold_fallback", "chunk": chunk})
        return candidates


class DualArmPolicyAdapter:
    """Coordinates two 7-DoF UR10+2F-85 arms (`arm_a`, `arm_b`) at 10 Hz / 120 Hz."""

    def __init__(
        self,
        policies_by_arm: dict[str, Any | None],
        out: Path,
        *,
        setting: str,
        condition: str,
        scenario_meta: dict[str, Any] | None = None,
        execution_horizon: int = 1,
        validator_dir: Path | None = None,
    ) -> None:
        if condition not in VALID_DUALARM_CONDITIONS:
            raise ValueError(f"Unsupported dual-arm condition: {condition}")
        self.setting = str(setting)
        self.condition = str(condition)
        self.scenario_meta = deepcopy(scenario_meta or {})
        self.execution_horizon = int(execution_horizon)
        self.out = Path(out)
        self.validator_dir = Path(validator_dir) if validator_dir is not None else (self.out / "collision_validator")
        self.validator_dir.mkdir(parents=True, exist_ok=True)

        for aid in ("arm_a", "arm_b"):
            (self.out / aid).mkdir(parents=True, exist_ok=True)
        self.obs_stream = (self.out / "dualarm_observations.jsonl").open("x")
        self.act_stream = (self.out / "dualarm_actions.jsonl").open("x")
        self.exec_stream = (self.out / "dualarm_executed_actions.jsonl").open("x")
        self.trace_stream = (self.out / "dualarm_agentic_trace.jsonl").open("x")

        is_terminal_guard = condition == "B3_independent_2x_gr00t"
        active_retract = condition in ("B0_neither_help", "B1_oracle_right_arm", "mas_dualarm_full")
        inject_cross_obbs = condition in ("B1_oracle_right_arm", "B2_wrong_arm", "mas_dualarm_full")

        self.memory = DualArmSafetyMemory(setting=self.setting, condition=self.condition)
        self.gaze_agent = DualArmGazeIntentAgent(use_gaze=True)
        self.when_agent = DualArmHazardCouplingAgent()
        self.where_agent = DualArmSupportLocusAgent()
        self.allocator_agent = ArmAllocatorAgent(active_standby_retract=active_retract)
        self.skills = {
            aid: PerArmSkillHelper(
                aid,
                policies_by_arm.get(aid),
                num_vla_samples=(3 if condition in ("mas_dualarm_full", "mas_dualarm_naive_standby") else 1),
                allow_curobo_tool=(condition != "B3_independent_2x_gr00t"),
                execution_horizon=self.execution_horizon,
            )
            for aid in ("arm_a", "arm_b")
        }
        self.shield = DualArmShieldVerifier(
            non_terminal_shield=(not is_terminal_guard),
            inject_other_arm_obbs=inject_cross_obbs,
            min_inter_arm_clearance_m=0.030,
            validator_dir=self.validator_dir,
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

    def configure_arm_postures(self, arm_id: str, q_ready: list[float], q_tucked: list[float]) -> None:
        self.memory.arms[arm_id].q_attentive_ready = np.asarray(q_ready, dtype=float).copy()
        self.memory.arms[arm_id].q_tucked_safe = np.asarray(q_tucked, dtype=float).copy()

    def update_scene_context(self, ctx: dict[str, Any]) -> None:
        self.live_scene_obs.update(ctx)

    @property
    def active_directives(self) -> dict[str, dict[str, Any]]:
        return (self._last_alloc_msg.get("directives") or {})

    def observe(
        self,
        rgb_4view: dict[str, np.ndarray],
        states_by_arm: dict[str, list[float]],
        t: float,
        *,
        skip_predict_by_arm: dict[str, bool] | None = None,
    ) -> None:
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

        # Feed per-arm 3-view slices (`exo`, `human_gaze`, `robot_k_ego`) to learned VLA policies
        if self.condition in ("B3_independent_2x_gr00t", "mas_dualarm_naive_standby", "mas_dualarm_full"):
            for aid, ego_key in (("arm_a", "robot_a_ego"), ("arm_b", "robot_b_ego")):
                if not skip_map.get(aid, False):
                    rgb_slice = {
                        "exo": rgb_4view["exo"],
                        "human_gaze": rgb_4view["human_gaze"],
                        "robot_ego": rgb_4view[ego_key],
                    }
                    self.skills[aid].observe_vla(rgb_slice, states_by_arm[aid], float(t))

        obs = dict(self.live_scene_obs, time_s=float(t))

        # --- Condition-specific WHEN + WHERE + WHICH_ARM routing ---
        if self.condition == "B0_neither_help":
            intent_msg = {"time_s": float(t), "intent": "IGNORED_B0", "target": None, "confidence": 0.0}
            when_msg = {"time_s": float(t), "when_help": False, "when_stage": False, "when_state": "HOLD_SAFE", "reason": "B0_neither_help"}
            where_msg = {"time_s": float(t), "where_target": None, "human_pull_side": None, "forbidden_extraction_corridor_obb": None}
            alloc_msg = {
                "time_s": float(t),
                "which_arm": "NONE",
                "when_state": "HOLD_SAFE",
                "where_target": None,
                "directives": {
                    aid: {
                        "role": "HOLD_SAFE_STANDBY",
                        "where_target": None,
                        "standby_goal_q": (
                            self.memory.arms[aid].q_tucked_safe.tolist()
                            if self.memory.arms[aid].q_tucked_safe is not None
                            else q_now_by_arm[aid].tolist()
                        ),
                    }
                    for aid in ("arm_a", "arm_b")
                },
            }

        elif self.condition in ("B1_oracle_right_arm", "B2_wrong_arm"):
            gt_when = bool(self.scenario_meta.get("gt_when", False))
            gt_where = self.scenario_meta.get("gt_where")
            gt_which = str(self.scenario_meta.get("gt_which_arm", "NONE"))
            pull_side = str(self.scenario_meta.get("final_human_target") or self.scenario_meta.get("human_target") or "")
            can_start = float(t) >= float(self.scenario_meta.get("estimated_t_earliest_s", 1.8))
            active = bool(gt_when and can_start and gt_where in ("a", "b"))
            if active and self.memory.first_when_yes_time_s is None:
                self.memory.first_when_yes_time_s = float(t)
            intent_msg = {"time_s": float(t), "intent": "MANIPULATE" if active else "IDLE", "target": pull_side, "confidence": 1.0 if active else 0.0}
            when_msg = {
                "time_s": float(t),
                "when_help": active,
                "when_stage": active,
                "when_state": "COMMIT_SUPPORT" if active else "HOLD_SAFE",
                "reason": self.condition,
            }
            where_msg = {
                "time_s": float(t),
                "where_target": gt_where if active else None,
                "human_pull_side": pull_side if pull_side in ("a", "b") else None,
                "forbidden_extraction_corridor_obb": extraction_corridor_obb_l029(pull_side if pull_side in ("a", "b") else None),
                "coupling_rule": self.condition,
            }
            forced_arm = None
            if active and gt_which in ("arm_a", "arm_b"):
                forced_arm = gt_which if self.condition == "B1_oracle_right_arm" else ("arm_b" if gt_which == "arm_a" else "arm_a")
            alloc_msg = self.allocator_agent.step(
                obs, intent_msg, when_msg, where_msg, q_now_by_arm, self.memory, force_which_arm=forced_arm
            )

        elif self.condition == "B3_independent_2x_gr00t":
            # Two independent end-to-end policies with NO WHEN gate and NO ArmAllocator mutual exclusion!
            if self.memory.first_when_yes_time_s is None:
                self.memory.first_when_yes_time_s = float(t)
            gaze_tmp = self.gaze_agent.step(obs, self.memory)
            ht = gaze_tmp.get("target")
            inferred_where = ("b" if ht == "a" else "a") if ht in ("a", "b") else "b"
            intent_msg = gaze_tmp
            when_msg = {"time_s": float(t), "when_help": True, "when_stage": True, "when_state": "COMMIT_SUPPORT", "reason": "independent_2x_gr00t_always_on"}
            where_msg = {"time_s": float(t), "where_target": inferred_where, "human_pull_side": ht, "forbidden_extraction_corridor_obb": extraction_corridor_obb_l029(ht)}
            self.memory.which_arm = "both"
            alloc_msg = {
                "time_s": float(t),
                "which_arm": "both",
                "when_state": "COMMIT_SUPPORT",
                "where_target": inferred_where,
                "directives": {
                    "arm_a": {"role": "ACTIVE_SUPPORT", "where_target": inferred_where, "standby_goal_q": None},
                    "arm_b": {"role": "ACTIVE_SUPPORT", "where_target": inferred_where, "standby_goal_q": None},
                },
            }

        else:
            # Causal GazeSafe-DualArm (`mas_dualarm_full` & `mas_dualarm_naive_standby`)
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
            t_pose = np.asarray((arm_obs_by_id.get(aid) or {}).get("tool_pose_wxyz", [0, 0, 0, 1, 0, 0, 0]), dtype=float)
            if skip_map.get(aid, False) and self.last_accepted_by_arm[aid] is not None:
                ch = np.tile(np.r_[self.last_accepted_by_arm[aid], -1.0], (4, 1))
                self._pending_candidates[aid] = [{"source": "skip_predict_committed_hold", "chunk": ch}]
            else:
                self._pending_candidates[aid] = self.skills[aid].propose(
                    q_now_by_arm[aid],
                    t_pose,
                    directive,
                    arm_obs_by_id.get(aid) or {},
                    self.memory.arms[aid],
                    monolithic_only=(self.condition == "B3_independent_2x_gr00t"),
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
        """Verify and return safe 6-DoF joint position commands for both arms simultaneously."""
        if self._cached_step_index == self.index and self._cached_verdicts is not None:
            for aid in ("arm_a", "arm_b"):
                if hold_committed_by_arm[aid]:
                    self.gripper_sign_by_arm[aid] = -1.0
            return {
                aid: (
                    measured_q_by_arm[aid].copy()
                    if hold_committed_by_arm[aid] and self.last_accepted_by_arm[aid] is None
                    else (
                        self.last_accepted_by_arm[aid].copy()
                        if hold_committed_by_arm[aid]
                        else np.asarray(self._cached_verdicts[aid]["arm_cmd"], dtype=float).copy()
                    )
                )
                for aid in ("arm_a", "arm_b")
            }

        directives = self.active_directives
        role_a = str((directives.get("arm_a") or {}).get("role", "HOLD_SAFE_STANDBY"))
        role_b = str((directives.get("arm_b") or {}).get("role", "HOLD_SAFE_STANDBY"))

        # Order single-arm verification so a retracting arm computes its exit step FIRST, and the
        # entering arm sees the retracting arm's updated link OBBs!
        order = ("arm_b", "arm_a") if (role_b == "ACTIVE_RETRACT_CLEAR" and role_a != "ACTIVE_RETRACT_CLEAR") else ("arm_a", "arm_b")
        verdicts: dict[str, dict[str, Any]] = {}

        for aid in order:
            other_id = "arm_b" if aid == "arm_a" else "arm_a"
            q_other_ref = (
                np.asarray(verdicts[other_id]["arm_cmd"], dtype=float)
                if other_id in verdicts
                else measured_q_by_arm[other_id]
            )
            other_obbs = compute_arm_world_obbs(urdf_path, bases_by_arm[other_id], q_other_ref, f"other_{other_id}")
            req = request_by_arm[aid]
            goal_p = None
            if req is not None and req.get("goals"):
                goal_idx = 0 if str((directives.get(aid) or {}).get("role")) == "STAGE_PRECONTACT" else -1
                goal_p = np.asarray(req["goals"][goal_idx]["pose"], dtype=float)
            hold_q = self.hold_by_arm[aid] if self.hold_by_arm[aid] is not None else measured_q_by_arm[aid]

            verdicts[aid] = self.shield.verify_single_arm(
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
                settle_dist_m=0.024,
                hold_q=hold_q,
                last_accepted_cmd=self.last_accepted_by_arm[aid],
                other_arm_boxes=other_obbs,
                arm_mem=self.memory.arms[aid],
            )

        # Joint 3D inter-arm sphere clearance check (`>= 30 mm` across interpolated segment!)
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
                {
                    "time_s": round(float(t), 4),
                    "executed_actions": actions_by_arm,
                    "grip_records": grips_by_arm,
                },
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
