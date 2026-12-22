"""One local Isaac Sim process, one workspace, a contiguous set of training scenes."""

from contextlib import closing
import gzip
import json
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parent
CONTEXT = ROOT / "inputs/simulator/task11_v002/assets.usda"


def dual_arm(app, task, recipe, out):
    from agentic_dualarm.dualarm_adapter import DualArmPolicyAdapter

    doors = task == "cabinetdoors"
    hazard = recipe["agentic_hazard"]
    native = out / "native"
    adapter = DualArmPolicyAdapter(
        {"arm_a": None, "arm_b": None},
        out,
        setting="laboratory-049-doubledoor" if doors else "laboratory-029",
        condition="mas_dualarm_full",
        scenario_meta=hazard,
        execution_horizon=1,
        **({} if doors else {"validator_dir": out / "validator"}),
    )
    with closing(adapter):
        shared = dict(
            project_root=ROOT, dualarm_adapter=adapter, curobo_cache_file=out / "curobo_cache.json", fps=24
        )
        if doors:
            from dualarm_doubledoor_episode import run_dualarm_l049_doubledoor_episode

            result = run_dualarm_l049_doubledoor_episode(
                app,
                recipe,
                native,
                CONTEXT,
                duration=14.0,
                record_mp4=False,
                record_clean_views=True,
                **shared,
            )
        else:
            from dualarm_cover_stand_episode import run_dualarm_l029_episode

            result = run_dualarm_l029_episode(
                app,
                recipe,
                native,
                CONTEXT,
                duration=20.0,
                record_hud_mp4=False,
                save_clean_lerobot=True,
                **shared,
            )
    prefix = "stage2_" if doors else "clean_"
    for view in ("exo", "human_gaze", "robot_a_ego", "robot_b_ego"):
        name = f"{prefix}{view}.mp4"
        (native / name).rename(out / name)
    action = bool(result["measured_action_complete"])
    support = bool(result["any_support_holding"])
    if doors:
        # The archived expansion used the native task and tier-specific support criteria.
        if hazard["tier"] == "V2":
            return action and bool(result["both_support_holding"])
        return action and (hazard["tier"] != "V1" or support)
    (native / "obs_act_10hz.jsonl").rename(out / "obs_act_10hz.jsonl")
    if hazard["tier"] == "V1":
        return action and support
    return hazard.get("human_mode") == "inspect_only" or action


def capture(app, task, recipe, index, out):
    if task in ("cabinetdoors", "glassrack"):
        return dual_arm(app, task, recipe, out)
    if task in ("undercar_1pin", "undercar_multibolt"):
        if task == "undercar_1pin":
            from hardened_v2_autohoist_env import run_hardened_v2_autohoist_episode as run
        else:
            from hardened_v3_multistep_env import run_hardened_v3_episode as run
        metrics = run(
            app,
            recipe,
            out,
            project_root=ROOT,
            policy_mode="expert",
            condition_label=f"expert_ep{index:03d}",
            save_per_view_mp4=True,
            save_showcase_mp4=False,
        )
    elif task == "ceilingpanel":
        from overhead_hatch_v2_episode import run_hardened_v2_hatch_episode

        result = run_hardened_v2_hatch_episode(
            app,
            recipe,
            out,
            project_root=ROOT,
            condition="expert_demo",
            duration_s=float(recipe.get("duration_s", 9.5)),
            save_clean_per_view_mp4=True,
            record_hud_mp4=False,
        )
        return result["task_safe_success"]
    elif task == "wideshield_3arm":
        from n3_cowling_episode import run_n3_cowling_episode

        metrics = run_n3_cowling_episode(
            app,
            recipe,
            out,
            project_root=ROOT,
            condition="3Arm_GazeSafe_NArmAllocator",
            duration_s=float(recipe.get("duration_s", 12.4)),
            fps=24,
            record_video=False,
            save_clean_lerobot=True,
        )
    elif task == "undercar_4arm":
        from agentic_n4_autohoist import N4AutoHoistPolicyAdapter, extract_n4_autohoist_safety_metrics
        from n4_autohoist_episode import run_n4_autohoist_episode

        adapter = N4AutoHoistPolicyAdapter(
            out,
            condition="4Arm_GazeSafe_NArmAllocator",
            recipe=recipe,
            gaze_noise_sigma_deg=float(recipe["human_mechanic"].get("gaze_noise_sigma_deg", 3.5)),
        )
        result = run_n4_autohoist_episode(
            app,
            recipe,
            out,
            project_root=ROOT,
            adapter=adapter,
            duration=float(recipe.get("duration_s", 11.5)),
            record_mp4=False,
            save_clean_lerobot=True,
        )
        metrics = extract_n4_autohoist_safety_metrics(out, recipe["agentic_hazard"], result)
    else:
        raise ValueError(task)
    return metrics["safe_episode_success"]


def main(task, start, stop, folder):
    sys.path[:0] = [str(ROOT / "tasks" / task), str(ROOT / "src")]
    os.environ.update(
        STAGE2_PROJECT_ROOT=str(ROOT),
        STAGE2_RENDER_GPU_INDEX="0",
        STAGE2_ASSIGNED_GPU_INDEX="0",
        AGENTIC_LOCAL_NATIVE_PLANNER="1",
        STAGE2_PLANNER_PYTHON=sys.executable,
        STAGE2_PLANNER_BACKEND="native",
    )
    for name in ("DISPLAY", "STAGE2_PLANNING_URDF", "STAGE2_REFERENCE_PERSISTENT"):
        os.environ.pop(name, None)
    from isaacsim import SimulationApp
    from stage2_render_profile import native_app_options

    with gzip.open(ROOT / "scenes" / f"{task}.json.gz", "rt") as stream:
        scenes = json.load(stream)
    if task == "cabinetdoors":
        options = native_app_options({"samples_per_pixel_per_frame": 4, "denoiser": True})
    elif task in ("undercar_1pin", "undercar_multibolt"):
        options = native_app_options({"samples_per_pixel_per_frame": 8})
    elif task == "ceilingpanel":
        options = dict(headless=True, renderer="RayTracedLighting", multi_gpu=False)
    else:
        options = native_app_options({"renderer": "RayTracedLighting"})
    scale = 2 if task in ("cabinetdoors", "ceilingpanel") else 1
    options.update(active_gpu=0, physics_gpu=0, width=640 * scale, height=480 * scale)
    app = SimulationApp(options)
    if task in ("glassrack", "wideshield_3arm", "undercar_4arm"):
        for _ in range(15):
            app.update()
    for index in range(start, stop):
        os.environ["AGENTIC_SINGLE_EPISODE_EXIT"] = "1" if index == stop - 1 else "0"
        out = folder / str(index)
        out.mkdir()
        if not capture(app, task, scenes[index], index, out):
            raise RuntimeError(f"{task} episode {index} failed its native demonstration criterion")
        (out / "complete.json").write_text(
            json.dumps(
                dict(task=task, index=index, accepted=False, physics_validated=False, training_ready=False)
            )
        )


if __name__ == "__main__":
    try:
        main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]))
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    # The last native scene stays live until this isolated Kit process exits.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
