"""Convert synchronized native captures to LeRobot v3.0 at 10 Hz."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import av
import cv2
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

HERE = Path(__file__).resolve().parent
TASKS = json.loads((HERE / "workspaces.json").read_text())
UNDERCAR = {"undercar_1pin", "undercar_multibolt"}


def rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def read_episode(task, folder):
    """Read native joint positions and command targets, with one gripper sign per arm."""
    spec = TASKS[task]
    if task == "cabinetdoors":
        obs = rows(folder / "dualarm_observations.jsonl")
        cmd = rows(folder / "dualarm_actions.jsonl")
        arms = ("arm_a", "arm_b")
        state = [sum((list(r["states_by_arm"][a][:7]) for a in arms), []) for r in obs]
        action = []
        for r in cmd:
            target = []
            for a in arms:
                target.extend(r[a + "_cmd"][:6])
                target.append(-1.0 if r[a + "_grip"] < 0 else 1.0)
            action.append(target)
    else:
        records = rows(folder / ("observations_10hz.jsonl" if task in UNDERCAR else "obs_act_10hz.jsonl"))
        state = [r.get("observation.state", r.get("state_14d", r.get("state"))) for r in records]
        action = [r.get("action", r.get("action_14d")) for r in records]
    state = np.asarray(state, dtype=np.float32)
    action = np.asarray(action, dtype=np.float32)
    count = spec["frames"] // 1000
    for values in (state, action):
        if (
            values.ndim != 2
            or values.shape[1] != spec["arms"] * 7
            or not count <= len(values) <= count + 2
            or not np.isfinite(values).all()
        ):
            raise ValueError(f"Invalid joint records in {folder}: {values.shape}")
    if not np.isin(action[:, 6::7], [-1.0, 1.0]).all():
        raise ValueError(f"Unexpected gripper sign in {folder}")
    prefix = "stage2_" if task in UNDERCAR or task == "cabinetdoors" else "clean_"
    images = {}
    for key in spec["cameras"]:
        path = folder / (prefix + key.split(".")[-1] + ".mp4")
        with av.open(str(path)) as video:
            video.streams.video[0].thread_count = 1
            frames = [
                cv2.resize(f.to_ndarray(format="rgb24"), (320, 240), interpolation=cv2.INTER_AREA)
                for f in video.decode(video=0)
            ]
        if not count <= len(frames) <= count + 2:
            raise ValueError(f"{path} contains {len(frames)} frames, expected {count}")
        if any(frames[i].std() < 1 for i in (0, len(frames) // 2, -1)):
            raise ValueError(f"Blank frame in {path}")
        images[key] = frames
    return state[:count], action[:count], images


def create_dataset(task, destination):
    spec = TASKS[task]
    features = {k: dict(v, shape=tuple(v["shape"])) for k, v in spec["features"].items()}
    for key in spec["cameras"]:
        features[key] = dict(dtype="video", shape=(240, 320, 3), names=["height", "width", "channel"])
    return LeRobotDataset.create(
        repo_id=f"local/{task}",
        root=destination,
        fps=10,
        robot_type=spec["robot"],
        features=features,
        video_backend="pyav",
        encoder_threads=1,
    )


def add_episode(dataset, task, index, folder):
    spec = TASKS[task]
    prompt_ids = [pid for pid, length in spec["task_ranges"] for _ in range(length)]
    prompt = spec["prompts"][prompt_ids[index]]["with_gaze"]
    state, action, images = read_episode(task, folder)
    for i in range(len(state)):
        dataset.add_frame(
            {
                "task": prompt,
                "observation.state": state[i],
                "action": action[i],
                **{key: frames[i] for key, frames in images.items()},
            }
        )
    dataset.save_episode()


def finish(dataset, task, destination):
    dataset.finalize()
    prompts = TASKS[task]["prompts"][: dataset.meta.total_tasks]
    (destination / "meta/prompts.json").write_text(json.dumps(prompts, indent=2, ensure_ascii=False) + "\n")


def generate(python, task, count, destination):
    # Finalize each batch, so a failed simulation does not erase completed batches.
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    partial = destination.with_name(f".{destination.name}.{task}.partial")
    start = 0
    if partial.exists():
        marker = partial / "meta/prompts.json"
        if not marker.is_file():
            raise RuntimeError(f"Unfinished export in {partial}. Choose a different --output.")
        info = json.loads((partial / "meta/info.json").read_text())
        start = info["total_episodes"]
        if not 0 < start <= count or info["robot_type"] != TASKS[task]["robot"]:
            raise ValueError(f"Incompatible partial dataset in {partial}")
        print(f"Continuing {task} at episode {start}", flush=True)
    for first in range(start, count, 8):
        stop = min(first + 8, count)
        with TemporaryDirectory(dir=destination.parent) as capture:
            subprocess.run(
                [python, str(HERE / "simulate.py"), task, str(first), str(stop), capture],
                cwd=HERE,
                check=True,
            )
            if first == 0:
                dataset = create_dataset(task, partial)
            else:
                dataset = LeRobotDataset.resume(
                    repo_id=f"local/{task}", root=partial, video_backend="pyav", encoder_threads=1
                )
                (partial / "meta/prompts.json").unlink()
            for index in range(first, stop):
                episode = Path(capture) / str(index)
                result = json.loads((episode / "complete.json").read_text())
                if result["task"] != task or result["index"] != index:
                    raise ValueError(f"Unexpected native result at episode {index}")
                add_episode(dataset, task, index, episode)
                print(f"{task} {index + 1}/{count}", flush=True)
            finish(dataset, task, partial)
    if destination.exists():
        raise FileExistsError(destination)
    partial.rename(destination)
    print(f"Saved {destination}")


if __name__ == "__main__":
    cv2.setNumThreads(1)
    generate(sys.argv[1], sys.argv[2], int(sys.argv[3]), Path(sys.argv[4]))
