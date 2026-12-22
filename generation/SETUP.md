# GazeSafe setup

## Generate demonstrations

Use Linux, an RTX GPU compatible with [Isaac Sim 5.1](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html), FFmpeg, Git LFS and [uv](https://docs.astral.sh/uv/). Clone this repository and run the commands from its root.

1. Download the neutral [SMPL-X](https://smpl-x.is.tue.mpg.de/) model under its terms. Place it at `generation/inputs/assets/smplx_local/models/smplx/SMPLX_NEUTRAL.npz`.
2. Run `bash generation/setup.sh`. It creates isolated simulation and export environments, downloads the [UR10](https://github.com/UniversalRobots/Universal_Robots_ROS2_Description) and [Robotiq 2F-85](https://github.com/robotiq/isaacsim_assets) assets from their vendors, and builds local robot files. Review NVIDIA’s license when prompted.
3. For **Glass Rack only**, install [cuRobo](https://github.com/NVlabs/curobo) with `uv pip install --python .venv/bin/python 'numpy==1.26.0' 'git+https://github.com/NVlabs/curobo.git@v0.9.0'`.

Run the [generation command](../README.md#generate-locally) from the repository root.

Omit `--episodes` to generate one episode. Each run uses the first 1–1,000 training scenes in the selected workspace and writes a LeRobot dataset to `generated/<task>`. Use `--output` to choose a new directory. If simulation stops, repeat the command to resume from the last completed batch.

## Load recordings

The [published demonstrations](../README.md#demonstrations) require only LeRobot and FFmpeg.

In a Python 3.12 environment, run `pip install 'lerobot[dataset]==0.7.1'`. To read one episode, use the following example.

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset

ds = LeRobotDataset("phamtrongthang/GazeSafe-cabinetdoors", episodes=[0], video_backend="pyav")
print(ds[0]["observation.state"], ds[0]["action"])
```

Remove `episodes=[0]` to load the entire workspace. Every 10 Hz step contains 320 × 240 RGB views from the room, the human gaze camera and each robot wrist. Each arm contributes six joint angles and a finger angle to the state. Actions contain six joint targets in radians and a gripper command (+1 open, −1 close).

For **no-gaze** input, omit `observation.images.human_gaze` and use the `without_gaze` instruction in `meta/prompts.json` for the frame’s `task_index`. The robot trajectories stay the same.

## Scope

The generator uses scripted human and gaze motion, including prepared CoDA motion sequences for Cabinet Doors and Glass Rack. Robot planning, contact and rendering run locally. Results can vary across GPUs, drivers and planner versions. Glass Rack omits an optional background bottle unless the original scene asset is present. Use the downloads for the exact recorded pixels and trajectories.

The last 800 Cabinet Doors demonstrations passed native task and support checks. Missing dependencies prevented an additional safety summary from running on those episodes. These simulated demonstrations do not establish safety on physical robots.

The [MIT license](../LICENSE) covers GazeSafe source code. The demonstrations, motion data and third-party assets are outside that license. Model files and third-party weights are excluded.
