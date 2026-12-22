# GazeSafe

**A Multi-Arm Simulation Benchmark for Gaze-Guided Heavy-Load Assistance**

[Project page](https://uark-aicv.github.io/GazeSafe/) · [Download demonstrations](#demonstrations) · [Generate locally](#generate-locally)

## Demonstrations

Each workspace has **1,000 training demonstrations** in LeRobot v3.0. The seven downloads total 7,000 episodes, 922,000 steps and 25.6 hours. To use the recordings, you only need LeRobot and FFmpeg.

| Download | Generator task | Arms | Cameras | Steps |
|---|---|---:|---:|---:|
| [Cabinet Doors](https://huggingface.co/datasets/phamtrongthang/GazeSafe-cabinetdoors) | `cabinetdoors` | 2 | 4 | 140,000 |
| [Ceiling Panel](https://huggingface.co/datasets/phamtrongthang/GazeSafe-ceilingpanel) | `ceilingpanel` | 2 | 4 | 95,000 |
| [Under-Car 1-Pin](https://huggingface.co/datasets/phamtrongthang/GazeSafe-undercar-1pin) | `undercar_1pin` | 2 | 4 | 95,000 |
| [Glass Rack](https://huggingface.co/datasets/phamtrongthang/GazeSafe-glassrack) | `glassrack` | 2 | 4 | 200,000 |
| [Under-Car Multi-Bolt](https://huggingface.co/datasets/phamtrongthang/GazeSafe-undercar-multibolt) | `undercar_multibolt` | 2 | 4 | 140,000 |
| [Wide Shield (3-Arm)](https://huggingface.co/datasets/phamtrongthang/GazeSafe-wideshield-3arm) | `wideshield_3arm` | 3 | 5 | 130,000 |
| [Under-Car (4-Arm)](https://huggingface.co/datasets/phamtrongthang/GazeSafe-undercar-4arm) | `undercar_4arm` | 4 | 6 | 122,000 |

In a Python 3.12 environment, run `pip install 'lerobot[dataset]==0.7.1'`. To read one episode, use the following example.

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset

ds = LeRobotDataset("phamtrongthang/GazeSafe-cabinetdoors", episodes=[0], video_backend="pyav")
print(ds[0]["observation.state"], ds[0]["action"])
```

Remove `episodes=[0]` to load the entire workspace. Every 10 Hz step contains 320 × 240 RGB views from the room, the human gaze camera and each robot wrist. Each arm contributes six joint angles and a finger angle to the state. Actions contain six joint targets in radians and a gripper command (+1 open, −1 close).

For **no-gaze** input, omit `observation.images.human_gaze` and use the `without_gaze` instruction in `meta/prompts.json` for the frame’s `task_index`. The robot trajectories stay the same.

## Generate locally

Use Linux, an RTX GPU compatible with [Isaac Sim 5.1](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html), FFmpeg, Git LFS and [uv](https://docs.astral.sh/uv/). Clone this repository and run the commands from its root.

1. Download the neutral [SMPL-X](https://smpl-x.is.tue.mpg.de/) model under its terms. Place it at `generation/inputs/assets/smplx_local/models/smplx/SMPLX_NEUTRAL.npz`.
2. Run `bash generation/setup.sh`. It creates isolated simulation and export environments, downloads the [UR10](https://github.com/UniversalRobots/Universal_Robots_ROS2_Description) and [Robotiq 2F-85](https://github.com/robotiq/isaacsim_assets) assets from their vendors, and builds local robot files. Review NVIDIA’s license when prompted.
3. For **Glass Rack only**, install [cuRobo](https://github.com/NVlabs/curobo) with `uv pip install --python .venv/bin/python 'numpy==1.26.0' 'git+https://github.com/NVlabs/curobo.git@v0.9.0'`.

```bash
source .venv/bin/activate
python generate.py --task cabinetdoors --episodes 1000
```

Omit `--episodes` to generate one episode. Each run uses the first 1–1,000 training scenes in the selected workspace and writes a LeRobot dataset to `generated/<task>`. Use `--output` to choose a new directory. If simulation stops, repeat the command to resume from the last completed batch.

## Scope

The generator uses scripted human and gaze motion, including prepared CoDA motion sequences for Cabinet Doors and Glass Rack. Robot planning, contact and rendering run locally. Results can vary across GPUs, drivers and planner versions. Glass Rack omits an optional background bottle unless the original scene asset is present. Use the downloads for the exact recorded pixels and trajectories.

The last 800 Cabinet Doors demonstrations passed native task and support checks. Missing dependencies prevented an additional safety summary from running on those episodes. These simulated demonstrations do not establish safety on physical robots.

The [MIT license](LICENSE) covers GazeSafe source code. The demonstrations, motion data and third-party assets are outside that license. Model files and third-party weights are excluded.
