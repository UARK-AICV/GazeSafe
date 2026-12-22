#!/usr/bin/env bash
# Run from a checkout after downloading the neutral SMPL-X file.
set -euo pipefail
cd "$(dirname "$0")/.."
for tool in git git-lfs ffmpeg uv; do
    command -v "$tool" >/dev/null || { echo "Install $tool first." >&2; exit 1; }
done
assets=generation/inputs/assets
model="$assets/smplx_local/models/smplx/SMPLX_NEUTRAL.npz"
if [[ ! -s "$model" ]]; then
    echo "Get SMPL-X from https://smpl-x.is.tue.mpg.de/ and place the neutral file at $model" >&2
    exit 1
fi
if [[ ! -x .venv/bin/python ]]; then uv venv --python 3.11 .venv; fi
if [[ ! -x .export/bin/python ]]; then uv venv --python 3.12 .export; fi

# Kit uses NumPy 1.x. Keep the video exporter and its CPU-only PyTorch separate.
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cu126 torch==2.7.0 torchvision==0.22.0
uv pip install --python .venv/bin/python --extra-index-url https://pypi.nvidia.com \
    'isaacsim[all,extscache]==5.1.0.0' numpy==1.26.0 scipy==1.15.3 smplx==0.1.28 \
    trimesh==4.5.1 xacro==2.1.1 opencv-python-headless==4.11.0.86 pillow h5py pyyaml
uv pip install --python .export/bin/python --torch-backend cpu 'lerobot[dataset]==0.7.1' opencv-python-headless

ur="$assets/ur10_local/ur_description"
gripper="$assets/robotiq_2f85_local/source"
if [[ ! -d "$ur" ]]; then
    git clone --depth 1 --branch 4.3.1 https://github.com/UniversalRobots/Universal_Robots_ROS2_Description.git "$ur"
fi
if [[ ! -d "$gripper" ]]; then
    GIT_LFS_SKIP_SMUDGE=1 git clone --filter=blob:none --no-checkout https://github.com/robotiq/isaacsim_assets.git "$gripper"
    git -C "$gripper" sparse-checkout set grippers/Robotiq_2F_85
    GIT_LFS_SKIP_SMUDGE=1 git -C "$gripper" checkout --detach 9545ede95c1487fc5eb64530106bdafeffaef3b1
fi
git -C "$gripper" lfs pull --include="grippers/Robotiq_2F_85/**"
.venv/bin/python generation/prepare.py
