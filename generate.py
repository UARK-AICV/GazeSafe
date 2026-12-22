"""Generate local GazeSafe demonstrations with Isaac Sim and export to LeRobot."""

import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
GEN = ROOT / "generation"


def main():
    tasks = json.loads((GEN / "workspaces.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=tasks)
    parser.add_argument("--episodes", type=int, default=1, help="First N training scenes, 1–1000")
    parser.add_argument("--output", type=Path, help="New dataset directory (default: generated/TASK)")
    args = parser.parse_args()
    if not 1 <= args.episodes <= 1000:
        parser.error("--episodes must be between 1 and 1000")
    output = (args.output or ROOT / "generated" / args.task).resolve()
    if output.exists():
        parser.error(f"{output} already exists. Choose a new --output directory.")
    exporter = ROOT / ".export/bin/python"
    assets = GEN / "inputs/assets"
    required = [
        exporter,
        assets / "smplx_local/models/smplx/SMPLX_NEUTRAL.npz",
        assets / "ur10_local/ur10.usd",
        assets / "ur10_local/ur10.urdf",
        assets / "robotiq_2f85_local/open_collision_spheres.json",
        assets
        / "robotiq_2f85_local/source/grippers/Robotiq_2F_85/configuration/Robotiq_2F_85_config_physics_parallel_grip.usda",
    ]
    missing = [str(path.relative_to(ROOT)) for path in required if not path.is_file()]
    if not shutil.which("ffmpeg"):
        missing.append("ffmpeg")
    for package in ["isaacsim", "smplx"] + (["curobo"] if args.task == "glassrack" else []):
        if importlib.util.find_spec(package) is None:
            missing.append(package)
    if missing:
        parser.error("Complete the setup in README.md. Missing:\n  " + "\n  ".join(missing))
    subprocess.run(
        [str(exporter), str(GEN / "export.py"), sys.executable, args.task, str(args.episodes), str(output)],
        check=True,
    )


if __name__ == "__main__":
    main()
