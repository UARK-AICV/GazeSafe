"""Build local robot assets. Run after obtaining the upstream descriptions."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PREFIX = "grippers/Robotiq_2F_85/"
DEST = ROOT / "inputs/assets/robotiq_2f85_local"


def import_ur10():
    import xacro

    source = ROOT / "inputs/assets/ur10_local/ur_description"
    import xacro.substitution_args

    def find_package(name):
        if name != "ur_description":
            raise ValueError("Unexpected ROS package: " + name)
        return str(source)

    xacro.substitution_args._eval_find = find_package
    expanded = ROOT / "inputs/assets/ur10_local/expanded"
    if not expanded.exists():
        shutil.copytree(source / "urdf", expanded)
        for p in expanded.rglob("*.xacro"):
            p.write_text(
                p.read_text()
                .replace("$(find ur_description)/urdf", str(expanded))
                .replace("$(find ur_description)", str(source))
            )
    urdf = ROOT / "inputs/assets/ur10_local/ur10.urdf"
    text = xacro.process_file(
        str(expanded / "ur.urdf.xacro"),
        mappings={
            "name": "ur10",
            "ur_type": "ur10",
            "tf_prefix": "",
            "force_abs_paths": "true",
        },
    ).toxml()
    urdf.write_text(text.replace("package://ur_description/", str(source) + "/"))
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True})
    try:
        import omni.kit.commands
        from isaacsim.core.utils.extensions import enable_extension

        enable_extension("isaacsim.asset.importer.urdf")
        ok, config = omni.kit.commands.execute("URDFCreateImportConfig")
        config.fix_base = True
        config.merge_fixed_joints = False
        config.make_default_prim = True
        config.default_drive_strength = 10000.0
        config.default_position_drive_damping = 1000.0
        destination = ROOT / "inputs/assets/ur10_local/ur10.usd"
        if destination.exists():
            raise FileExistsError(destination)
        ok, path = omni.kit.commands.execute(
            "URDFParseAndImportFile",
            urdf_path=str(urdf),
            import_config=config,
            dest_path=str(destination),
        )
        if not ok:
            raise RuntimeError("UR10 import failed")
        (destination.parent / "import.json").write_text(
            json.dumps(
                {
                    "usd": str(destination),
                    "prim": path,
                    "robot": "UR10",
                    "source": "https://github.com/UniversalRobots/Universal_Robots_ROS2_Description",
                },
                indent=2,
            )
        )
        print("IMPORTED", destination, path, flush=True)
    finally:
        app.close()


def prepare_gripper():
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True})
    try:
        from pxr import Usd, UsdGeom, Gf
        import numpy as np

        source = (
            DEST
            / "source"
            / PREFIX
            / "configuration/Robotiq_2F_85_config_physics_parallel_grip.usda"
        )
        stage = Usd.Stage.Open(str(source))
        root = stage.GetDefaultPrim()
        if not root or UsdGeom.GetStageMetersPerUnit(stage) != 1:
            raise ValueError("Expected original metre gripper")
        cache = UsdGeom.XformCache()
        inv = cache.GetLocalToWorldTransform(root).GetInverse()
        spheres = []
        meshes = []
        all_points = []
        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if not prim.IsA(UsdGeom.Mesh) or "/visuals/" not in str(prim.GetPath()):
                continue
            if UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
                continue
            matrix = cache.GetLocalToWorldTransform(prim) * inv
            points = np.array(
                [
                    matrix.Transform(Gf.Vec3d(*map(float, p)))
                    for p in UsdGeom.Mesh(prim).GetPointsAttr().Get()
                ]
            )
            if not len(points):
                continue
            lo = points.min(0)
            hi = points.max(0)
            size = hi - lo
            counts = np.maximum(1, np.ceil(size / 0.015).astype(int))
            for index in np.ndindex(*counts):
                center = lo + (np.asarray(index) + 0.5) * size / counts
                spheres.append(
                    dict(
                        center=center.tolist(),
                        radius=float(np.linalg.norm(size / counts / 2) + 0.0005),
                    )
                )
            meshes.append(
                dict(path=str(prim.GetPath()), min_m=lo.tolist(), max_m=hi.tolist())
            )
            all_points.extend(points)
        if not spheres:
            raise ValueError("No manufacturer visual geometry resolved")
        points = np.asarray(all_points)
        data = dict(
            frame="tool0",
            mount_pose_wxyz=[0, 0, 0, 1, 0, 0, 0],
            configuration="manufacturer-authored open pose",
            source_asset=str(source.relative_to(ROOT)),
            meshes=meshes,
            spheres=spheres,
            min_m=points.min(0).tolist(),
            max_m=points.max(0).tolist(),
            method="Conservative cells enclosing each original visible mesh AABB; no rendered proxy geometry",
        )
        path = DEST / "open_collision_spheres.json"
        with path.open("x") as stream:
            json.dump(data, stream, indent=2)
            stream.write("\n")
        print(
            "PREPARED",
            len(meshes),
            "meshes",
            len(spheres),
            "spheres",
            data["min_m"],
            data["max_m"],
            flush=True,
        )
    finally:
        app.close()


if __name__ == "__main__":
    # Each importer owns its own Kit process.
    if len(sys.argv) == 1:
        for target, path in (
            ("ur10", ROOT / "inputs/assets/ur10_local/ur10.usd"),
            ("gripper", DEST / "open_collision_spheres.json"),
        ):
            if not path.is_file():
                subprocess.run([sys.executable, __file__, target], check=True)
    elif sys.argv[1] == "ur10":
        import_ur10()
    elif sys.argv[1] == "gripper":
        prepare_gripper()
    else:
        raise SystemExit("Expected ur10 or gripper")
