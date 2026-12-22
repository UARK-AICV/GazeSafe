from pathlib import Path
import json

ROOT=Path(__file__).resolve().parents[2]


def gripper_source_files(fixture):
    """Resolve the local Robotiq USD and its open-pose collision coverage."""
    asset = fixture["manufacturer_asset"]
    if asset["model"] != "Robotiq 2F-85":
        raise ValueError("Unsupported gripper")
    paths = [ROOT / asset[name] for name in ("usd", "collision_spheres")]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    return paths


def gripper_collision_spheres(fixture):
    """Read conservative original open-mesh coverage in tool0 metre coordinates."""
    gripper_source_files(fixture)
    asset=fixture['manufacturer_asset'];coverage=json.loads((ROOT/asset['collision_spheres']).read_text())
    if (coverage['source_asset'] != asset['usd']
        or coverage['mount_pose_wxyz']!=[0,0,0,1,0,0,0]):
        raise ValueError('Gripper coverage does not match original mounted asset')
    return coverage['spheres']


def author_manufacturer_gripper(stage,wrist_path,tool_path,fixture):
    """Reference the stock open 2F-85 at the UR10 flange and attach its base.

    Stage is metre/Z-up. wrist_path is the native wrist_3 rigid body; tool_path
    supplies its calibrated tool0 mounting frame. Adds a manufacturer USD
    reference and wrist-to-gripper fixed joint only. Removes the standalone
    gripper articulation root as instructed by Robotiq. No shape, material,
    scale, finger pose, object attachment or drive setting is authored.
    Returns source/binding paths; native grip execution is not established.
    """
    from pxr import Usd,UsdGeom,UsdPhysics,PhysxSchema,Gf
    gripper_source_files(fixture)
    asset=fixture['manufacturer_asset']
    reference=asset.get('binding')=='reference_uwlab'
    # Native actuated bodies publish independent world transforms through
    # Fabric. Keep them outside the moving wrist's transform subtree; the
    # fixed joint, not USD parenting, owns the physical flange attachment.
    independent_bodies=bool(fixture.get('stage2_direct_panel_grip'))
    parent_path=str(stage.GetPrimAtPath(wrist_path).GetParent().GetPath()) if independent_bodies else wrist_path
    path=parent_path+'/manufacturer_gripper'
    if stage.GetPrimAtPath(path):raise ValueError('Manufacturer gripper already exists')
    root=UsdGeom.Xform.Define(stage,path)
    root.GetPrim().GetReferences().AddReference(str(ROOT/asset['usd']))
    root.GetPrim().SetCustomDataByKey('imported_gripper',True)
    wrist=UsdGeom.Xformable(stage.GetPrimAtPath(wrist_path)).ComputeLocalToWorldTransform(0)
    tool=UsdGeom.Xformable(stage.GetPrimAtPath(tool_path)).ComputeLocalToWorldTransform(0)
    relative=tool*wrist.GetInverse()
    parent_world=UsdGeom.Xformable(stage.GetPrimAtPath(parent_path)).ComputeLocalToWorldTransform(0)
    root.MakeMatrixXform().Set(tool*parent_world.GetInverse())
    for prim in Usd.PrimRange(root.GetPrim()):
        if prim.IsInstanceable():prim.SetInstanceable(False)
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    standalone=stage.GetPrimAtPath(path+'/Robotiq_2F_85/root_joint')
    if standalone:standalone.SetActive(False)
    base=path+'/'+asset.get('base_relative_path','Robotiq_2F_85/base_link')
    if not stage.GetPrimAtPath(base):raise ValueError('Manufacturer base link did not resolve')
    if reference:
        # Prepared bodies have reset transforms expressed in the original
        # wrist3 frame. Explicitly place them in this UR10 tool0 world frame.
        for prim in Usd.PrimRange(root.GetPrim()):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                xf=UsdGeom.Xformable(prim)
                local=xf.ComputeLocalToWorldTransform(0)
                xf.MakeMatrixXform().Set(local*tool);xf.SetResetXformStack(True)
        # Pinned robots.py gripper_passive overrides the asset's authored
        # damping (notably 5000 on the opposite outer knuckle).
        import math,re
        for prim in Usd.PrimRange(root.GetPrim()):
            if not re.fullmatch(r'.*_inner_finger_knuckle_joint|.*_inner_knuckle_joint|right_outer_knuckle_joint',prim.GetName()):continue
            drive=UsdPhysics.DriveAPI.Apply(prim,'angular')
            drive.CreateStiffnessAttr(0.);drive.CreateDampingAttr(0.);drive.CreateMaxForceAttr(1.)
            native=PhysxSchema.PhysxJointAPI.Apply(prim)
            native.CreateMaxJointVelocityAttr(10.*180./math.pi)
            native.CreateJointFrictionAttr(0.);native.CreateArmatureAttr(0.)
    joint=UsdPhysics.FixedJoint.Define(stage,path+'/ur10_flange_joint')
    joint.CreateBody0Rel().SetTargets([wrist_path]);joint.CreateBody1Rel().SetTargets([base])
    transform=Gf.Transform(relative);quat=transform.GetRotation().GetQuat()
    joint.CreateLocalPos0Attr().Set(Gf.Vec3f(transform.GetTranslation()))
    joint.CreateLocalRot0Attr().Set(Gf.Quatf(quat.GetReal(),Gf.Vec3f(quat.GetImaginary())))
    if reference:
        base_world=UsdGeom.Xformable(stage.GetPrimAtPath(base)).ComputeLocalToWorldTransform(0)
        anchor=Gf.Transform(tool*base_world.GetInverse());anchor_q=anchor.GetRotation().GetQuat()
        joint.CreateLocalPos1Attr().Set(Gf.Vec3f(anchor.GetTranslation()))
        joint.CreateLocalRot1Attr().Set(Gf.Quatf(anchor_q.GetReal(),Gf.Vec3f(anchor_q.GetImaginary())))
    else:
        joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0));joint.CreateLocalRot1Attr().Set(Gf.Quatf(1))
    return dict(model=asset['model'],root=path,base=base,joint=str(joint.GetPath()),
                source_asset=asset['usd'],geometry_and_materials_modified=False,
                pose='manufacturer-authored open pose',native_grasp_executed=False)
