import numpy as np

def author_measured_rigid_visuals(stage,body_paths,root_path='/World/MeasuredRigidVisuals'):
    """Copy rigid appearance for measured-pose recording, with no physics.

    World metre/Z-up source roots; returns name->visual paths. Preserve shape
    locals/materials, strip physics only from the copies and hide the original
    appearance without changing its colliders or native control. Required for
    kinematic tensor poses that do not update the rendered USD transform.
    Call once before native initialization; sync from measured poses per frame.
    """
    from pxr import Usd,UsdGeom,UsdPhysics,Sdf,Gf
    if stage.GetPrimAtPath(root_path):raise ValueError('Measured visual root already exists')
    flat=stage.Flatten();UsdGeom.Xform.Define(stage,root_path);paths={}
    for name,source in body_paths.items():
        original=stage.GetPrimAtPath(source)
        if not original:raise ValueError('Missing measured visual source: '+source)
        initial=UsdGeom.Xformable(original).ComputeLocalToWorldTransform(0)
        destination=root_path+'/'+name
        Sdf.CopySpec(flat,source,stage.GetRootLayer(),destination)
        visual=stage.GetPrimAtPath(destination)
        for child in Usd.PrimRange(visual):
            if child.IsA(UsdPhysics.Joint):child.SetActive(False)
            child.SetMetadata('apiSchemas',Sdf.TokenListOp.CreateExplicit([
                api for api in child.GetAppliedSchemas() if not api.startswith(('Physics','Physx'))]))
            for prop in list(child.GetProperties()):
                if prop.GetName().startswith(('physics:','physx')):child.RemoveProperty(prop.GetName())
        xf=UsdGeom.Xformable(visual);xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(initial.ExtractTranslation())
        q=initial.ExtractRotationQuat();xf.AddOrientOp().Set(Gf.Quatf(float(q.GetReal()),Gf.Vec3f(*q.GetImaginary())))
        xf.SetResetXformStack(True)
        UsdGeom.Imageable(visual).MakeVisible()
        UsdGeom.Imageable(original).MakeInvisible()
        paths[name]=destination
    return paths


def sync_measured_rigid_visuals(stage,visual_paths,poses_wxyz):
    """Update render-only roots from measured world metre XYZ+WXYZ poses.

    Returns the actual rendered transforms for camera-frame provenance. No
    PhysX object, joint, contact or release state is read or modified here.
    """
    from pxr import UsdGeom,Gf
    rendered={}
    for name,path in visual_paths.items():
        p=np.asarray(poses_wxyz[name],dtype=float);q=p[3:]/np.linalg.norm(p[3:])
        prim=stage.GetPrimAtPath(path)
        prim.GetAttribute('xformOp:translate').Set(Gf.Vec3d(*p[:3]))
        prim.GetAttribute('xformOp:orient').Set(Gf.Quatf(float(q[0]),Gf.Vec3f(*q[1:])))
        matrix=UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)
        rotation=matrix.ExtractRotationQuat()
        rendered[name]=[*matrix.ExtractTranslation(),float(rotation.GetReal()),*rotation.GetImaginary()]
    return rendered
