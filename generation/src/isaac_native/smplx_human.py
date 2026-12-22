import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from scipy.optimize import least_squares

class SMPLXHuman:
    def __init__(self, model_path, position=(.2,-.30,0.)):
        import torch, smplx
        torch.set_num_threads(1)
        self.torch=torch
        self.model=smplx.SMPLX(str(model_path),ext='npz',gender='neutral',use_pca=False,
                              flat_hand_mean=True,num_betas=10,num_expression_coeffs=10)
        self.rest=self.model.J_regressor.detach().numpy() @ self.model.v_template.detach().numpy()
        self.parents=self.model.parents.detach().numpy();self.faces=self.model.faces
        self.root=Rotation.from_matrix([[-1.,0,0],[0,0,1.],[0,1.,0]])
        self.translation=np.array(position,dtype=float)
        self.translation += self.root.apply(self.rest[0])-self.rest[0]
        self.translation[2]-=np.min(self.root.apply(self.model.v_template.detach().numpy())[:,2])
        self.pose=np.zeros((55,3));self.pose[0]=self.root.as_rotvec()
        self.pose[17,2]=1.2;self.pose[19,1]=-.15
        # Forward torso lean keeps the full crank/regrip arc within arm reach.
        self.pose[3,0]=.2;self.pose[6,0]=.2;self.pose[9,0]=.15
        self.solution=np.array([0.,0.,1.,0.,-.8,0.,0.,0.,0.])
        self.initial_hand_q=None
        with np.load(model_path,allow_pickle=False) as data:
            self.hand_mean=data['hands_meanl'].reshape(15,3)
            self.right_hand_mean=data['hands_meanr'].reshape(15,3)
            self.hand_prior={side:dict(components=data['hands_components'+suffix].copy(),
                coefficients=data['hands_coeffs'+suffix].copy()) for side,suffix in [('left','l'),('right','r')]}
        weights=self.model.lbs_weights.detach().numpy(); joints=np.argmax(weights,axis=1)
        self.dominant_joint_ids=joints;self._palmar_patches={}
        self.hand_vertex_ids={side:np.flatnonzero(np.isin(joints,ids)) for side,ids in
            [('left',[20,*range(25,40)]),('right',[21,*range(40,55)])]}
        # Authored clothing colors, not a separate cloth dynamics layer.
        colors=np.tile([.57,.37,.25],(len(weights),1))
        colors[np.isin(joints,[0,1,2,4,5,7,8,10,11])]=[.09,.12,.17]
        colors[np.isin(joints,[3,6,9,12,13,14,16,17,18,19])]=[.18,.30,.38]
        self.colors=colors.astype(np.float32)
    def skeleton(self,pose):
        rotations=Rotation.from_rotvec(pose).as_matrix();world=np.zeros((55,3,3));joints=np.zeros((55,3))
        for i in range(55):
            parent=self.parents[i]
            if parent<0:world[i]=rotations[i];joints[i]=self.rest[i]
            else:world[i]=world[parent]@rotations[i];joints[i]=joints[parent]+world[parent]@(self.rest[i]-self.rest[parent])
        return joints+self.translation,world

    def torso_halfspaces(self,vertices):
        """Closed conservative torso envelope as world-metre plane equations.

        The skin hull closes neck/arm/hip boundaries. It may reject poses that
        clear a concavity; it is not a full self-intersection or anatomy test.
        """
        from scipy.spatial import ConvexHull
        dominant=self.model.lbs_weights.detach().cpu().numpy().argmax(1)
        selected=np.isin(dominant,[0,3,6,9,12,13,14])
        return ConvexHull(np.asarray(vertices)[selected]).equations
    def sample(self,wrist_pose,closed=True,motion=None,*,reuse_frozen_geometry=False):
        if motion is not None and 'smplx_pose_axis_angle' in motion:
            self.pose=np.asarray(motion['smplx_pose_axis_angle'],dtype=float)
            self.translation=np.asarray(motion['smplx_translation_world_m'],dtype=float)
            t=self.torch
            # Opt-in frozen playback only: exact inputs, same model and tensor
            # versions. Metadata below is rebuilt for the current clock/wrist.
            key=None
            if reuse_frozen_geometry:
                tensors=(*self.model.parameters(),*self.model.buffers())
                key=(id(self.model),self.pose.tobytes(),self.translation.tobytes(),
                    tuple((id(value),value._version) for value in tensors))
            cached=getattr(self,'_frozen_geometry',None)
            if key is not None and cached is not None and key==cached[0]:
                vertices,joints=cached[1].copy(),cached[2].copy()
                self.reused_skin_samples=getattr(self,'reused_skin_samples',0)+1
            else:
                with t.no_grad():
                    output=self.model(global_orient=t.tensor(self.pose[0:1],dtype=t.float32),
                        body_pose=t.tensor(self.pose[1:22].reshape(1,-1),dtype=t.float32),
                        left_hand_pose=t.tensor(self.pose[25:40].reshape(1,-1),dtype=t.float32),
                        right_hand_pose=t.tensor(self.pose[40:55].reshape(1,-1),dtype=t.float32),
                        jaw_pose=t.tensor(self.pose[22:23],dtype=t.float32),
                        leye_pose=t.tensor(self.pose[23:24],dtype=t.float32),reye_pose=t.tensor(self.pose[24:25],dtype=t.float32),
                        transl=t.tensor(self.translation[None],dtype=t.float32))
                vertices=output.vertices[0].numpy();joints=output.joints[0].numpy()
                self._frozen_geometry=(key,vertices.copy(),joints.copy()) if key is not None else None
            return vertices,dict(joints_world_m=joints[:55].tolist(),pose_axis_angle=self.pose.tolist(),
                translation_world_m=self.translation.tolist(),motion_generation=motion['motion_generation'],
                wrist_error_m=float(np.linalg.norm(joints[20]-np.array(wrist_pose[:3]))),
                finger_pose_scripted=not bool(motion.get('learned_motion',{}).get('active_clip')),
                finger_pose_source=motion.get('learned_motion',{}).get('finger_pose_source','Authored preset'),
                grasp_validated=False,motion_preset=motion,
                elbow_above_shoulder_m=float(joints[18,2]-joints[16,2]))
        target=np.asarray(wrist_pose[:3]);q=np.asarray(wrist_pose[3:]);rotation=Rotation.from_quat(q[[1,2,3,0]])
        if self.initial_hand_q is None:self.initial_hand_q=rotation
        desired=(rotation*self.initial_hand_q.inv()*self.root).as_matrix()
        if motion is not None:
            lean=float(motion['spine_lean_rad'])
            self.pose[[3,6,9],0]=lean/3.
            # Counter-rotate the relaxed arm against torso lean, keeping its
            # wrist beside the thigh instead of pointing behind the body.
            self.pose[17]=[-lean,0.,1.30];self.pose[19]=[0.,-.12,0.]
            if not getattr(self,'preset_initialized',False):
                self.solution=np.array([0.,0.,-1.25,0.,-.35,0.,0.,0.,0.])
                self.preset_initialized=True
            neutral=self.pose.copy();neutral[[3,6,9]]=0.
            neutral[16]=[0.,0.,-1.25];neutral[18]=[0.,-.35,0.];neutral[20]=0.
            neutral_rotation=self.skeleton(neutral)[1][20]
            blend=float(np.clip(motion['posture_blend'],0.,1.))
            desired=Slerp([0.,1.],Rotation.from_matrix([neutral_rotation,desired]))(blend).as_matrix()
            self.pose[40:55]=self.right_hand_mean*.45
            shoulder=self.skeleton(self.pose)[0][16]
            elbow_target=(shoulder+target)/2+np.array(motion['elbow_offset_m'])
        previous=self.solution.copy()
        def residual(x):
            pose=self.pose.copy();pose[[16,18,20]]=x.reshape(3,3)
            joints,rot=self.skeleton(pose)
            if motion is not None:
                return np.r_[(joints[20]-target)*(100 if motion['preset_id']=='standing_clamp_regrip_v2' else 60),
                             (joints[18]-elbow_target)*2.,
                             Rotation.from_matrix(desired.T@rot[20]).as_rotvec()*.25,
                             (x-previous)*.025,
                             max(0.,joints[18,2]-joints[16,2]-.060)*80. if motion['preset_id']=='standing_clamp_regrip_v2' else 0.]
            return np.r_[(joints[20]-target)*20,Rotation.from_matrix(desired.T@rot[20]).as_rotvec()*.8,(x-previous)*.015]
        result=least_squares(residual,previous,max_nfev=60 if motion is not None else 35)
        self.solution=result.x;self.pose[[16,18,20]]=result.x.reshape(3,3)
        self.pose[25:40]=self.hand_mean*(.15+1.15*float(closed))
        t=self.torch
        with t.no_grad():
            output=self.model(global_orient=t.tensor(self.pose[0:1],dtype=t.float32),
                body_pose=t.tensor(self.pose[1:22].reshape(1,-1),dtype=t.float32),
                left_hand_pose=t.tensor(self.pose[25:40].reshape(1,-1),dtype=t.float32),
                right_hand_pose=t.tensor(self.pose[40:55].reshape(1,-1),dtype=t.float32),transl=t.tensor(self.translation[None],dtype=t.float32))
        vertices=output.vertices[0].numpy();joints=output.joints[0].numpy()
        return vertices,dict(joints_world_m=joints[:55].tolist(),pose_axis_angle=self.pose.tolist(),
            wrist_error_m=float(np.linalg.norm(joints[20]-target)),finger_pose_scripted=True,grasp_validated=False,
            motion_preset=motion,elbow_above_shoulder_m=float(joints[18,2]-joints[16,2]))
    def hand_surface_distances(self, vertices, grip_boxes,active_side='right'):
        """Return measured skin/grip distances in world metres; no commands.

        Grip boxes carry world XYZ+WXYZ poses and full sizes. Distances are
        minimum vertex/solid SDF clamped at zero, not grasp-force evidence.
        Returns active-side distances by grip plus the minimum for both hands.
        """
        result={};both=float('inf')
        for name,box in grip_boxes.items():
            p=np.asarray(box['pose']);r=Rotation.from_quat(p[[4,5,6,3]])
            for side,ids in self.hand_vertex_ids.items():
                q=abs(r.inv().apply(np.asarray(vertices)[ids]-p[:3]))-np.asarray(box['dims'])/2
                sdf=np.linalg.norm(np.maximum(q,0),axis=1)+np.minimum(q.max(1),0)
                distance=max(0.,float(sdf.min()));both=min(both,distance)
                if side==active_side:result[name]=distance
        return result,both

    def author(self,stage,path='/World/SMPLXHuman',material_roughness=None):
        """Author actor mesh; optional diffuse surface preserves vertex colors.

        Roughness is a unitless visual parameter in [0,1], not skin mechanics.
        Omitting it preserves the legacy display-color rendering behavior.
        """
        from pxr import UsdGeom,Gf,UsdShade,Sdf
        self.path=path;mesh=UsdGeom.Mesh.Define(stage,path)
        mesh.CreateFaceVertexCountsAttr([3]*len(self.faces));mesh.CreateFaceVertexIndicesAttr(self.faces.reshape(-1).tolist())
        mesh.CreateSubdivisionSchemeAttr('none');mesh.CreateDoubleSidedAttr(True)
        mesh.SetNormalsInterpolation('vertex')
        mesh.CreateDisplayColorPrimvar('vertex').Set(self.colors.tolist())
        if material_roughness is not None:
            if not 0<=material_roughness<=1:raise ValueError('Invalid surface roughness')
            material=UsdShade.Material.Define(stage,path+'/Material')
            reader=UsdShade.Shader.Define(stage,path+'/Material/Color');reader.CreateIdAttr('UsdPrimvarReader_float3')
            reader.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('displayColor')
            shader=UsdShade.Shader.Define(stage,path+'/Material/Surface');shader.CreateIdAttr('UsdPreviewSurface')
            shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).ConnectToSource(reader.ConnectableAPI(),'result')
            shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(material_roughness)
            shader.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(0.)
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        self.mesh=mesh

    def palmar_patch_ids(self,side):
        """Template palmar distal skin IDs by digit, read-only except cache.

        Negative template Y is the palmar surface. Nail/back-of-finger vertices
        are excluded using mesh normals; indices remain fixed during posing.
        """
        if side not in ('left','right'):raise ValueError('Unknown hand side')
        if side not in self._palmar_patches:
            vertices=self.model.v_template.detach().cpu().numpy();tri=vertices[self.faces]
            fn=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);normals=np.zeros_like(vertices)
            for corner in range(3):np.add.at(normals,self.faces[:,corner],fn)
            normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-12)
            start=25 if side=='left' else 40
            self._palmar_patches[side]={name:np.flatnonzero((self.dominant_joint_ids==start+offset)&(normals[:,1]<-.3))
                for name,offset in [('index',2),('middle',5),('ring',11),('little',8),('thumb',14)]}
        return self._palmar_patches[side]

    @staticmethod
    def hand_posture_metrics(pose,side):
        """SMPL-X local wrist swing and finger flexion, degrees; no anatomy claim.

        Twist about local X is separated from wrist bending. Finger flexion
        uses the model's signed local Z component, with left/right sign matched.
        Input is one 55x3 axis-angle pose in radians; no actor/cache mutation.
        """
        if side not in ('left','right'):raise ValueError('Unknown hand side')
        pose=np.asarray(pose);start=25 if side=='left' else 40;wrist=20 if side=='left' else 21
        flex=np.rad2deg((-1 if side=='left' else 1)*pose[start:start+12,2]).reshape(4,3)
        bend=np.rad2deg(np.arccos(np.clip(Rotation.from_rotvec(pose[wrist]).as_matrix()[0,0],-1,1)))
        return dict(wrist_bend_deg=float(bend),minimum_finger_flexion_deg=float(flex.min()),
            minimum_mcp_flexion_deg=float(flex[:,0].min()),minimum_pip_flexion_deg=float(flex[:,1].min()),minimum_dip_flexion_deg=float(flex[:,2].min()))

    def cover_grasp_geometry(self,vertices,grip,side='right'):
        """Measured selected thumb/index/middle patch gaps and hand penetration.

        World-metre XYZ+WXYZ grip box; all vertices of each designated distal
        skin patch are tested. Minimum gap is geometric evidence only, never
        a physical force grasp. No simulation effects.
        """
        p=np.asarray(grip['pose']);r=Rotation.from_quat(p[[4,5,6,3]])
        local=r.inv().apply(np.asarray(vertices)-p[:3]);q=abs(local)-np.asarray(grip['dims'])/2
        sdf=np.linalg.norm(np.maximum(q,0),axis=1)+np.minimum(q.max(1),0)
        dominant=self.dominant_joint_ids
        if grip.get('grasp_profile')=='wrapped_pull':
            patches=self.palmar_patch_ids(side);centres={}
            for name,ids in patches.items():
                nearest=ids[np.argsort(abs(sdf[ids]-.0015))[:8]];centres[name]=local[nearest].mean(0)
            thumb=centres['thumb'][:2];opposed=(centres['index'][:2]+centres['middle'][:2])/2
            cosine=-np.dot(thumb,opposed)/max(np.linalg.norm(thumb)*np.linalg.norm(opposed),1e-12)
            ordered=np.stack([centres[n] for n in ('index','middle','ring','little')])
            return dict(patch_gaps_m={name:max(0.,float(sdf[ids].min())) for name,ids in patches.items()},
                hand_penetration_m=max(0.,float(-sdf[self.hand_vertex_ids[side]].min())),
                thumb_opposition_cosine=float(cosine),minimum_adjacent_pad_spacing_m=float(np.linalg.norm(np.diff(ordered,axis=0),axis=1).min()))
        joints=(27,30,39) if side=='left' else (42,45,54)
        return dict(patch_gaps_m={str(j):max(0.,float(sdf[dominant==j].min())) for j in joints},
            hand_penetration_m=max(0.,float(-sdf[self.hand_vertex_ids[side]].min())))

    def hand_box_clearance(self,vertices,box):
        """Minimum both-hand skin clearance to a world-metre box; read-only."""
        ids=np.r_[self.hand_vertex_ids['left'],self.hand_vertex_ids['right']]
        p=np.asarray(box['pose']);r=Rotation.from_quat(p[[4,5,6,3]])
        q=abs(r.inv().apply(np.asarray(vertices)[ids]-p[:3]))-np.asarray(box['dims'])/2
        return float((np.linalg.norm(np.maximum(q,0),axis=1)+np.minimum(q.max(1),0)).min())
    def update(self,wrist_pose,closed=True,motion=None):
        vertices,record=self.sample(wrist_pose,closed,motion=motion)
        return self.update_from_sample(vertices,record)

    def update_from_sample(self,vertices,record,*,reuse_unchanged=False):
        """Publish an already evaluated pose, retaining its exact mesh/record.

        The caller must pass the current ``sample`` result in world metres;
        no pose, skin, collision guard or animation time is recomputed here.
        Frozen playback may opt into exact vertex equality reuse on the same
        owned mesh. This skips only redundant USD points/normals publication;
        the current record and physical skin sample remain current.
        """
        self.last_vertices_world_m=vertices
        if reuse_unchanged:
            previous=getattr(self,'_published_geometry',None)
            if previous is not None and previous[0] is self.mesh and np.array_equal(previous[1],vertices):
                self.reused_mesh_publications=getattr(self,'reused_mesh_publications',0)+1
                return record
        self.mesh.GetPointsAttr().Set(vertices.tolist())
        # SMPL-X supplies a low-resolution triangle surface. Smooth vertex
        # normals preserve the articulated shape without faceted knuckles;
        # only shading changes, never the skin or collision coordinates.
        triangles=vertices[self.faces]
        face_normals=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
        normals=np.zeros_like(vertices)
        for corner in range(3):
            np.add.at(normals,self.faces[:,corner],face_normals)
        normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-12)
        self.mesh.CreateNormalsAttr().Set(normals.tolist())
        self._published_geometry=(self.mesh,vertices.copy()) if reuse_unchanged else None
        return record

    def author_fingertip_proxies(self,stage,vertices,fitted_skin=False):
        """Bind distal skin to legacy spheres or convex patches with rigid fits.

        Input vertices and output centers use world metres. Fixed radii enclose
        each initial distal patch with 2 mm allowance; subsequent playback must
        retain that coverage. This is a collision approximation, not tissue or
        grasp dynamics. Called only by the cabinet actor binding.
        """
        from pxr import UsdGeom,UsdPhysics,PhysxSchema,Gf
        dominant=self.model.lbs_weights.detach().numpy().argmax(1);specs={}
        for joint in (27,30,33,36,39):
            indices=np.flatnonzero(dominant==joint);patch=np.asarray(vertices)[indices];center=patch.mean(0)
            radius=float(np.linalg.norm(patch-center,axis=1).max()+.002)
            name=f'left_tip_{joint}';path='/World/HumanCollision/'+name
            if stage.GetPrimAtPath(path):raise ValueError('Fingertip proxy already exists: '+path)
            xf=UsdGeom.Xform.Define(stage,path);xf.AddTranslateOp().Set(Gf.Vec3d(*map(float,center)))
            UsdPhysics.RigidBodyAPI.Apply(xf.GetPrim()).CreateKinematicEnabledAttr(True);UsdPhysics.MassAPI.Apply(xf.GetPrim()).CreateMassAttr(.02)
            sphere=UsdGeom.Sphere.Define(stage,path+'/shape');sphere.CreateRadiusAttr(radius);UsdPhysics.CollisionAPI.Apply(sphere.GetPrim())
            PhysxSchema.PhysxCollisionAPI.Apply(sphere.GetPrim()).CreateContactOffsetAttr(.001);UsdGeom.Imageable(xf).MakeInvisible()
            specs[name]=dict(path=path,vertex_indices=indices.tolist(),radius_m=radius)
            if fitted_skin:
                from scipy.spatial import ConvexHull
                _,rotations=self.skeleton(self.pose)
                local=(patch-center)@rotations[joint];hull=ConvexHull(local)
                faces=hull.simplices.copy()
                normals=np.cross(local[faces[:,1]]-local[faces[:,0]],local[faces[:,2]]-local[faces[:,0]])
                reverse=(normals*hull.equations[:,:3]).sum(1)<0
                faces[reverse]=faces[reverse][:,[0,2,1]]
                stage.RemovePrim(path+'/shape')
                mesh=UsdGeom.Mesh.Define(stage,path+'/shape');mesh.CreatePointsAttr(local.tolist())
                mesh.CreateFaceVertexCountsAttr([3]*len(faces));mesh.CreateFaceVertexIndicesAttr(faces.reshape(-1).tolist());mesh.CreateSubdivisionSchemeAttr('none')
                UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
                UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('convexHull')
                PhysxSchema.PhysxCollisionAPI.Apply(mesh.GetPrim()).CreateContactOffsetAttr(.001)
                low=local.min(0);high=local.max(0)
                specs[name].update(shape='skin_convex',reference_points_m=local.tolist(),planes=hull.equations.tolist(),
                                   local_center_m=((low+high)/2).tolist(),size_m=(high-low).tolist())
                xf.AddOrientOp()
                pose=self.fingertip_proxy_poses(vertices,{name:specs[name]},self.pose)[0]
                xf.GetPrim().GetAttribute('xformOp:translate').Set(Gf.Vec3d(*pose[:3]))
                xf.GetPrim().GetAttribute('xformOp:orient').Set(Gf.Quatf(float(pose[3]),Gf.Vec3f(*pose[4:])))
        return specs

    def bind_skin_box(self, stage, path, vertices, spec):
        """Replace a loose sphere with a joint-aligned skin bounding box.

        World-metre skin is fitted once in its joint frame. The kinematic box
        follows that frame; it never sets a door or drawer pose. The original
        surface contact pad and distal finger proxies remain separate.
        """
        from pxr import UsdGeom,UsdPhysics,PhysxSchema,Gf
        joint=spec['joints'][0]
        selected=np.flatnonzero(self.model.lbs_weights.detach().numpy().argmax(1)==joint)
        positions,rotations=self.skeleton(self.pose)
        local=(np.asarray(vertices)[selected]-positions[joint])@rotations[joint]
        low=local.min(0)-.0005;high=local.max(0)+.0005
        spec.update(shape='skin_box',joint=joint,local_center_m=((low+high)/2).tolist(),
                    size_m=(high-low).tolist(),vertex_indices=selected.tolist())
        stage.RemovePrim(path+'/shape')
        box=UsdGeom.Cube.Define(stage,path+'/shape');box.CreateSizeAttr(1.)
        box.AddScaleOp().Set(Gf.Vec3d(*spec['size_m']))
        UsdPhysics.CollisionAPI.Apply(box.GetPrim())
        PhysxSchema.PhysxCollisionAPI.Apply(box.GetPrim()).CreateContactOffsetAttr(.001)
        UsdGeom.Xformable(stage.GetPrimAtPath(path)).AddOrientOp()

    def collision_proxy_poses(self, specs, pose):
        """Return XYZ+WXYZ world poses for skeletal spheres or bound palm boxes."""
        positions,rotations=self.skeleton(pose);result=[]
        for spec in specs.values():
            if spec.get('shape')=='skin_box':
                j=spec['joint'];point=positions[j]+rotations[j]@spec['local_center_m']
                quat=Rotation.from_matrix(rotations[j]).as_quat()[[3,0,1,2]]
            else:
                point=np.asarray(spec['weights'])@positions[spec['joints']];quat=[1,0,0,0]
            result.append([*point,*quat])
        return np.asarray(result)

    def fingertip_proxy_poses(self,vertices,specs,pose):
        """XYZ+WXYZ targets and skin coverage checks for distal finger proxies."""
        centers=self.fingertip_proxy_centers(vertices,specs)
        result=[]
        for (name,spec),center in zip(specs.items(),centers):
            if spec.get('shape')=='skin_convex':
                patch=np.asarray(vertices)[spec['vertex_indices']]-center
                u,_,vt=np.linalg.svd(np.asarray(spec['reference_points_m']).T@patch)
                rotation=vt.T@np.diag([1,1,np.linalg.det(vt.T@u.T)])@u.T
                local=patch@rotation;planes=np.asarray(spec['planes'])
                if (local@planes[:,:3].T+planes[:,3]).max()>.002:
                    raise ValueError('Distal finger skin exceeds its fitted convex patch by more than 2 mm')
                quat=Rotation.from_matrix(rotation).as_quat()[[3,0,1,2]]
                result.append([*center,*quat])
            else:result.append([*center,1,0,0,0])
        return np.asarray(result)

    def fingertip_proxy_centers(self,vertices,specs):
        """World-metre centers; fail if posed skin exceeds its recorded radius."""
        centers=[]
        for spec in specs.values():
            patch=np.asarray(vertices)[spec['vertex_indices']];center=patch.mean(0)
            if np.linalg.norm(patch-center,axis=1).max()>spec['radius_m']:
                raise ValueError('Fingertip collision envelope no longer covers its skin patch')
            centers.append(center)
        return np.asarray(centers)
