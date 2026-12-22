from pathlib import Path
from copy import deepcopy
import json
import os
import numpy as np
from scipy.spatial.transform import Rotation
from .planning import pose_in_base, rotation_wxyz, sphere_obb_clearances, sphere_self_clearances

ROOT = Path(__file__).resolve().parents[2]


JOINTS = ['shoulder_pan_joint','shoulder_lift_joint','elbow_joint','wrist_1_joint','wrist_2_joint','wrist_3_joint']


def _planner_interpolation_buffer_size(fixture):
    """Private dense-waypoint allocation bound, without changing sample dt.

    Optional diagnostic integer2..1000 selects CuRobo's supported preallocation
    capacity. The installed solver rejects a longer interpolated trajectory;
    this never truncates/downsamples a path or removes collision geometry.
    """
    size=fixture.get('diagnostic',{}).get('planner_interpolation_buffer_size',1000)
    if type(size) is not int or not 2<=size<=1000:
        raise ValueError('Planner dense interpolation buffer must be an integer2..1000')
    return size


_URDF_TREE_CACHE = {}


_INITIAL_FK_CACHE = {}


_FIXTURE_SPHERES_CACHE = {}


_ROBOT_CONFIG_CACHE = {}


def _parsed_urdf_joints(urdf_path):
    key = str(Path(urdf_path).resolve())
    cached = _URDF_TREE_CACHE.get(key)
    if cached is not None:
        return cached
    import xml.etree.ElementTree as ET
    spec = []
    for joint in ET.parse(key).getroot().findall('joint'):
        origin = joint.find('origin')
        base_tf = np.eye(4)
        if origin is not None:
            base_tf[:3, :3] = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
            base_tf[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
        jtype = joint.get('type')
        axis = np.fromstring(joint.find('axis').get('xyz'), sep=' ') if jtype == 'revolute' else None
        spec.append((joint.get('name'), jtype, joint.find('parent').get('link'),
                     joint.find('child').get('link'), base_tf, axis))
    _URDF_TREE_CACHE[key] = spec
    return spec


def initial_link_transforms(urdf_path, joint_positions):
    """Static URDF FK for stopped previews; return link-to-base_link matrices.

    Six radians in JOINTS order; translations in metres. No simulator writes,
    planning or contact claims. Fixed/revolute joints only; reject missing roots,
    unsupported joint types and nonfinite inputs rather than guessing a pose.
    """
    q = np.asarray(joint_positions, dtype=float)
    if q.shape != (6,) or not np.isfinite(q).all():
        raise ValueError('UR10 requires six finite joint positions')
    fk_key = (str(Path(urdf_path).resolve()), tuple(float(x) for x in q))
    cached_fk = _INITIAL_FK_CACHE.get(fk_key)
    if cached_fk is not None:
        return {name: mat.copy() for name, mat in cached_fk.items()}
    angles = dict(zip(JOINTS, q))
    pending = list(_parsed_urdf_joints(urdf_path))
    poses = {'world': np.eye(4)}
    while pending:
        progress = False
        for item in pending[:]:
            jname, jtype, parent, child, base_tf, axis = item
            if parent not in poses:
                continue
            transform = base_tf.copy()
            if jtype == 'revolute':
                transform[:3, :3] = transform[:3, :3] @ Rotation.from_rotvec(axis * angles[jname]).as_matrix()
            elif jtype != 'fixed':
                raise ValueError('Unsupported UR10 preview joint type')
            poses[child] = poses[parent] @ transform
            pending.remove(item)
            progress = True
        if not progress:
            raise ValueError('Disconnected or cyclic UR10 joint tree')
    inverse = np.linalg.inv(poses['base_link'])
    result = {name: inverse @ transform for name, transform in poses.items()}
    if len(_INITIAL_FK_CACHE) < 256:
        _INITIAL_FK_CACHE[fk_key] = {name: mat.copy() for name, mat in result.items()}
    return result


def arm_spheres(vertices,faces,length,z_center):
    """Cover each mesh slab with a sphere; clip triangles at slab boundaries.

    End spheres are centered at the actual joint axes, avoiding the excessive
    end-cap expansion of sphere chains centered beyond those axes.
    """
    centers=np.linspace(-length,0,int(np.ceil(length/.035))+1)
    result=[]
    def clip(poly,value,sign):
        output=[]
        for a,b in zip(poly,poly[1:]+poly[:1]):
            ia=sign*(a[0]-value)>=0;ib=sign*(b[0]-value)>=0
            if ia:output.append(a)
            if ia!=ib:output.append(a+(b-a)*(value-a[0])/(b[0]-a[0]))
        return output
    for i,x in enumerate(centers):
        low=(centers[i-1]+x)/2 if i else -np.inf
        high=(x+centers[i+1])/2 if i+1<len(centers) else np.inf
        points=[]
        for tri in vertices[faces]:
            if tri[:,0].max()<low or tri[:,0].min()>high:continue
            poly=list(tri)
            if np.isfinite(low):poly=clip(poly,low,1)
            if poly and np.isfinite(high):poly=clip(poly,high,-1)
            points.extend(poly)
        center=np.array([x,0,z_center]);radius=float(np.linalg.norm(np.array(points)-center,axis=1).max()+.001)
        result.append(dict(center=center.tolist(),radius=radius))
    return result


def gripper_swept_spheres(fixture):
    """Cover the original open mesh and the entire fingertip closing volume."""
    from .robot_grippers import gripper_collision_spheres
    result=gripper_collision_spheres(fixture)
    low=np.array([-.019,-.080,.040]);high=np.array([.019,.080,.150])
    counts=np.ceil((high-low)/.025).astype(int);half=(high-low)/counts/2
    for ijk in np.ndindex(*counts):
        center=low+(np.asarray(ijk)+.5)*(high-low)/counts
        result.append(dict(center=center.tolist(),radius=float(np.linalg.norm(half))))
    return result


def fixture_spheres(fixture):
    """Conservatively enclose every fixture box in tool0 metres; no side effects."""
    if fixture['frame'] != 'tool0':
        raise ValueError('UR10 planner fixture must use tool0')
    cache_key = json.dumps({k: v for k, v in fixture.items() if k != 'diagnostic'}, sort_keys=True)
    cached = _FIXTURE_SPHERES_CACHE.get(cache_key)
    if cached is not None:
        return deepcopy(cached)
    if fixture.get('manufacturer_asset'):
        if fixture['parts'] and not fixture.get('stage2_gripped_tool'):
            raise ValueError('Manufacturer gripper cannot include custom fixture boxes')
        if not fixture.get('stage2_gripped_tool'):
            from .robot_grippers import gripper_collision_spheres
            res = gripper_collision_spheres(fixture)
            _FIXTURE_SPHERES_CACHE[cache_key] = deepcopy(res)
            return res
        # Cover the full volume swept between the stock open fingertips and
        # the centreline, not only the manufacturer's open-mesh samples.
        result=gripper_swept_spheres(fixture)
    else:
        result = []
    for part in fixture['parts']:
        size = np.asarray(part['size_m'], dtype=float)
        center = np.asarray(part['position_m'], dtype=float)
        if size.shape != (3,) or center.shape != (3,) or not np.isfinite([size,center]).all() or np.any(size<=0):
            raise ValueError('Invalid robot fixture box')
        counts = np.maximum(1, np.ceil(size/.025).astype(int))
        half = size/counts/2
        rotation=rotation_wxyz(part.get('orientation_wxyz',[1.,0.,0.,0.]))
        for ijk in np.ndindex(*counts):
            point = center+rotation.apply(-size/2+(np.array(ijk)+.5)*size/counts)
            limits=fixture.get('stage2_gripped_tool')
            if limits:
                # Account for every pose still permitted by the native grip
                # guard, including rotation at the far end of a long tool.
                distance=float(np.linalg.norm(center)+np.linalg.norm(size/2))
                margin=float(limits['maximum_translation_m']+2*distance*np.sin(np.radians(limits['maximum_rotation_deg'])/2))
            else:margin=0.
            result.append(dict(center=point.tolist(),radius=float(np.linalg.norm(half)+margin)))
    _FIXTURE_SPHERES_CACHE[cache_key] = deepcopy(result)
    return result


def _planning_urdf():
    path = ROOT / "inputs/assets/ur10_local/ur10.urdf"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def robot_config(fixture):
    urdf_resolved = str(_planning_urdf())
    reference_cover = (fixture.get('diagnostic', {}).get('planner_backend') == 'reference076'
                       or os.environ.get('STAGE2_PLANNER_BACKEND') == 'reference076')
    rc_key = (urdf_resolved, bool(reference_cover),
              json.dumps({k: v for k, v in fixture.items() if k != 'diagnostic'}, sort_keys=True))
    cached_rc = _ROBOT_CONFIG_CACHE.get(rc_key)
    if cached_rc is not None:
        return deepcopy(cached_rc)
    import xml.etree.ElementTree as ET
    import trimesh
    import curobo, yaml
    config = yaml.safe_load((Path(curobo.__file__).parent/'content/configs/robot/ur10e.yml').read_text())['robot_cfg']
    config.pop('dynamics', None)  # Never use the UR10e learned dynamics for a UR10.
    kin = config['kinematics']
    kin.update(urdf_path=urdf_resolved,
               asset_root_path=str(ROOT/'inputs/assets/ur10_local'), base_link='base_link_inertia')
    spheres = {}
    reference_bounds=[]
    for link in ET.parse(kin['urdf_path']).getroot().findall('link'):
        collision = link.find('collision')
        if collision is None or link.get('name') == 'base_link_inertia':
            continue
        mesh = trimesh.load(collision.find('geometry/mesh').get('filename').removeprefix('file://'))
        origin = collision.find('origin')
        vertices = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy'),sep=' ')).apply(mesh.vertices)
        vertices += np.fromstring(origin.get('xyz'),sep=' ')
        lo, hi = vertices.min(0), vertices.max(0)
        axis = int(np.argmax(hi-lo)); count = max(1, int(np.ceil((hi-lo)[axis]/.04)))
        # Each thin AABB slab is enclosed: this covers the entire mesh volume,
        # including triangle interiors, rather than just sampled vertices.
        centers = np.tile((lo+hi)/2,(count,1))
        centers[:,axis] = lo[axis]+(np.arange(count)+.5)*(hi-lo)[axis]/count
        half = (hi-lo)/2; half[axis] /= count
        radius = float(np.linalg.norm(half)+.001)
        spheres[link.get('name')] = [dict(center=x.tolist(),radius=radius) for x in centers]
        if link.get('name') in ('shoulder_link','wrist_1_link','wrist_2_link','wrist_3_link'):
            # These short joint housings fit a single origin sphere. Axial
            # slab spheres would protrude far past their end caps.
            spheres[link.get('name')]=[dict(center=[0,0,0],radius=float(np.linalg.norm(vertices,axis=1).max()+.001))]
        elif link.get('name')=='upper_arm_link':
            spheres[link.get('name')]=arm_spheres(vertices,mesh.faces,.612,.1745)
        elif link.get('name')=='forearm_link':
            spheres[link.get('name')]=arm_spheres(vertices,mesh.faces,.5723,.049)
        if link.get('name').startswith('wrist_'):
            if reference_cover:
                reference_bounds.append(dict(link=link.get('name'),name=link.get('name')+'_collision_mesh',
                    low=lo.tolist(),high=hi.tolist(),spacing=.025 if link.get('name')=='wrist_3_link' else .04,margin=.001))
                spheres[link.get('name')]=[]
            else:
                transformed=trimesh.Trimesh(vertices=vertices,faces=mesh.faces,process=False)
                grid=transformed.voxelized(.02).fill()
                spheres[link.get('name')]=[dict(center=x.tolist(),radius=float(np.sqrt(3)*.01+.001)) for x in grid.points]
    if reference_cover:
        from .reference_collision_cover import tool_bounds,tile_cover
        spheres,cover=tile_cover(spheres,reference_bounds+tool_bounds(fixture),fixture=fixture)
        config['_stage2_collision_cover']=cover
    else:
        tool_spheres=fixture_spheres(fixture)
        if tool_spheres:
            spheres['tool0']=tool_spheres
    kin.update(collision_spheres=spheres, collision_link_names=list(spheres), mesh_link_names=list(spheres),
               self_collision_buffer={k:0. for k in spheres},
               self_collision_ignore={'shoulder_link':['upper_arm_link'],
                 'upper_arm_link':['forearm_link'], 'forearm_link':['wrist_1_link','wrist_2_link','wrist_3_link'],
                 'wrist_1_link':['wrist_2_link','wrist_3_link'],
                 'wrist_2_link':['wrist_3_link','tool0'], 'wrist_3_link':['tool0']})
    kin['self_collision_ignore']={link:[other for other in ignored if other in spheres]
                                  for link,ignored in kin['self_collision_ignore'].items() if link in spheres}
    kin['cspace']['max_acceleration']=3.
    kin['cspace']['max_jerk']=60.
    _ROBOT_CONFIG_CACHE[rc_key] = deepcopy(config)
    return config


def exact_wrist_clearance():
    """FCL mesh guards replace enclosing spheres for forearm/wrist2 and 3.

    The wrist housings' enclosing spheres overlap the forearm at otherwise
    separated surfaces. Both exact mesh pairs retain the same 1 mm path guard;
    adjacent wrist2/wrist3 is not treated as a separated link pair.
    """
    return _exact_mesh_pair_clearance((('forearm_link','wrist_2_link'),('forearm_link','wrist_3_link')))


def exact_upper_arm_wrist2_clearance():
    """Additional exact CAD guard for the upper-arm/wrist2 sphere pair."""
    return _exact_mesh_pair_clearance((('upper_arm_link','wrist_2_link'),))


def exact_upper_arm_wrist3_clearance():
    """Additional exact CAD guard for the upper-arm/wrist3 sphere pair."""
    return _exact_mesh_pair_clearance((('upper_arm_link','wrist_3_link'),))


def _exact_mesh_pair_clearance(pairs):
    """Construct CPU FCL distance evaluation for explicit URDF mesh pairs."""
    import xml.etree.ElementTree as ET
    import trimesh
    root=ET.parse(_planning_urdf()).getroot()
    meshes={}
    for name in dict.fromkeys(name for pair in pairs for name in pair):
        link=next(l for l in root.findall('link') if l.get('name')==name)
        c=link.find('collision');o=c.find('origin')
        mesh=trimesh.load(c.find('geometry/mesh').get('filename').removeprefix('file://'))
        mesh.vertices=Rotation.from_euler('xyz',np.fromstring(o.get('rpy'),sep=' ')).apply(mesh.vertices)+np.fromstring(o.get('xyz'),sep=' ')
        meshes[name]=mesh
    managers={}
    for pair in pairs:
        manager=trimesh.collision.CollisionManager()
        for name in pair:manager.add_object(name,meshes[name])
        managers[pair]=manager
    joints=[]
    for j in root.findall('joint'):
        origin=j.find('origin');matrix=np.eye(4)
        matrix[:3,:3]=Rotation.from_euler('xyz',np.fromstring(origin.get('rpy'),sep=' ')).as_matrix()
        matrix[:3,3]=np.fromstring(origin.get('xyz'),sep=' ')
        axis=j.find('axis')
        joints.append((j.get('name'),j.find('parent').get('link'),j.find('child').get('link'),matrix,
                       np.fromstring(axis.get('xyz'),sep=' ') if axis is not None else None))
    def distance(q):
        poses={'base_link_inertia':np.eye(4)};values=dict(zip(JOINTS,q))
        for name,parent,child,origin,axis in joints:
            if parent not in poses:continue
            motion=np.eye(4)
            if axis is not None:motion[:3,:3]=Rotation.from_rotvec(axis*values.get(name,0)).as_matrix()
            poses[child]=poses[parent]@origin@motion
        clearance=float('inf')
        for pair,manager in managers.items():
            for name in pair:manager.set_transform(name,poses[name])
            if manager.in_collision_internal():return -1.
            clearance=min(clearance,float(manager.min_distance_internal()))
        return clearance
    return distance


def validate(planner, path, boxes, *, joint_state_class=None, min_world_clearance_m=.001):
    """Retain every dense joint sample and the existing1mm collision guards.

    Joint radians and metre spheres/OBBs share the planner's base frame.
    A KD tree culls only provably distant world pairs: an OBB lies inside
    its half-diagonal sphere, so a robot-sphere centre farther than that
    radius plus the largest robot radius plus30mm cannot have clearance
    below30mm. Every candidate receives the original exact sphere/OBB SDF.
    Positive world clearance is capped at30mm in the report; all possible
    threshold violations, self pairs and triangle-mesh checks remain exact
    at every original dense sample. No simulation or motion side effects.
    """
    import torch
    from scipy.spatial import cKDTree
    if joint_state_class is None:
        from curobo.types import JointState
    else:
        JointState=joint_state_class
    samples=[path[0]]
    for a,b in zip(path[:-1],path[1:]):
        n=max(1,int(np.ceil(np.abs(b-a).max()/.015)))
        samples.extend(a+(b-a)*u/n for u in range(1,n+1))
    cfg=planner.kinematics.get_self_collision_config()
    pairs=cfg.collision_pairs.cpu().numpy();padding=cfg.sphere_padding.cpu().numpy()
    world_min=self_min=mesh_min=upper_arm_wrist2_min=upper_arm_wrist3_min=float('inf')
    mesh_distance=exact_wrist_clearance()
    upper_arm_wrist2_distance=exact_upper_arm_wrist2_clearance()
    upper_arm_wrist3_distance=exact_upper_arm_wrist3_clearance()
    world_cap=.03;box_items=list(boxes.items())
    box_centres=np.asarray([box['pose'][:3] for _,box in box_items],dtype=float).reshape(-1,3)
    box_radii=np.asarray([np.linalg.norm(box['dims'])/2 for _,box in box_items])+world_cap
    world_pairs=evaluated_pairs=0
    first_self_clearance=None;worst_self_sample=None;worst_self_q=None
    def sphere_batches():
        # Follow the reference collector's trajectory-batched GPU kinematics.
        # Keep every original dense sample and each independent exact guard;
        # only the CUDA launch/host-copy granularity changes. Bound transient
        # allocation so long paths cannot consume another worker's VRAM.
        for offset in range(0,len(samples),128):
            positions=np.asarray(samples[offset:offset+128])
            state=JointState.from_position(torch.tensor(positions,device='cuda',dtype=torch.float32),joint_names=JOINTS)
            spheres=planner.compute_kinematics(state).robot_spheres.detach().cpu().numpy()
            spheres=spheres.reshape(len(positions),-1,4)
            if not np.isfinite(spheres).all():
                raise RuntimeError('Nonfinite batched collision spheres')
            for local,q in enumerate(positions):
                yield offset+local,q,spheres[local]
    for sample_index,q,s in sphere_batches():
        active=s[s[:,3]>=0]
        tree=cKDTree(active[:,:3])
        candidates=tree.query_ball_point(box_centres,box_radii+float(active[:,3].max())+1e-9)
        world_min=min(world_min,world_cap)
        world_pairs+=len(active)*len(box_items)
        for (_,box),indices in zip(box_items,candidates):
            if indices:
                evaluated_pairs+=len(indices)
                world_min=min(world_min,float(sphere_obb_clearances(active[indices],box).min()))
        current_self=float(sphere_self_clearances(s,pairs,padding).min())
        if first_self_clearance is None:first_self_clearance=current_self
        if current_self<self_min:
            self_min=current_self;worst_self_sample=sample_index;worst_self_q=np.asarray(q).tolist()
        mesh_min=min(mesh_min,mesh_distance(q))
        upper_arm_wrist2_min=min(upper_arm_wrist2_min,upper_arm_wrist2_distance(q))
        upper_arm_wrist3_min=min(upper_arm_wrist3_min,upper_arm_wrist3_distance(q))
        if sample_index%100==0:
            print('UR10_DENSE_PROGRESS='+json.dumps(dict(sample=sample_index,total=len(samples),world_obstacles=len(box_items),
                world_sphere_pairs=world_pairs,exact_world_sphere_pairs=evaluated_pairs)),flush=True)
    report=dict(valid=bool(world_min>=float(min_world_clearance_m) and self_min>=.001 and mesh_min>=.001 and upper_arm_wrist2_min>=.001 and upper_arm_wrist3_min>=.001),dense_samples=len(samples),
                world_min_clearance_m=world_min,self_min_clearance_m=self_min,
                first_sample_self_clearance_m=first_self_clearance,
                worst_self_sample_index=worst_self_sample,worst_self_sample_q_rad=worst_self_q,
                forearm_wrist2_triangle_mesh_clearance_m=mesh_min,
                forearm_wrist_pairs=['wrist_2_link','wrist_3_link'],
                forearm_wrist_triangle_mesh_clearance_m=mesh_min,
                forearm_wrist2_method='FCL forearm/wrist2 and forearm/wrist3 triangle meshes at every dense joint sample; replaces their enclosing spheres',
                upper_arm_wrist2_triangle_mesh_clearance_m=upper_arm_wrist2_min,
                upper_arm_wrist2_clear=bool(upper_arm_wrist2_min>=.001),
                upper_arm_wrist2_method='FCL upper-arm/wrist2 triangle meshes at every dense joint sample; additional to their enclosing sphere pair',
                upper_arm_wrist3_triangle_mesh_clearance_m=upper_arm_wrist3_min,
                upper_arm_wrist3_clear=bool(upper_arm_wrist3_min>=.001),
                upper_arm_wrist3_method='FCL upper-arm/wrist3 triangle meshes at every dense joint sample; additional to their enclosing sphere pair',
                world_positive_clearance_cap_m=world_cap,world_sphere_pairs=world_pairs,exact_world_sphere_pairs=evaluated_pairs,
                world_broadphase='KD tree of robot-sphere centres; enclosing OBB half-diagonal plus largest robot radius plus30mm. Only provably far positive distances are capped.',
                kinematics_batch_size=128,
                method='batched GPU kinematics; independent numpy sphere/OBB with conservative far-pair culling and eligible self-pair check',
                continuous_collision_certificate=False)
    if not report['valid']:
        raise RuntimeError('UR10 dense collision check: '+json.dumps(report))
    return report


def _repair_failed_ik_seeds(planner, joint_limit_clip=None):
    """Repair seed copying and equivalent UR10 winding for one planner.

    Its MotionPlanner uses chained boolean indexing to fill failed IK seeds;
    that writes into a copy. PRM then rejects the whole mixed-validity batch.
    Copy an already successful seed with direct indexing, retaining the success
    mask and every graph/trajectory collision check. Choose equivalent pan and
    wrist/shoulder angles nearest the current state within active URDF/planner
    limits; the elbow branch remains untouched. No package files change.
    """
    import xml.etree.ElementTree as ET
    import torch
    urdf=ET.parse(ROOT/'inputs/assets/ur10_local/ur10.urdf').getroot()
    winding_limits={}
    clips=np.zeros(6) if joint_limit_clip is None else np.broadcast_to(joint_limit_clip,(6,))
    for name in ('shoulder_pan_joint','shoulder_lift_joint','wrist_1_joint','wrist_2_joint','wrist_3_joint'):
        limit=urdf.find("joint[@name='"+name+"']/limit")
        index=JOINTS.index(name)
        winding_limits[index]=(float(limit.get('lower'))+clips[index],float(limit.get('upper'))-clips[index])
    solve=planner.ik_solver.solve_pose
    def solve_pose(*args,**kwargs):
        seed=getattr(planner,'_scene_goal_ik_seed',None)
        if seed is not None and kwargs.get('seed_config') is None:
            kwargs['seed_config']=torch.tensor(seed,device='cuda',dtype=torch.float32).reshape(1,1,6)
        result=solve(*args,**kwargs)
        planner._last_scene_ik_result=result
        if result.success is not None and bool(result.success.any()) and not bool(result.success.all()):
            result.solution[~result.success]=result.solution[result.success][0].clone()
        current=kwargs.get('current_state',args[1] if len(args)>1 else None)
        if current is not None and result.solution is not None:
            reference=current.position
            while reference.ndim<result.solution.ndim:
                reference=reference.unsqueeze(-2)
            turn=2*np.pi
            for index,(lower,upper) in winding_limits.items():
                angle=result.solution[...,index]
                low=torch.ceil((lower-angle)/turn);high=torch.floor((upper-angle)/turn)
                nearest=torch.round((reference[...,index]-angle)/turn)
                nearest=torch.maximum(low,torch.minimum(high,nearest))
                result.solution[...,index]=torch.where(low<=high,angle+turn*nearest,angle)
        return result
    planner.ik_solver.solve_pose=solve_pose


def _closest_self_pair(planner,spheres,self_cfg):
    """Describe the existing failure's minimum eligible sphere pair only."""
    pairs=self_cfg.collision_pairs.detach().cpu().numpy()
    active=(spheres[pairs[:,0],3]>=0)&(spheres[pairs[:,1],3]>=0)
    pairs=pairs[active]
    distances=sphere_self_clearances(spheres,pairs,self_cfg.sphere_padding.detach().cpu().numpy())
    index=int(np.argmin(distances));pair=pairs[index]
    kin=planner.kinematics.config.kinematics_config
    sphere_links=kin.link_sphere_idx_map.detach().cpu().numpy().reshape(-1)
    names={int(value):name for name,value in kin.link_name_to_idx_map.items()}
    return dict(sphere_indices=pair.tolist(),
        links=[names.get(int(sphere_links[int(i)]),'unknown') for i in pair],
        clearance_m=float(distances[index]))


def _record_trajectory_failure_metrics(planner):
    """Preserve recorded solver metrics discarded by installed top-k selection.

    Failure summaries read existing tensors only, without a new rollout, FK,
    feasibility evaluation, optimization, or change to seed selection.
    Constraint values retain their CuRobo metric units.
    """
    def summarize(value,per_seed=False):
        array=value.detach().cpu().numpy()
        finite=np.isfinite(array);clean=array[finite]
        result=dict(shape=list(array.shape),nonfinite_count=int((~finite).sum()),
            minimum=None if not clean.size else float(clean.min()),
            maximum=None if not clean.size else float(clean.max()),
            positive_count=int((array>0).sum()))
        if array.size and clean.size:
            result['maximum_index']=[int(index) for index in np.unravel_index(
                int(np.where(finite,array,-np.inf).argmax()),array.shape)]
        if per_seed and array.ndim:
            result['maximum_by_seed']=[None if not np.isfinite(row).any() else float(row[np.isfinite(row)].max())
                for row in array.reshape(array.shape[0],-1)]
        return result
    def metrics_summary(metrics):
        if metrics is None:return None
        result={}
        for group in ('constraints','hybrid_costs_constraints'):
            collection=getattr(metrics.costs_and_constraints,group)
            result[group]={name:summarize(value,True) for name,value in zip(collection.names,collection.values)}
        result['convergence']={name:summarize(value,True)
            for name,value in zip(metrics.convergence.names,metrics.convergence.values)}
        return result
    choose=planner.trajopt_solver._get_best_result
    def get_best_result(all_seeds_result,return_seeds):
        result=choose(all_seeds_result,return_seeds)
        if result.success is not None and not bool(result.success.any()):
            details=dict(success_by_seed=all_seeds_result.success.detach().cpu().tolist(),
                seed_rank=all_seeds_result.seed_rank.detach().cpu().tolist(),
                optimized=metrics_summary(all_seeds_result.metrics),
                interpolated=metrics_summary(all_seeds_result.interpolated_metrics),
                scope='Existing solver metrics; positive constraints fail feasibility; hybrid costs excluded from success')
            for name in ('js_solution','interpolated_trajectory'):
                state=getattr(result,name,None)
                if state is not None:
                    details[name]={field:summarize(getattr(state,field))
                        for field in ('dt','velocity','acceleration','jerk') if getattr(state,field,None) is not None}
            result.scene_failure_metrics=details
        return result
    planner.trajopt_solver._get_best_result=get_best_result


def _plan_connected_prm(planner,start,goal,phase,world):
    """Query CuRobo once and retime its checked edges without corner cutting.

    Each raw graph vertex is retained. Quintic rest-to-rest edges use a 60 Hz
    clock with analytic 1 rad/s, 2.4 rad/s² and 48 rad/s³ upper bounds. The
    caller still applies the existing dense world/self/mesh guards. This is
    graph planning, not successful trajectory optimization or contact entry.
    """
    graph=planner.graph_planner
    # One bounded actual query, with enough roadmap expansion for a 6D route.
    # Fixed growth keeps <=10k new nodes and <=1k candidate edges/iteration,
    # within the existing 20k-node/5k-steer buffers. No repeated query or seed sweep.
    graph.config.max_path_finding_iterations=100
    graph.config.new_nodes_per_iteration=100
    graph.config.new_nodes_per_iteration_growth_factor=1.
    graph.config.neighbors_per_node=10
    graph.config.neighbors_per_node_growth_factor=1.
    query=dict(phase=phase,start_q=start.position.detach().cpu().tolist(),
        goal_q=goal.position.detach().cpu().tolist(),
        budget={name:getattr(graph.config,name) for name in ('max_nodes','new_nodes_per_iteration',
            'max_path_finding_iterations','neighbors_per_node','exploration_radius',
            'new_nodes_per_iteration_growth_factor','neighbors_per_node_growth_factor','feasibility_buffer_size')})
    print('UR10_PRM_QUERY='+json.dumps(query),flush=True)
    result=graph.find_path(start.position.clone(),goal.position.clone(),
        interpolate_waypoints=False)
    if not bool(result.success[0]) or result.plan_waypoints[0] is None:
        query.update(success=result.success.detach().cpu().tolist(),valid_query=bool(result.valid_query),
            debug_info=str(result.debug_info),solve_time_s=float(result.solve_time),
            roadmap_node_count=int(graph.n_nodes),
            path_length=None if result.path_length is None else result.path_length.detach().cpu().tolist())
        self_cfg=planner.kinematics.get_self_collision_config()
        for name,state in (('start',start),('goal',goal)):
            spheres=planner.compute_kinematics(state).robot_spheres.detach().cpu().numpy().reshape(-1,4)
            active=spheres[spheres[:,3]>=0]
            query[name+'_world_clearances_m']=sorted(
                ((key,float(sphere_obb_clearances(active,box).min())) for key,box in world.items()),
                key=lambda item:item[1])[:6]
            query[name+'_closest_self_pair']=_closest_self_pair(planner,spheres,self_cfg)
        raise RuntimeError('UR10 connected PRM query failed: '+json.dumps(query))
    print('UR10_PRM_SUCCESS='+json.dumps(dict(phase=phase,roadmap_node_count=int(graph.n_nodes))),flush=True)
    vertices=result.plan_waypoints[0].detach().cpu().numpy().reshape(-1,6)
    begin=start.position.detach().cpu().numpy().reshape(6)
    end=goal.position.detach().cpu().numpy().reshape(6)
    if len(vertices)<2 or not np.isfinite(vertices).all():
        raise RuntimeError('CuRobo PRM returned invalid connected vertices')
    if np.max(abs(vertices[0]-begin))>.001 or np.max(abs(vertices[-1]-end))>.001:
        raise RuntimeError('CuRobo PRM endpoint discontinuity')
    # Keep the actual commanded start and exact requested endpoint; PRM inserts
    # these query terminals directly rather than approximate roadmap nodes.
    if np.max(abs(vertices[0]-begin))>1e-6 or np.max(abs(vertices[-1]-end))>1e-6:
        raise RuntimeError('CuRobo PRM did not retain the exact query terminals')
    path=[vertices[0].copy()];vertex_indices=[0];dt=1/60
    for a,b in zip(vertices[:-1],vertices[1:]):
        distance=float(abs(b-a).max())
        duration=max(dt,1.875*distance,np.sqrt(5.774*distance/2.4),np.cbrt(60*distance/48))
        steps=max(1,int(np.ceil(duration/dt)))
        for index in range(1,steps+1):
            u=index/steps;blend=10*u**3-15*u**4+6*u**5
            path.append(a+(b-a)*blend)
        vertex_indices.append(len(path)-1)
    return np.asarray(path),dict(backend='curobo.graph_planner.PRMGraphPlanner',
        raw_waypoints=vertices.tolist(),raw_vertex_indices=vertex_indices,
        raw_vertex_count=len(vertices),query_count=1,solve_time_s=float(result.solve_time),
        query=query,roadmap_node_count=int(graph.n_nodes),
        interpolation='Each original connected edge, quintic rest-to-rest; all vertices retained',
        interval_s=dt,analytic_speed_bound_rad_s=1.,analytic_acceleration_bound_rad_s2=2.4,
        analytic_jerk_bound_rad_s3=48.,trajectory_optimizer_used=False,
        scope='Collision-aware PRM preparation plus mandatory dense guards; no contact-entry authority')


def plan_pose_sequence(q, hand, base, boxes, goals, fixture, contact_target,
                       independent_path_check=True):
    """Plan explicit tool0 poses; keep target active until final contact entry.

    Inputs: six URDF radians, world XYZ/WXYZ poses and world box full sizes in
    metres. Goals carry phase, pose and contact_entry. Output is a 60 Hz joint
    path and calibration/collision evidence. ``contact_target`` is one name or
    an explicit list of contact surfaces. No simulation side effects.
    Optional fixture ``planner_graph_feasibility_buffer_size`` bounds the
    installed PRM's native sample chunking before allocation (2..2000 joint
    states per call). Every sample/obstacle and the dense guards remain; this
    controls resource extent only and supplies no physical contact authority.
    """
    if not independent_path_check and any(goal.get('contact_entry') for goal in goals):
        raise ValueError('Preview planning without offline checks is noncontact only')
    if isinstance(contact_target,(list,tuple)) and not contact_target:
        if any(goal.get('contact_entry') for goal in goals):
            raise ValueError('Contact entry requires an explicit contact target')
        targets=[]
    else:
        targets=contact_targets(boxes,contact_target)
    import torch
    from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
    from curobo.types import JointState
    from curobo._src.cost.tool_pose_criteria import ToolPoseCriteria
    robot=robot_config(fixture);q=np.asarray(q);paths=[];segments=[]
    robot.pop('_stage2_collision_cover',None)
    # Prefer the actual common-start branch rather than the imported UR10e
    # default retract posture, which can seed a full shoulder/wrist reversal.
    robot['kinematics']['cspace']['default_joint_position']=q.tolist()
    if goals[0].get('joint_position_limit_clip_rad') is not None:
        robot['kinematics']['cspace']['position_limit_clip']=goals[0]['joint_position_limit_clip_rad']
    calibration=None
    for i,goal in enumerate(goals):
        contact_excluded=targets if goal.get('contact_entry') else []
        if contact_excluded and i!=len(goals)-1:raise ValueError('Only final segment may enter contact')
        future_arms=goal.get('suspended_future_arm_obstacles',[])
        if future_arms and (not goal.get('human_arms_held_at_rest') or goal.get('contact_entry') or
                            any(name not in ('human_active_arm_a','human_active_arm_b') for name in future_arms)):
            raise ValueError('Future-arm reservations require held-rest preparation; actual human remains active')
        excluded=[*contact_excluded,*future_arms]
        world={k:dict(pose=pose_in_base(v['pose'],base).tolist(),dims=v['dims']) for k,v in boxes.items() if k not in excluded}
        padded_world={k:dict(v,dims=(np.asarray(v['dims'])+(.04 if k in targets else .004)).tolist()) for k,v in world.items()}
        cfg=MotionPlannerCfg.create(robot=robot,scene_model={'cuboid':padded_world},collision_cache={'mesh':1,'cuboid':len(world)},interpolation_dt=1/60,self_collision_check=True,random_seed=7,position_tolerance=.002,orientation_tolerance=.015,
            interpolation_buffer_size=_planner_interpolation_buffer_size(fixture),
            num_ik_seeds=goal.get('planner_num_ik_seeds',fixture.get('diagnostic',{}).get('planner_num_ik_seeds',32)),num_trajopt_seeds=goal.get('planner_num_trajopt_seeds',fixture.get('diagnostic',{}).get('planner_num_trajopt_seeds',4)))
        feasibility_batch=fixture.get('diagnostic',{}).get('planner_graph_feasibility_buffer_size')
        if feasibility_batch is not None:
            # The installed PRM natively splits all feasibility queries into
            # this many joint samples per call. Set it before constructing
            # its fixed buffer/CUDA graph, preserving every node, edge, robot
            # sphere and obstacle; no interpolation or guard threshold changes.
            if type(feasibility_batch) is not int or not 2<=feasibility_batch<=2000:
                raise ValueError('PRM feasibility batch must be an integer in[2,2000]')
            cfg.graph_planner_config.feasibility_buffer_size=feasibility_batch
        planner=MotionPlanner(cfg)
        _repair_failed_ik_seeds(planner,robot['kinematics']['cspace'].get('position_limit_clip'))
        _record_trajectory_failure_metrics(planner)
        try:
            # Initialize IK/trajectory kernels without unrelated random PRM
            # queries (the installed graph warmup can create unequal batches).
            # Actual planning and independent/contact geometry guards remain.
            planner.warmup(enable_graph=False,num_warmup_iterations=1)
            start=JointState.from_position(torch.tensor(q[None],device='cuda',dtype=torch.float32),joint_names=JOINTS)
            fk=planner.compute_kinematics(start).tool_poses
            if i==0:
                measured=pose_in_base(hand,base)
                calibration=dict(position_error_m=float(np.linalg.norm(fk.position.cpu().numpy().reshape(3)-measured[:3])),orientation_error_rad=float((rotation_wxyz(fk.quaternion.cpu().numpy().reshape(4)).inv()*rotation_wxyz(measured[3:])).magnitude()))
                if calibration['position_error_m']>.002 or calibration['orientation_error_rad']>.02:raise RuntimeError('UR10 calibration mismatch '+str(calibration))
            pose=pose_in_base(goal['pose'],base);target=fk.clone()
            target.position[:]=torch.tensor(pose[:3],device='cuda',dtype=torch.float32).reshape_as(target.position)
            target.quaternion[:]=torch.tensor(pose[3:],device='cuda',dtype=torch.float32).reshape_as(target.quaternion)
            if goal.get('linear_axis_tool'):
                if not contact_excluded:raise ValueError('Linear contact motion requires an explicit final-entry surface')
                criteria=ToolPoseCriteria.linear_motion(axis=goal['linear_axis_tool'],non_terminal_scale=10.,project_distance_to_goal=True)
                planner.update_tool_pose_criteria({name:criteria for name in fk.tool_frames})
            planner._scene_goal_ik_seed=goal.get('ik_seed_q')
            connected=None
            if goal.get('joint_goal') is not None:
                joint_goal=JointState.from_position(torch.tensor([goal['joint_goal']],device='cuda',dtype=torch.float32),joint_names=JOINTS)
                goal_fk=planner.compute_kinematics(joint_goal).tool_poses
                if np.linalg.norm(goal_fk.position.detach().cpu().numpy().reshape(3)-pose[:3])>.002 or (rotation_wxyz(goal_fk.quaternion.detach().cpu().numpy().reshape(4)).inv()*rotation_wxyz(pose[3:])).magnitude()>.015:
                    raise ValueError('Authored joint goal does not match the requested tool pose')
                if goal.get('use_connected_prm'):
                    if goal.get('contact_entry') or not independent_path_check:
                        raise ValueError('Connected PRM is guarded noncontact preparation only')
                    connected=_plan_connected_prm(planner,start,joint_goal,goal['phase'],padded_world);result=None
                else:result=planner.plan_cspace(joint_goal,start,max_attempts=12)
            else:
                result=planner.plan_pose(target.as_goal(),start,max_attempts=12)
            failed=connected is None and (result is None or result.success is None or not bool(result.success.all()))
            if failed:
                details=dict(phase=goal['phase'],status=str(getattr(result,'status',None)),success=None if result is None or result.success is None else result.success.detach().cpu().tolist(),position_error_m=None if result is None or getattr(result,'position_error',None) is None else float(result.position_error.max()),orientation_error_rad=None if result is None or getattr(result,'rotation_error',None) is None else float(result.rotation_error.max()))
                details['trajectory_metrics']=getattr(result,'scene_failure_metrics',None)
                # Report the actual parked-state conflict on a failed request;
                # this is not an independent trajectory verification pass.
                spheres=planner.compute_kinematics(start).robot_spheres.detach().cpu().numpy().reshape(-1,4)
                active=spheres[spheres[:,3]>=0]
                details['start_world_clearances_m']=sorted(((name,float(sphere_obb_clearances(active,box).min())) for name,box in padded_world.items()),key=lambda item:item[1])[:6]
                self_cfg=planner.kinematics.get_self_collision_config()
                details['start_self_clearance_m']=float(sphere_self_clearances(spheres,self_cfg.collision_pairs.cpu().numpy(),self_cfg.sphere_padding.cpu().numpy()).min())
                details['start_closest_self_pair']=_closest_self_pair(planner,spheres,self_cfg)
                ik=getattr(planner,'_last_scene_ik_result',None)
                if ik is not None:
                    details['last_ik_success']=None if ik.success is None else ik.success.detach().cpu().tolist()
                    ik_solution=getattr(ik,'solution',None)
                    if ik_solution is not None:
                        candidate=ik_solution.detach().reshape(-1,6)[:1]
                        candidate_fk=planner.compute_kinematics(JointState.from_position(candidate,joint_names=JOINTS))
                        candidate_spheres=candidate_fk.robot_spheres.detach().cpu().numpy().reshape(-1,4)
                        details['last_ik_candidate_position_error_m']=float(np.linalg.norm(candidate_fk.tool_poses.position.detach().cpu().numpy().reshape(3)-pose[:3]))
                        details['last_ik_candidate_orientation_error_rad']=float((rotation_wxyz(candidate_fk.tool_poses.quaternion.detach().cpu().numpy().reshape(4)).inv()*rotation_wxyz(pose[3:])).magnitude())
                        candidate_active=candidate_spheres[candidate_spheres[:,3]>=0]
                        details['last_ik_candidate_q']=candidate.cpu().tolist()
                        details['last_ik_candidate_world_clearances_m']=sorted(((name,float(sphere_obb_clearances(candidate_active,box).min())) for name,box in padded_world.items()),key=lambda item:item[1])[:6]
                        details['last_ik_candidate_self_clearance_m']=float(sphere_self_clearances(candidate_spheres,self_cfg.collision_pairs.cpu().numpy(),self_cfg.sphere_padding.cpu().numpy()).min())
                        details['last_ik_candidate_closest_self_pair']=_closest_self_pair(planner,candidate_spheres,self_cfg)
                solution=getattr(result,'js_solution',None)
                if solution is not None:
                    end_q=solution.position.detach().reshape(-1,6)[-1:]
                    end_spheres=planner.compute_kinematics(JointState.from_position(end_q,joint_names=JOINTS)).robot_spheres.detach().cpu().numpy().reshape(-1,4)
                    end_active=end_spheres[end_spheres[:,3]>=0]
                    details['end_q']=end_q.cpu().tolist()
                    details['end_world_clearances_m']=sorted(((name,float(sphere_obb_clearances(end_active,box).min())) for name,box in padded_world.items()),key=lambda item:item[1])[:6]
                    details['end_self_clearance_m']=float(sphere_self_clearances(end_spheres,self_cfg.collision_pairs.cpu().numpy(),self_cfg.sphere_padding.cpu().numpy()).min())
                    details['end_closest_self_pair']=_closest_self_pair(planner,end_spheres,self_cfg)
                raise RuntimeError('UR10 pose segment failed: '+json.dumps(details))
            if connected is not None:
                path,graph_info=connected
                method='CuRobo PRM connected edges with rest-to-rest retiming'
            else:
                path=result.get_interpolated_plan().position.detach().cpu().numpy().reshape(-1,6)
                graph_info=None;method='CuRobo MotionPlanner trajectory optimization'
            if np.abs(path[0]-q).max()>.001:raise RuntimeError('UR10 path discontinuity')
            path=np.vstack([q,path])
            evidence=(validate(planner,path,world) if independent_path_check else
                      dict(independent_check_run=False,scope='Collision-aware planner output only; independent offline verification not requested'))
            if goal.get('linear_axis_tool'):
                if not independent_path_check:
                    raise ValueError('Contact-entry motion retains its independent geometry guard')
                evidence['contact_path']=check_contact_path(path,base,goal,fixture,boxes,targets,robot)
            if goal.get('contact_entry') and fixture.get('stage2_gripped_tool'):
                if not independent_path_check:
                    raise ValueError('Gripped tool contact entry requires independent target clearance')
                evidence['gripped_target_clearance']=check_gripped_target_clearance(path,base,fixture,boxes,targets,robot)
            paths.append(path if i==0 else path[1:]);q=path[-1]
            segments.append(dict(phase=goal['phase'],goal_world=goal['pose'],samples=len(paths[-1]),excluded_obstacles=excluded,planning_method=method,trajectory_optimizer_success=connected is None and not failed,connected_prm=graph_info,validation=evidence))
        finally:planner.destroy()
    return np.concatenate(paths).tolist(),dict(backend='curobo.motion_planner.MotionPlanner',calibration=calibration,segments=segments,boxes_world=boxes,planning_margin_per_face_m=.002,target_margin_before_entry_m=.02,robot_fixture=fixture,robot_config=robot,interpolation_dt_s=1/60,accepted=False)


def check_gripped_target_clearance(path,base,fixture,boxes,targets,robot):
    """Densely exclude robot, gripper and non-support tool from target contact.

    The explicitly named support parts retain their native contact rules.
    Non-support parts include the full allowed held-tool displacement margin.
    This augments rather than replaces the original approach and PhysX guards.
    """
    samples=[np.asarray(path[0])]
    for a,b in zip(np.asarray(path)[:-1],np.asarray(path)[1:]):
        n=max(1,int(np.ceil(np.max(abs(b-a))/.015)))
        samples.extend(a+(b-a)*i/n for i in range(1,n+1))
    base_matrix=np.eye(4);base_matrix[:3,:3]=rotation_wxyz(base[3:]).as_matrix();base_matrix[:3,3]=base[:3]
    limits=fixture['stage2_gripped_tool'];allowed=set(fixture.get('support_parts',[fixture['support_part']]))
    parts=[part for part in fixture['parts'] if part['name'] not in allowed]
    def separating_clearance(center_a,rotation_a,half_a,center_b,rotation_b,half_b):
        # Positive separation along at least one OBB separating axis proves
        # the boxes are disjoint; include all nine edge-cross-edge axes.
        axes=[rotation_a[:,i] for i in range(3)]+[rotation_b[:,i] for i in range(3)]
        axes += [np.cross(rotation_a[:,i],rotation_b[:,j]) for i in range(3) for j in range(3)]
        values=[]
        for axis in axes:
            length=float(np.linalg.norm(axis))
            if length<1e-10:continue
            axis=axis/length
            values.append(abs(float((center_b-center_a)@axis))-
                float(np.abs(rotation_a.T@axis)@half_a)-float(np.abs(rotation_b.T@axis)@half_b))
        return max(values)
    grip=gripper_swept_spheres(fixture);minimum_robot=float('inf');minimum_gripper=float('inf');minimum_tool=float('inf')
    for q in samples:
        fk=initial_link_transforms(ROOT/'inputs/assets/ur10_local/ur10.urdf',q)
        placement=base_matrix@np.linalg.inv(fk['base_link_inertia']);tool=placement@fk['tool0']
        arm=[]
        for link,values in robot['kinematics']['collision_spheres'].items():
            if link=='tool0':continue
            transform=placement@fk[link]
            arm.extend([*(transform[:3,:3]@np.asarray(v['center'])+transform[:3,3]),v['radius']] for v in values)
        gs=np.asarray([[*(tool[:3,:3]@np.asarray(v['center'])+tool[:3,3]),v['radius']] for v in grip])
        for name in targets:
            box=boxes[name];p=np.asarray(box['pose']);r=rotation_wxyz(p[3:]);half=np.asarray(box['dims'])/2
            if arm:minimum_robot=min(minimum_robot,float(sphere_obb_clearances(np.asarray(arm),box).min()))
            minimum_gripper=min(minimum_gripper,float(sphere_obb_clearances(gs,box).min()))
            for part in parts:
                center=np.asarray(part['position_m']);size=np.asarray(part['size_m']);half_part=size/2
                local_rotation=rotation_wxyz(part.get('orientation_wxyz',[1.,0.,0.,0.])).as_matrix()
                world_center=tool[:3,:3]@center+tool[:3,3];world_rotation=tool[:3,:3]@local_rotation
                margin=limits['maximum_translation_m']+2*(np.linalg.norm(center)+np.linalg.norm(half_part))*np.sin(np.radians(limits['maximum_rotation_deg'])/2)
                separation=separating_clearance(world_center,world_rotation,half_part,p[:3],r.as_matrix(),half)
                minimum_tool=min(minimum_tool,float(separation-margin))
    passed=bool(minimum_robot>=.001 and minimum_gripper>=.001 and minimum_tool>=0.)
    report=dict(passed=passed,samples=len(samples),minimum_robot_clearance_m=minimum_robot,
        minimum_gripper_clearance_m=minimum_gripper,minimum_non_support_tool_clearance_m=minimum_tool,
        intended_support_parts=sorted(allowed),tool_pose_margin_included=True)
    if not passed:raise RuntimeError('Gripped-tool target clearance rejected: '+json.dumps(report))
    return report


def check_contact_path(path,base,goal,fixture,boxes,targets,robot):
    """Reject a bowed contact approach before native execution.

    Six-radian joints and world XYZ/WXYZ metre transforms. Independent URDF
    FK checks every <=15mrad joint interval: tool line/orientation, all arm
    collision spheres against intended panes, and complete fixture-box corners
    against those panes. Only designated support pads may overlap by <=0.5mm.
    This is an offline diagnostic, not a continuous or physical certificate.
    """
    from itertools import product
    samples=[np.asarray(path[0])]
    for a,b in zip(np.asarray(path)[:-1],np.asarray(path)[1:]):
        n=max(1,int(np.ceil(np.max(abs(b-a))/.015)))
        samples.extend(a+(b-a)*i/n for i in range(1,n+1))
    def matrix(p):
        m=np.eye(4);m[:3,:3]=rotation_wxyz(p[3:]).as_matrix();m[:3,3]=p[:3];return m
    base_matrix=matrix(np.asarray(base));desired=matrix(np.asarray(goal['pose']))
    axis=desired[:3,:3][:,{'x':0,'y':1,'z':2}[goal['linear_axis_tool']]]
    corners={part['name']:rotation_wxyz(part.get('orientation_wxyz',[1.,0.,0.,0.])).apply(
        np.array(list(product(*[[-d/2,d/2] for d in part['size_m']]))))+part['position_m'] for part in fixture['parts']}
    support_parts=set(fixture.get('support_parts',[fixture['support_part']]))
    if not support_parts or not support_parts <= set(corners):
        raise ValueError('Contact-entry support parts must name fixture geometry')
    lateral=angular=pad_penetration=other_penetration=0.;arm_clearance=float('inf');gripper_clearance=float('inf')
    limits=fixture.get('stage2_gripped_tool')
    gripper_spheres=gripper_swept_spheres(fixture) if limits else []
    for q in samples:
        fk=initial_link_transforms(ROOT/'inputs/assets/ur10_local/ur10.urdf',q)
        placement=base_matrix@np.linalg.inv(fk['base_link_inertia']);tool=placement@fk['tool0']
        delta=tool[:3,3]-desired[:3,3]
        lateral=max(lateral,float(np.linalg.norm(delta-axis*(delta@axis))))
        angular=max(angular,float(Rotation.from_matrix(desired[:3,:3].T@tool[:3,:3]).magnitude()))
        spheres=[]
        for link,values in robot['kinematics']['collision_spheres'].items():
            if link=='tool0':continue
            transform=placement@fk[link]
            spheres.extend([*(transform[:3,:3]@np.asarray(v['center'])+transform[:3,3]),v['radius']] for v in values)
        for name in targets:
            box=boxes[name];p=np.asarray(box['pose']);r=rotation_wxyz(p[3:]);half=np.asarray(box['dims'])/2
            arm_clearance=min(arm_clearance,float(sphere_obb_clearances(np.asarray(spheres),box).min()))
            if gripper_spheres:
                gs=np.asarray([[*(tool[:3,:3]@np.asarray(v['center'])+tool[:3,3]),v['radius']] for v in gripper_spheres])
                gripper_clearance=min(gripper_clearance,float(sphere_obb_clearances(gs,box).min()))
            for part,local in corners.items():
                world=local@tool[:3,:3].T+tool[:3,3]
                d=abs(r.inv().apply(world-p[:3]))-half
                sdf=np.linalg.norm(np.maximum(d,0),axis=1)+np.minimum(d.max(1),0)
                if limits and part not in support_parts:
                    margin=limits['maximum_translation_m']+2*np.linalg.norm(local,axis=1)*np.sin(np.radians(limits['maximum_rotation_deg'])/2)
                    sdf=sdf-margin
                depth=max(0.,float(-sdf.min()))
                if part in support_parts:pad_penetration=max(pad_penetration,depth)
                else:other_penetration=max(other_penetration,depth)
    passed=bool(lateral<=.002 and angular<=.003 and pad_penetration<=.0005 and other_penetration<=1e-6 and arm_clearance>=.001 and gripper_clearance>=.001)
    report=dict(passed=passed,samples=len(samples),maximum_lateral_deviation_m=lateral,
        maximum_orientation_deviation_rad=angular,maximum_pad_penetration_m=pad_penetration,
        maximum_non_pad_fixture_penetration_m=other_penetration,minimum_arm_target_clearance_m=arm_clearance,
        minimum_gripper_target_clearance_m=gripper_clearance if limits else None,
        method='CuRobo linear tool-axis criterion plus independent dense URDF/fixture replay; no physical support claim')
    if not passed:raise RuntimeError('UR10 contact path rejected: '+json.dumps(report))
    return report


def contact_targets(boxes, target):
    """Normalize explicitly named final-entry surfaces; no geometric exclusion.

    A string preserves the single-contact adapter. A list permits a tool to
    contact two declared surfaces, while retaining all other scene geometry.
    Unknown/duplicate/empty names fail before loading CuRobo or touching CUDA.
    """
    names=[target] if isinstance(target,str) else list(target)
    if not names or any(not isinstance(n,str) or n not in boxes for n in names) or len(set(names))!=len(names):
        raise ValueError('Contact entry needs unique declared obstacle names')
    return names


def plan_pose_sequence_isolated(*args, cache_dir=None, persistent_request_dir=None):
    """Run the native CuRobo planner on the same GPU in a separate process."""
    import subprocess, sys
    timeout = args[5].get("diagnostic", {}).get("planner_worker_timeout_s", 300)
    if not np.isfinite(timeout) or timeout <= 0:
        raise ValueError("Invalid planning timeout")
    cmd = [sys.executable, "-c", "from isaac_native.ur10_support import plan_pose_sequence; import json,sys; print('UR10_PLAN_RESULT='+json.dumps(plan_pose_sequence(*json.load(sys.stdin)), allow_nan=False))"]
    result = subprocess.run(cmd, cwd=ROOT/"src", input=json.dumps(args,allow_nan=False,default=lambda x:x.tolist()), text=True,
                            stdout=subprocess.PIPE, check=True, timeout=timeout)
    for line in reversed(result.stdout.splitlines()):
        if line.startswith("UR10_PLAN_RESULT="):
            return json.loads(line.partition("=")[2])
    raise RuntimeError("CuRobo did not return a trajectory")
