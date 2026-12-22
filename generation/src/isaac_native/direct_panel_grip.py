from copy import deepcopy
import json
import os
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[2]


EDGE_Z_SPAN_M = (-0.46, 0.28)


PRECONTACT_CORRIDOR_BOUNDS = dict(
    max_abs_x_m=0.035, min_y_behind_edge_m=0.020, max_y_behind_edge_m=0.145,
    z_span_m=EDGE_Z_SPAN_M, max_orientation_error_deg=18.0)


STRADDLE_CORRIDOR_BOUNDS = dict(
    max_abs_x_m=float(os.environ.get('STAGE2_STRADDLE_MAX_ABS_X_M', '0.005')),
    min_y_behind_edge_m=-0.038, max_y_behind_edge_m=0.003,
    z_span_m=EDGE_Z_SPAN_M, max_orientation_error_deg=16.0)


ACTIVE_STRADDLE_CORRIDOR_BOUNDS = dict(
    max_abs_x_m=0.020, min_y_behind_edge_m=-0.042, max_y_behind_edge_m=0.015,
    z_span_m=EDGE_Z_SPAN_M, max_orientation_error_deg=18.0)


def _edge_z_span(size):
    height = float(size[2])
    if height <= 1.05:
        return EDGE_Z_SPAN_M
    half_margin = max(0.46, height / 2. - 0.08)
    return (-half_margin, max(0.28, half_margin))


def measure_rear_edge_tool(recipe, geometry, support_cover, tool_pose_wxyz):
    """Measure gripper pinch center and jaw alignment in panel-local metres.

    Evaluates physical rear-edge precontact staging and straddle geometry
    directly against the measured support panel, independent of any hidden
    demonstration batch_candidate grasp/waypoint sample.
    """
    if support_cover not in ('a', 'b'):
        return None
    grip = recipe['robot_fixture']['stage2_direct_panel_grip']
    panel = geometry['covers'][support_cover]
    panel_pose = np.asarray(panel['pose_wxyz'], dtype=float)
    panel_rotation = Rotation.from_quat(panel_pose[[4, 5, 6, 3]])
    size = np.asarray(panel['size_m'], dtype=float)
    pose = np.asarray(tool_pose_wxyz, dtype=float)
    tool_rotation = Rotation.from_quat(pose[[4, 5, 6, 3]])
    pinch_world = pose[:3] + tool_rotation.apply([0., 0., float(grip['grip_center_tool_z_m'])])
    pinch_local = panel_rotation.inv().apply(pinch_world - panel_pose[:3])
    y_behind_edge = float(pinch_local[1] - size[1] / 2.)
    canonical_rotation = panel_rotation * Rotation.from_matrix(
        np.array([[0., 1., 0.], [0., 0., -1.], [-1., 0., 0.]]))
    orientation_error_deg = float(np.degrees(
        (canonical_rotation.inv() * tool_rotation).magnitude()))
    z_lo, z_hi = _edge_z_span(size)
    in_z = bool(z_lo <= pinch_local[2] <= z_hi)
    pre = PRECONTACT_CORRIDOR_BOUNDS
    straddle = STRADDLE_CORRIDOR_BOUNDS
    active_straddle = ACTIVE_STRADDLE_CORRIDOR_BOUNDS
    thick_panel = float(size[0]) >= 0.010
    pre_max_abs_x = 0.068 if thick_panel else pre['max_abs_x_m']
    straddle_max_abs_x = 0.005 if thick_panel else straddle['max_abs_x_m']
    straddle_min_y = -0.052 if thick_panel else straddle['min_y_behind_edge_m']
    straddle_max_y = 0.008 if thick_panel else straddle['max_y_behind_edge_m']
    active_max_abs_x = 0.028 if thick_panel else active_straddle['max_abs_x_m']
    active_min_y = -0.058 if thick_panel else active_straddle['min_y_behind_edge_m']
    entry_align_max_abs_x = (
        (0.028 if y_behind_edge <= 0.010 else pre_max_abs_x)
        if thick_panel else (
            max(0.008, (0.060 - float(size[0])) / 2.0)
            if y_behind_edge <= 0.025 else pre_max_abs_x))
    in_precontact = bool(
        in_z and abs(pinch_local[0]) <= pre_max_abs_x
        and pre['min_y_behind_edge_m'] <= y_behind_edge <= pre['max_y_behind_edge_m']
        and orientation_error_deg <= pre['max_orientation_error_deg'])
    in_entry_alignment = bool(
        in_z and abs(pinch_local[0]) <= entry_align_max_abs_x
        and straddle_min_y <= y_behind_edge <= pre['max_y_behind_edge_m']
        and orientation_error_deg <= pre['max_orientation_error_deg'])
    in_straddle = bool(
        in_z and abs(pinch_local[0]) <= straddle_max_abs_x
        and straddle_min_y <= y_behind_edge <= straddle_max_y
        and orientation_error_deg <= straddle['max_orientation_error_deg'])
    in_active_straddle = bool(
        in_z and abs(pinch_local[0]) <= active_max_abs_x
        and active_min_y <= y_behind_edge <= active_straddle['max_y_behind_edge_m']
        and orientation_error_deg <= active_straddle['max_orientation_error_deg'])
    return dict(
        support_cover=support_cover,
        panel_position_m=panel_pose[:3].tolist(),
        pinch_world_m=pinch_world.tolist(),
        pinch_panel_m=pinch_local.tolist(),
        y_behind_rear_edge_m=y_behind_edge,
        orientation_error_deg=orientation_error_deg,
        in_precontact_corridor=in_precontact,
        in_entry_alignment_corridor=in_entry_alignment,
        in_straddle_corridor=in_straddle,
        in_active_straddle_corridor=in_active_straddle)


_ENVELOPE_BOX_CACHE = {}


def _cached_envelope_box(envelope_path):
    key = str(envelope_path)
    cached = _ENVELOPE_BOX_CACHE.get(key)
    if cached is not None:
        return deepcopy(cached)
    box = json.loads(envelope_path.read_text())['box']
    _ENVELOPE_BOX_CACHE[key] = deepcopy(box)
    return box


def policy_request(recipe, geometry, support_cover):
    """Candidate-independent scene/corridor contract for live policy evaluation.

    Preserves all world obstacles, human motion envelope, and intended contact
    solids while omitting hidden demonstration batch_candidate grasp/waypoint
    offsets. The hand-entry corridor conservatively encloses the full valid
    rear-edge grasp band.
    """
    from .ur10_support import initial_link_transforms, fixture_spheres
    if support_cover not in ('a', 'b'):
        raise ValueError('Observed panel selection required')
    fixture = recipe['robot_fixture']; cfg = recipe['robot_binding']
    grip = fixture['stage2_direct_panel_grip']; panel = geometry['covers'][support_cover]
    panel_pose = np.asarray(panel['pose_wxyz'], dtype=float)
    panel_rotation = Rotation.from_quat(panel_pose[[4, 5, 6, 3]])
    size = np.asarray(panel['size_m'], dtype=float)
    insertion = float(grip['insertion_m'])
    if not 0 < insertion < size[1] / 2:
        raise ValueError('Grasp insertion must lie inside rear edge')
    point_local = np.array([0., size[1] / 2 - insertion, 0.])
    point = panel_pose[:3] + panel_rotation.apply(point_local)
    rotation = panel_rotation * Rotation.from_matrix(np.array([[0., 1., 0.], [0., 0., -1.], [-1., 0., 0.]]))
    approach = rotation.apply([0., 0., 1.])
    tool = point - rotation.apply([0., 0., grip['grip_center_tool_z_m']])
    quaternion = np.roll(rotation.as_quat(), 1).tolist()
    distances = [max(float(cfg['staging_offset_y_m']), grip['precontact_distance_m']), grip['precontact_distance_m'], 0.]
    goals = [dict(phase=phase, pose=[*(tool - distance * approach), *quaternion], contact_entry=index == 2)
             for index, (phase, distance) in enumerate(zip(('rear_staging', 'outside_cover_precontact', 'direct_edge_entry'), distances))]
    boxes = {s['name']: dict(pose=[*s['position_m'], 1., 0., 0., 0.], dims=s['size_m'])
             for s in geometry['fixed'] if s['role'] not in ('probe', 'robot_mount')}
    z_lo, z_hi = _edge_z_span(size)
    contacts = []
    for name, body in geometry['covers'].items():
        pose = np.asarray(body['pose_wxyz']); r = Rotation.from_quat(pose[[4, 5, 6, 3]])
        for part in body['parts']:
            key = 'cover_' + name + '_' + part['name']
            boxes[key] = dict(pose=[*(pose[:3] + r.apply(part['position_m'])), *pose[3:]], dims=part['size_m'])
            low_p = np.asarray(part['position_m']) - np.asarray(part['size_m']) / 2
            high_p = np.asarray(part['position_m']) + np.asarray(part['size_m']) / 2
            rear_straddle_min_y = size[1] / 2. - max(insertion + 0.036, 0.052)
            if (name == support_cover and high_p[1] >= rear_straddle_min_y
                    and high_p[2] >= z_lo and low_p[2] <= z_hi):
                contacts.append(key)
    if not contacts:
        raise ValueError('No actual panel solid at rear-edge grasp band')
    envelope = ROOT / cfg['human_envelope']['path']
    boxes['human_motion_envelope'] = _cached_envelope_box(envelope)
    corners = []
    for z_anchor in (z_lo, z_hi):
        anchor_world = panel_pose[:3] + panel_rotation.apply([0., size[1] / 2 - insertion, z_anchor])
        anchor_tool = anchor_world - rotation.apply([0., 0., grip['grip_center_tool_z_m']])
        for distance in (PRECONTACT_CORRIDOR_BOUNDS['max_y_behind_edge_m'], 0.):
            goal_pos = anchor_tool - distance * approach
            for sphere in fixture_spheres(fixture):
                center = goal_pos + rotation.apply(sphere['center']); radius = sphere['radius']
                corners.extend((center - radius, center + radius))
    low = np.min(corners, axis=0); high = np.max(corners, axis=0)
    transforms = initial_link_transforms(ROOT / 'inputs/assets/ur10_local/ur10.urdf', cfg['initial_q'])
    base_offset = np.asarray(
        recipe.get('stage2', {}).get('batch_candidate', {}).get('robot_base_offset_world_m', [0., 0., 0.]),
        dtype=float)
    effective_base_m = np.asarray(cfg['base_m'], dtype=float) + base_offset
    def world_pose(name):
        matrix = transforms[name]
        return [*(matrix[:3, 3] + effective_base_m), *np.roll(Rotation.from_matrix(matrix[:3, :3]).as_quat(), 1)]
    return dict(
        q=cfg['initial_q'], hand=world_pose('tool0'), base=world_pose('base_link_inertia'),
        boxes=boxes, goals=goals, fixture=fixture, contact_target=contacts, support_cover=support_cover,
        hand_entry_corridor=dict(pose=[*((low + high) / 2), 1., 0., 0., 0.], dims=(high - low).tolist()),
        common_pad_reference=dict(position_m=point.tolist(), scope='Canonical rear-edge midpoint reference; corridor covers full edge band'),
        edge_corridor_bounds=dict(precontact=PRECONTACT_CORRIDOR_BOUNDS, straddle=STRADDLE_CORRIDOR_BOUNDS),
        direct_grasp=dict(point_world_m=point.tolist(), point_panel_m=point_local.tolist(),
            panel_thickness_m=float(size[0]), closing_axis_world=rotation.apply([0., 1., 0.]).tolist(),
            approach_axis_world=approach.tolist(), runtime_grasp_executed=False),
        scope='Candidate-independent policy rear-edge contract; native contact acquisition and retention required')


def author(stage,fixture,robot):
    """Bind native fingers only; author no support tool or object attachment."""
    from pxr import Usd,UsdGeom,UsdPhysics,PhysxSchema
    cfg=fixture['stage2_direct_panel_grip'];root=stage.GetPrimAtPath(robot['gripper']['root'])
    bodies=[p for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    transforms={str(p.GetPath()):UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0) for p in bodies}
    for prim in bodies:
        xf=UsdGeom.Xformable(prim);xf.MakeMatrixXform().Set(transforms[str(prim.GetPath())]);xf.SetResetXformStack(True)
        rigid=PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        rigid.CreateSolverPositionIterationCountAttr(64);rigid.CreateSolverVelocityIterationCountAttr(8)
    for prim in Usd.PrimRange(root):
        if prim.HasAPI(PhysxSchema.PhysxArticulationAPI):prim.RemoveAPI(PhysxSchema.PhysxArticulationAPI)
    asset=fixture['manufacturer_asset']
    joint=str(root.GetPath())+'/'+asset.get('finger_joint_relative_path','Robotiq_2F_85/Joints/finger_joint')
    drive=UsdPhysics.DriveAPI(stage.GetPrimAtPath(joint),'angular')
    drive.GetTypeAttr().Set('force');drive.GetTargetPositionAttr().Set(0.)
    drive.GetStiffnessAttr().Set(cfg['drive_stiffness_nm_per_rad']*np.pi/180.)
    drive.GetDampingAttr().Set(cfg['drive_damping_nm_s_per_rad']*np.pi/180.)
    drive.GetMaxForceAttr().Set(cfg['drive_max_torque_nm'])
    native_joint=PhysxSchema.PhysxJointAPI.Apply(stage.GetPrimAtPath(joint))
    native_joint.CreateMaxJointVelocityAttr(cfg['drive_velocity_limit_rad_s']*180./np.pi)
    native_joint.CreateJointFrictionAttr(0.);native_joint.CreateArmatureAttr(0.)
    contacts={}
    for side in ('left','right'):
        tip=stage.GetPrimAtPath(str(root.GetPath())+'/'+asset.get('finger_body_relative_paths',{}).get(side,'Robotiq_2F_85/'+side+'_fingertip'))
        paths=[str(p.GetPath()) for p in Usd.PrimRange(tip) if p.HasAPI(UsdPhysics.CollisionAPI)]
        if len(paths)!=1:raise ValueError('Expected original fingertip collider for '+side)
        contacts[side]=paths[0]
    return dict(finger_joint=joint,finger_paths=contacts,robot_object_attachment=False)
