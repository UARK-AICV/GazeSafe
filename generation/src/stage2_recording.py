import json
from pathlib import Path
import numpy as np
from stage2_workspace import write_json

class EpisodeRejected(RuntimeError):
    """Expected physical rejection; never an admitted or successful episode.

    A persistent worker may continue only after native scene teardown succeeds.
    Unexpected simulator, sensor, export and programming errors remain fatal.
    """


class PreActionMeasurement:
    """Read native articulation before any current-step controller mutation."""
    def __init__(self, articulation, out, *, require_gripper=True):
        from isaac_native.ur10_support import JOINTS
        self.art = articulation
        self.joints = list(articulation.dof_names)
        missing = set([*JOINTS, *(['finger_joint'] if require_gripper else [])])-set(self.joints)
        if missing:
            raise ValueError(f'Missing actual arm/gripper joints: {sorted(missing)}')
        self.arm_indices = [self.joints.index(name) for name in JOINTS]
        self.first = True
        self.metadata = dict(robot_type='ur10_robotiq_2f85' if require_gripper else 'ur10_fixed_support_tool', robot_joint_names=self.joints,
            arm_joint_names=JOINTS, gripper_joint='finger_joint' if require_gripper else None, positions='rad', velocities='rad/s',
            wrench=dict(body_name='wrist_3_link', joint_name='wrist_3_joint',
                source='Articulation.get_measured_joint_forces(joint_names=[wrist_3_joint])',
                axes=['fx','fy','fz','tx','ty','tz'], units=['N','N','N','N m','N m','N m'],
                frame='Native incoming wrist_3_joint child joint frame',
                meaning='Parent-to-child joint reaction, includes gravity and inertia, untared',
                first_episode_sample_valid=False),
            timing='Read before current-step controller arm/finger targets and effort mutations')
        write_json(Path(out)/'stage2_measurement_schema.json', self.metadata)

    def sample(self, time_s, native_time_s):
        q = np.asarray(self.art.get_joint_positions(), dtype=float)[0]
        qd = np.asarray(self.art.get_joint_velocities(), dtype=float)[0]
        if q.shape != (len(self.joints),) or qd.shape != q.shape or not np.isfinite([q,qd]).all():
            raise RuntimeError('Stage 2 missing finite measured pre-action joint states')
        value = dict(time_s=float(time_s), native_time_s=float(native_time_s),
                     joint_positions=q.tolist(), joint_velocities=qd.tolist(),
                     wrench=None, wrench_valid=False)
        try:
            raw = self.art.get_measured_joint_forces(joint_names=['wrist_3_joint'])
            if raw is None:
                raise RuntimeError('Native joint reaction getter returned no measurement')
            wrench = np.asarray(raw, dtype=float)
            if wrench.shape != (1,1,6) or not np.isfinite(wrench).all():
                raise RuntimeError('Native wrist reaction has invalid shape/value')
            value.update(wrench=wrench[0].tolist(), wrench_valid=not self.first)
        except Exception as error:
            value['wrench_unavailable_reason'] = f'{type(error).__name__}: {error}'
        self.first = False
        return value


def bind_measured_rgb_clocks(out):
    """Bind each retained RGB frame to its recorded camera sample, in seconds.

    Deferred video encoding initially writes an index/fps presentation clock.
    Actual capture can start between those nominal ticks. The recording crew's
    per-frame camera timestamps are authoritative; pixels and physics are not
    changed. This also supports explicit recovery in a preserved-copy directory.
    """
    import h5py
    out=Path(out)
    rows=[json.loads(line) for line in (out/'stage2_cameras.jsonl').open()]
    times=np.asarray([row['time_s'] for row in rows],dtype=float)
    if not len(times) or times[0]!=0 or not np.isfinite(times).all() or np.any(np.diff(times)<=0):
        raise ValueError('Measured camera clock must start atzero and increase strictly')
    repaired=[]
    for path in out.glob('stage2_*.rgb.h5'):
        view=path.name.removeprefix('stage2_').removesuffix('.rgb.h5')
        if any(row['frame']!=i or view not in row['views'] or row['views'][view]['timestamp']!=row['time_s'] for i,row in enumerate(rows)):
            raise ValueError('RGB frame identity or view clock differs from the camera record')
        with h5py.File(path,'r+') as recording:
            rgb=recording['data/demo_0/sensors/rgb'];clock=recording['data/demo_0/sensors/timestamps']
            if rgb.shape!=(len(rows),480,640,3) or rgb.dtype!=np.uint8 or clock.shape!=times.shape:
                raise ValueError('Retained RGB frames do not match measured camera rows')
            previous=clock[:]
            if not np.array_equal(previous,times):
                repaired.append(dict(file=path.name,frames=len(rows),previous_first_last_s=[float(previous[0]),float(previous[-1])],
                                     measured_first_last_s=[float(times[0]),float(times[-1])]))
                clock[:]=times
            recording.attrs['timestamp_source']='stage2_cameras.jsonl measured per-frame capture time'
    return repaired


class CleanCameraRecording:
    """Persist clean RGB and image-matched K/T before review labels are drawn.

    USD camera axes are right/up/back; exported optical axes are right/down/
    forward. The 4x4 transform maps environment points into optical coordinates.
    Images use the current actual render pose, not FK or a target approximation.
    """
    VIEWS = {'exo':'exo', 'human_ego':'human_gaze', 'robot_ego':'robot_ego'}

    def __init__(self, out, fps, *, view_map=None):
        from isaac_native.concept_episode import VideoStream
        self.out = Path(out)
        from stage2_render_profile import effective_capture_settings
        render_receipt=effective_capture_settings()
        with (self.out/'effective_render_settings.json').open('x') as stream:
            json.dump(render_receipt,stream,indent=2,allow_nan=False);stream.write('\n')
        self.view_map=dict(self.VIEWS if view_map is None else view_map)
        self.writers = {view:VideoStream(self.out/f'stage2_{view}.mp4',fps,width=640,height=480)
                        for view in self.view_map.values()}
        self.stream = (self.out/'stage2_cameras.jsonl').open('x')
        self.index = 0

    def append(self, time_s, cameras, names, tiles):
        from pxr import UsdGeom
        row = dict(frame=self.index, time_s=float(time_s), views={})
        for name,tile in zip(names,tiles):
            if name not in self.view_map:
                continue
            view = self.view_map[name]
            image = np.asarray(tile)
            if image.shape != (480,640,3) or image.dtype != np.uint8:
                raise ValueError('Stage 2 requires clean uint8 640x480 RGB')
            camera = cameras[name]
            focal = float(camera.GetFocalLengthAttr().Get())
            aperture_x = float(camera.GetHorizontalApertureAttr().Get())
            aperture_y = float(camera.GetVerticalApertureAttr().Get())
            offset_x = float(camera.GetHorizontalApertureOffsetAttr().Get())
            offset_y = float(camera.GetVerticalApertureOffsetAttr().Get())
            intrinsics = [[640*focal/aperture_x,0,320-640*offset_x/aperture_x],
                          [0,480*focal/aperture_y,240+480*offset_y/aperture_y],[0,0,1]]
            # Gf uses row vectors; transpose into the conventional column form.
            world_from_usd = np.asarray(UsdGeom.Xformable(camera).ComputeLocalToWorldTransform(0),dtype=float).T
            optical_from_world = np.diag([1.,-1.,-1.,1.]) @ np.linalg.inv(world_from_usd)
            row['views'][view] = dict(timestamp=float(time_s),intrinsics=intrinsics,
                environment_to_optical=optical_from_world.tolist(), width=640,height=480,
                source_camera=name)
            self.writers[view].append(image)
        self.stream.write(json.dumps(row,allow_nan=False)+'\n')
        self.index += 1

    def close(self):
        errors = []
        for writer in self.writers.values():
            try:
                writer.close()
            except Exception as error:
                errors.append(str(error))
        self.stream.close()
        if errors:
            raise RuntimeError('; '.join(errors))
        bind_measured_rgb_clocks(self.out)
