import numpy as np
from scipy.spatial.transform import Rotation

def test_actuator(pose,velocity,initial_pose,clock,guide_exited,exit_time,layout,pull_direction=(0.,-1.,0.),grip_pivot_local_m=None,yaw_rad=0.):
    """Return bounded world force N, torque Nm and position target m.

    Pure diagnostic actuator, not an anatomical grasp or robot controller.
    Rotations are XYZ+WXYZ; velocity is linear m/s then angular rad/s. Only a
    caller-selected cover may receive this command. ``pull_direction`` is a
    horizontal world unit vector; it has no effect until measured guide exit.
    Optional grip pivot is in panel-local metres; yaw is world-Z radians and
    ramps only after measured guide exit. No object pose commands.
    """
    cfg=layout['actuator'];pose=np.asarray(pose);initial=np.asarray(initial_pose)
    initial_rotation=Rotation.from_quat(initial[[4,5,6,3]]);target_rotation=initial_rotation
    target=initial[:3].copy();elapsed=max(0.,clock-cfg['start_s'])
    u=np.clip(elapsed/cfg['lift_duration_s'],0,1);target[2]+=cfg['lift_m']*u*u*(3-2*u)
    if guide_exited:
        direction=np.asarray(pull_direction,dtype=float)
        if direction.shape!=(3,) or not np.isfinite(direction).all() or not np.isclose(np.linalg.norm(direction),1.) or abs(direction[2])>1e-8:
            raise ValueError('Extraction direction must be a finite horizontal unit vector')
        u=np.clip((clock-exit_time)/cfg['pull_duration_s'],0,1);target+=direction*cfg['pull_m']*u*u*(3-2*u)
        if grip_pivot_local_m is not None:
            target_rotation=Rotation.from_euler('z',yaw_rad*u*u*(3-2*u))*initial_rotation
            target+=initial_rotation.apply(grip_pivot_local_m)-target_rotation.apply(grip_pivot_local_m)
    if clock<cfg['start_s']:return np.zeros(3),np.zeros(3),target
    force=cfg['kp_n_per_m']*(target-pose[:3])-cfg['kd_ns_per_m']*np.asarray(velocity)[:3]+[0,0,layout['cover']['mass_kg']*9.81]
    delta=(target_rotation*Rotation.from_quat(pose[[4,5,6,3]]).inv()).as_rotvec()
    torque=cfg['rotation_kp_nm_per_rad']*delta-cfg['rotation_kd_nms_per_rad']*np.asarray(velocity)[3:]
    force*=min(1.,cfg['max_force_n']/max(np.linalg.norm(force),1e-12));torque*=min(1.,cfg['max_torque_nm']/max(np.linalg.norm(torque),1e-12))
    return force,torque,target
