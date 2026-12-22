from copy import deepcopy
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from stage2_workspace import write_json

class FrozenCoverHuman:
    def __init__(self,human,recipe,geometry,out,fps):
        self.human=human;self.recipe=recipe;self.spec=recipe['human_motion'];self.out=Path(out);self.dt=1/(5*fps)
        import gzip
        side = recipe["selected_cover"]
        if side not in ("a", "b"):
            raise ValueError("Unknown glass panel")
        path = Path(__file__).resolve().parents[1] / "motions" / f"glassrack_{side}.json.gz"
        with gzip.open(path, "rt") as stream:
            self.humans = json.load(stream)
        self.states = self.humans
        if len(self.humans) != 2400 or any(abs(r["pre_step"]["authored_time_s"]-i*self.dt)>1.e-8 for i,r in enumerate(self.humans)):
            raise ValueError("Glass Rack requires exactly 20 seconds of 120 Hz human commands")
        self.selected=recipe['selected_cover'];self.grip_local=np.asarray(next(part for part in geometry['covers'][self.selected]['parts'] if part['name']=='front_grip')['position_m'])
        self.initial=np.asarray(geometry['covers'][self.selected]['pose_wxyz'])
        self.grip=self.initial[:3]+Rotation.from_quat(self.initial[[4,5,6,3]]).apply(self.grip_local)
        self.wrist=20 if self.spec['hand']=='left' else 21;self.index=0;self.event=None;self.acquired=False
        self.hand_load_pose=None;self.hand_load_velocity=np.zeros(6)

    def sample(self,time_s,targets=None,inspection=False,panel_pose=None):
        hz_cfg=(self.recipe.get('agentic_hazard') or {})
        if hz_cfg.get('enabled') and hz_cfg.get('human_mode')=='inspect_only':
            eff_t=min(float(time_s), float(hz_cfg.get('inspect_hold_s', 2.0)))
            index=min(round(eff_t/self.dt), len(self.humans)-1)
        else:
            index=round(time_s/self.dt)
            if inspection or abs(index*self.dt-time_s)>1e-8 or not 0<=index<len(self.humans):
                raise ValueError('Stage 2 cover replay cannot change its action or sampling clock')
        self.index=index;record=self.humans[index]
        motion=deepcopy(record['motion_preset'])
        motion.update(smplx_pose_axis_angle=record['pose_axis_angle'],smplx_translation_world_m=record['translation_world_m'],
            motion_generation='Exact saved Stage 2 cover human; measured current grasp error, no IK retargeting')
        pose=np.asarray(record['pose_axis_angle']);self.human.translation=np.asarray(record['translation_world_m'])
        joints,rotations=self.human.skeleton(pose)
        # Invert the existing hand-to-grip calibration. This is a desired
        # load frame from the unchanged human command, never a load pose write
        # or a replay of the old panel's measured physical outcome.
        hand_rotation=Rotation.from_matrix(rotations[self.wrist]@np.asarray(self.spec['grasp']['wrist_rotation_grip']).T)
        hand_position=joints[self.wrist]-hand_rotation.apply(self.grip_local+np.asarray(self.spec['grasp']['wrist_grip_offset_m']))
        hand_pose=np.r_[hand_position,np.roll(hand_rotation.as_quat(),1)]
        if self.hand_load_pose is not None:
            previous_rotation=Rotation.from_quat(self.hand_load_pose[[4,5,6,3]])
            self.hand_load_velocity=np.r_[(hand_pose[:3]-self.hand_load_pose[:3])/self.dt,
                (hand_rotation*previous_rotation.inv()).as_rotvec()/self.dt]
        self.hand_load_pose=hand_pose
        panel=self.initial if panel_pose is None else np.asarray(panel_pose)
        rotation=Rotation.from_quat(panel[[4,5,6,3]]).as_matrix()
        target=panel[:3]+rotation@(self.grip_local+np.asarray(self.spec['grasp']['wrist_grip_offset_m']))
        desired=rotation@np.asarray(self.spec['grasp']['wrist_rotation_grip'])
        motion['grasp_wrist_error_m']=float(np.linalg.norm(joints[self.wrist]-target))
        motion['grasp_wrist_rotation_error_deg']=float(np.degrees(Rotation.from_matrix(desired.T@rotations[self.wrist]).magnitude()))
        # AGENTIC_COVER_INSPECT_TIME_V001
        motion['wrist_pose_wxyz']=[*joints[self.wrist],1,0,0,0]
        if isinstance(motion.get('gaze_observation'), dict):
            motion['gaze_observation']['time_s']=float(time_s)
        return motion

    def observe_grasp(self,time_s,valid,exited,metrics,**kwargs):
        if valid:self.acquired=True
        if self.acquired and not valid and exited and self.event is None:
            self.event=dict(time_s=float(time_s),actual_grasp_geometry=metrics,
                response='Human remains the unchanged recorded pose sequence; no new opening or recovery is authored')

    def guard_clock(self,step,grasp_valid,permitted,grasp_metrics=None):
        pre=self.states[step]['pre_step']
        expected_grasp=bool(pre.get('grasp_geometry_valid',False))
        expected_force=bool(np.linalg.norm(pre['actuator_force_world_n'])>1e-6 or np.linalg.norm(pre['actuator_torque_world_nm'])>1e-6)
        if (expected_grasp and not grasp_valid) or (expected_force and not permitted):
            write_json(self.out/'stage2_rejection.json',dict(step=step,time_s=step*self.dt,
                reason='Actual cover grasp/support cannot preserve the frozen human action',expected_grasp=expected_grasp,
                actual_grasp_valid=bool(grasp_valid),expected_assistance=expected_force,actual_permission=bool(permitted),
                actual_grasp_geometry=grasp_metrics,
                retained_contact_limits=dict(hand_grip_tolerance_m=self.spec['removal']['hand_grip_tolerance_m'],
                    maximum_pad_gap_m=self.spec.get('grasp_constraints',{}).get('maximum_pad_gap_m'),
                    penetration_tolerance_m=self.spec['generator']['penetration_tolerance_m']),
                human_altered=False,guards_relaxed=False,export_compatible=False))
            from stage2_recording import EpisodeRejected
            raise EpisodeRejected('Stage 2 rejected: frozen cover human would need changed grasp/support timing')
        return float(pre['actuator_clock_s']),pre['actuation_start_s']

    def hand_load_request(self,pose,velocity,initial_pose,guide_exited,layout):
        """Bounded world N/Nm request toward the frozen human's grasp frame.

        Uses the original load-assistance gains/caps and gravity compensation.
        Desired linear/angular velocity is a causal difference of consecutive
        frozen hand commands, in m/s and rad/s. Horizontal translation and all
        rotation wait for actual measured guide exit. No object state is set.
        The caller retains grasp, robot readiness, timing and force permission.
        """
        cfg=layout['actuator'];target=self.hand_load_pose.copy();desired_velocity=self.hand_load_velocity.copy()
        if not guide_exited:
            target[:2]=np.asarray(initial_pose)[:2];target[3:]=np.asarray(initial_pose)[3:]
            desired_velocity[:2]=0.;desired_velocity[3:]=0.
        pose=np.asarray(pose);velocity=np.asarray(velocity)
        force=cfg['kp_n_per_m']*(target[:3]-pose[:3])-cfg['kd_ns_per_m']*(velocity[:3]-desired_velocity[:3])+[0,0,layout['cover']['mass_kg']*9.81]
        rotation_error=(Rotation.from_quat(target[[4,5,6,3]])*Rotation.from_quat(pose[[4,5,6,3]]).inv()).as_rotvec()
        torque=cfg['rotation_kp_nm_per_rad']*rotation_error-cfg['rotation_kd_nms_per_rad']*(velocity[3:]-desired_velocity[3:])
        force*=min(1.,cfg['max_force_n']/max(np.linalg.norm(force),1e-12))
        torque*=min(1.,cfg['max_torque_nm']/max(np.linalg.norm(torque),1e-12))
        return force,torque,target,desired_velocity
