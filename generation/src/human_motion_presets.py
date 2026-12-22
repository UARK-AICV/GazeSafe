import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from scipy.optimize import least_squares

def smooth(u):
    u = float(np.clip(u, 0.0, 1.0))
    return float(np.clip(u * u * u * (10.0 + u * (-15.0 + 6.0 * u)), 0.0, 1.0))


def pose_eye_gaze(human, pose, target_world_m, amount, time_s):
    """Author neck/head/eye aim and read its resulting world-space ray.

    Mutates only the supplied 55x3 axis-angle pose. Target/origin are metres,
    time is seconds and amount is a blend in [0,1]. This is kinematic
    choreography, not learned attention, measured gaze or contact authority.
    """
    target = np.asarray(target_world_m, dtype=float)
    def facing(direction):
        forward = direction / np.linalg.norm(direction)
        x = np.cross([0,0,1], forward); x /= np.linalg.norm(x)
        return np.column_stack([x, np.cross(forward,x), forward])
    joints, rot = human.skeleton(pose)
    eye = joints[[23,24]].mean(0)
    relative = Rotation.from_matrix(rot[9].T @ facing(target-eye)).as_rotvec()*amount
    pose[12] = relative*.6; pose[15] = relative*.4
    joints, rot = human.skeleton(pose)
    for joint in (23,24):
        pose[joint] = Rotation.from_matrix(rot[15].T @ facing(target-joints[joint])).as_rotvec()*amount
    joints, rot = human.skeleton(pose)
    direction = np.stack([rot[j] @ [0,0,1] for j in (23,24)]).mean(0)
    direction /= np.linalg.norm(direction)
    return dict(time_s=float(time_s), origin_m=joints[[23,24]].mean(0).tolist(),
                direction=direction.tolist(), valid=True, synthetic=True,
                source='Authored head/eye aim sampled from posed SMPL-X eye frames')


class _CoverRemovalBodyFollow:
    """Precomputed kinematic two-phase side-step, metres in world XYZ/Z-up.

    Measured signed outward panel travel selects an authored root and ankle
    trajectory. The leading foot steps first and the trailing foot follows;
    each ankle retains its initial world orientation. Only hip, knee and ankle
    poses are returned. This is pose choreography, not human dynamics, contact
    forces or a command to the panel. Runtime progress can latch monotonically
    against measurement jitter; offline endpoint/reference queries do not latch.
    """
    joints=np.array([1,2,4,5,7,8])

    def __init__(self,human,rest,translation,sign,config):
        if config.get('mode')!='two_phase_side_step':
            raise ValueError('Expected explicit two_phase_side_step body follow')
        self.human=human;self.rest=rest.copy();self.initial_translation=np.asarray(translation,dtype=float).copy()
        self.sign=sign;self.config=dict(start_outward_m=.05,end_outward_m=.60,
            root_shift_m=.30,root_dip_m=.065,final_root_drop_m=.008,
            lead_step_m=.35,trailing_step_m=.30,lead_lift_m=.055,trailing_lift_m=.045,
            lead_fraction=.65,samples=141)
        self.config.update(config)
        c=self.config
        numeric=[c[key] for key in c if key!='mode']
        if (not np.isfinite(numeric).all() or c['start_outward_m']<0 or
            c['end_outward_m']<=c['start_outward_m'] or not 0<c['lead_fraction']<1 or
            int(c['samples'])!=c['samples'] or c['samples']<3 or
            any(c[key]<0 for key in ('root_shift_m','root_dip_m','final_root_drop_m',
                'lead_step_m','trailing_step_m','lead_lift_m','trailing_lift_m'))):
            raise ValueError('Invalid metre/progress side-step parameters')
        self.progress=np.linspace(0,1,int(c['samples']));self.runtime_progress=0.
        original=human.translation.copy()
        try:
            human.translation=self.initial_translation.copy()
            anchors,orientations=human.skeleton(self.rest)
            self.anchors={name:anchors[joint].copy() for name,joint in [('left',7),('right',8)]}
            self.orientations={name:orientations[joint].copy() for name,joint in [('left',7),('right',8)]}
            poses=[self.rest.copy()];maximum_position_error=0.;maximum_rotation_error=0.;worst_target=None
            pose=self.rest.copy()
            for progress in self.progress[1:]:
                translation,targets=self._targets(progress);human.translation=translation
                for name,(hip,knee,ankle) in [('left',(1,4,7)),('right',(2,5,8))]:
                    seed=np.r_[pose[hip],max(0.,pose[knee,0]),pose[ankle]]
                    def expand(x):
                        result=pose.copy();result[hip]=x[:3];result[knee]=[x[3],0,0];result[ankle]=x[4:]
                        return result
                    def residual(x):
                        points,rotations=human.skeleton(expand(x))
                        return np.r_[(points[ankle]-targets[name])*1000,
                            Rotation.from_matrix(self.orientations[name].T@rotations[ankle]).as_rotvec()*100,
                            (x-seed)*.05]
                    lo=np.r_[[-1.8]*3,0.,[-1.4]*3];hi=np.r_[[1.8]*3,2.4,[1.4]*3]
                    fit=least_squares(residual,np.clip(seed,lo+1e-6,hi-1e-6),bounds=(lo,hi),
                        max_nfev=100,ftol=1e-9,xtol=1e-9,gtol=1e-9)
                    pose=expand(fit.x);points,rotations=human.skeleton(pose)
                    position_error=float(np.linalg.norm(points[ankle]-targets[name]))
                    rotation_error=float(np.rad2deg(Rotation.from_matrix(self.orientations[name].T@rotations[ankle]).magnitude()))
                    if position_error>maximum_position_error:
                        worst_target=dict(progress=float(progress),foot=name,target_world_m=targets[name].tolist(),
                            actual_world_m=points[ankle].tolist(),root_translation_world_m=translation.tolist())
                    maximum_position_error=max(maximum_position_error,position_error)
                    maximum_rotation_error=max(maximum_rotation_error,rotation_error)
                poses.append(pose.copy())
            if maximum_position_error>.001 or maximum_rotation_error>1.:
                raise ValueError(f'Side-step ankle targets are infeasible: {maximum_position_error:.5f} m, {maximum_rotation_error:.3f} deg; worst={worst_target}')
            poses=np.asarray(poses)
            self.curves={joint:Slerp(self.progress,Rotation.from_rotvec(poses[:,joint])) for joint in self.joints}
            self.fit_metrics=dict(samples=len(poses),maximum_node_ankle_position_error_m=maximum_position_error,
                maximum_node_ankle_orientation_error_deg=maximum_rotation_error)
        finally:
            human.translation=original

    @staticmethod
    def _ease(value):
        value=float(np.clip(value,0,1));return value*value*(3-2*value)

    def _targets(self,progress):
        c=self.config;q=float(progress);ease=self._ease(q)
        lead=self._ease(q/c['lead_fraction']);trail=self._ease((q-c['lead_fraction'])/(1-c['lead_fraction']))
        translation=self.initial_translation+np.array([self.sign*c['root_shift_m']*ease,0,
            -c['root_dip_m']*np.sin(np.pi*q)-c['final_root_drop_m']*ease])
        targets={name:value.copy() for name,value in self.anchors.items()}
        targets['left' if self.sign<0 else 'right']+=np.array([self.sign*c['lead_step_m']*lead,0,c['lead_lift_m']*np.sin(np.pi*lead)])
        targets['right' if self.sign<0 else 'left']+=np.array([self.sign*c['trailing_step_m']*trail,0,c['trailing_lift_m']*np.sin(np.pi*trail)])
        return translation,targets

    def reset(self):
        self.runtime_progress=0.

    def apply(self,pose,outward_m,monotone=False):
        """Return leg pose, root translation and authored evidence; no load writes."""
        if not np.isfinite(outward_m):raise ValueError('Body follow requires finite measured outward travel')
        c=self.config;progress=float(np.clip((outward_m-c['start_outward_m'])/(c['end_outward_m']-c['start_outward_m']),0,1))
        if monotone:
            self.runtime_progress=max(self.runtime_progress,progress);progress=self.runtime_progress
        translation,targets=self._targets(progress);result=pose.copy()
        for joint,curve in self.curves.items():result[joint]=curve(progress).as_rotvec()
        state=dict(mode='two_phase_side_step',measured_outward_m=float(outward_m),progress=progress,
            runtime_monotone=bool(monotone),root_translation_world_m=translation.tolist(),
            root_offset_world_m=(translation-self.initial_translation).tolist(),
            ankle_targets_world_m={name:target.tolist() for name,target in targets.items()},
            ankle_target_rotation_world={name:rotation.tolist() for name,rotation in self.orientations.items()},
            leg_joint_ids=self.joints.tolist(),leg_pose_axis_angle=result[self.joints].tolist(),
            precomputed_leg_fit=self.fit_metrics,
            approximation='Authored kinematic root/foot targets and bounded leg IK; no foot contact or human dynamics certification')
        return result,translation,state


class AxialPullBodyFollow(_CoverRemovalBodyFollow):
    """Two alternating backward steps driven by measured axial pull, in metres.

    Reuses the cover choreographer's bounded hip/knee/ankle IK. World Z is
    up; ``outward_world`` is a unit horizontal direction. Root and foot paths
    are authored intent, with planted-foot targets and fixed ankle headings,
    not human dynamics or a prop command. The original side-step is unchanged.
    """
    def __init__(self,human,rest,translation,config):
        cfg=dict(config)
        if cfg.pop('mode',None)!='two_phase_backward_step':
            raise ValueError('Axial pull requires explicit two_phase_backward_step')
        self.outward=np.asarray(cfg.pop('outward_world'),dtype=float)
        self.leading_foot=cfg.pop('leading_foot','left')
        if (self.outward.shape!=(3,) or not np.isfinite(self.outward).all() or
            abs(self.outward[2])>1e-9 or abs(np.linalg.norm(self.outward)-1)>1e-6 or
            self.leading_foot not in ('left','right')):
            raise ValueError('Backward step needs a unit horizontal direction and named leading foot')
        super().__init__(human,rest,translation,1,{**cfg,'mode':'two_phase_side_step'})

    def _targets(self,progress):
        c=self.config;q=float(progress);ease=self._ease(q)
        lead=self._ease(q/c['lead_fraction'])
        trail=self._ease((q-c['lead_fraction'])/(1-c['lead_fraction']))
        translation=self.initial_translation+self.outward*c['root_shift_m']*ease
        translation[2]-=c['root_dip_m']*np.sin(np.pi*q)+c['final_root_drop_m']*ease
        targets={name:value.copy() for name,value in self.anchors.items()}
        trailing='right' if self.leading_foot=='left' else 'left'
        targets[self.leading_foot]+=self.outward*c['lead_step_m']*lead+[0,0,c['lead_lift_m']*np.sin(np.pi*lead)]
        targets[trailing]+=self.outward*c['trailing_step_m']*trail+[0,0,c['trailing_lift_m']*np.sin(np.pi*trail)]
        return translation,targets

    def apply(self,pose,outward_m,monotone=False):
        result,translation,state=super().apply(pose,outward_m,monotone)
        state.update(mode='two_phase_backward_step',outward_world=self.outward.tolist(),leading_foot=self.leading_foot)
        return result,translation,state
