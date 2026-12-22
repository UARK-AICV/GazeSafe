import numpy as np

def cover_camera_view(recipe, name, panel_pose=None, grip_local_m=None):
    """Resolve one cover-review camera, without changing motion or geometry.

    World XYZ uses metres/Z-up, panel quaternions are WXYZ, and focal length
    is millimetres. Recording overrides may select a view by attended cover.
    An optional measured panel/grip binds the hand close-up to that frame.
    Pure function; camera policy stays outside the CoDA/contact identity.
    """
    from copy import deepcopy
    from scipy.spatial.transform import Rotation
    layout=recipe['cover_layout'];selected=recipe['selected_cover']
    view=deepcopy(layout['cameras'][name]);view['focal_length_mm']=25.
    policy=recipe.get('recording',{}).get('camera_views',{}).get(name,{})
    override={**policy.get('default',{}),**policy.get('by_target',{}).get(selected,{})}
    view.update(override)
    if name=='cabinet_detail' and panel_pose is not None:
        p=np.asarray(panel_pose);rotation=Rotation.from_quat(p[[4,5,6,3]])
        grip=p[:3]+rotation.apply(grip_local_m)
        legacy=layout.get('hand_detail_camera')
        if 'offset_panel_m' in override or legacy:
            offset=override.get('offset_panel_m')
            if offset is None:offset=np.asarray(legacy['offset_for_right_m'])*[(-1 if selected=='a' else 1),1,1]
            view['eye_m']=(grip+rotation.apply(offset)).tolist()
            view['target_m']=(grip+rotation.apply(override.get('focus_offset_panel_m',[0,0,.02]))).tolist()
            view['focal_length_mm']=override.get('focal_length_mm',legacy['focal_length_mm'] if legacy else 32.)
        else:
            view['eye_m']=(grip+[(-1 if selected=='a' else 1)*.45,-.65,.14]).tolist()
            view['target_m']=grip.tolist()
    if (not all(np.asarray(view[k]).shape==(3,) and np.isfinite(view[k]).all() for k in ('eye_m','target_m')) or
        not np.isfinite(view['focal_length_mm']) or view['focal_length_mm']<=0 or
        np.linalg.norm(np.asarray(view['eye_m'])-view['target_m'])<1e-6):
        raise ValueError('Invalid world-metre camera pose or millimetre focal length')
    return view
