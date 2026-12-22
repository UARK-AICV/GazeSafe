import numpy as np

def finite(value, shape=None):
    value = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(value)) or (shape is not None and value.shape != shape):
        raise ValueError(f"expected finite array of shape {shape}")
    return value


def cover_guide_clearance(pose_wxyz, size_m, guide_top_m):
    """Lowest measured panel bottom-rim height above a horizontal guide, m.

    World XYZ+WXYZ, local panel Z up. All four bottom corners must clear;
    center height alone is insufficient for a tilted cover. Pure pre-step
    measurement, with no timing, permission latch or simulator side effects.
    """
    from scipy.spatial.transform import Rotation
    pose=finite(pose_wxyz,(7,));size=finite(size_m,(3,))
    if np.any(size<=0):raise ValueError('Cover dimensions must be positive')
    corners=np.array([[x,y,-size[2]/2] for x in (-size[0]/2,size[0]/2) for y in (-size[1]/2,size[1]/2)])
    points=pose[:3]+Rotation.from_quat(pose[[4,5,6,3]]).apply(corners)
    return float(points[:,2].min()-float(finite(guide_top_m,())))
