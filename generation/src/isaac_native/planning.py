import numpy as np
from scipy.spatial.transform import Rotation
from .mechanisms import finite

def rotation_wxyz(quaternion):
    q = finite(quaternion, (4,))
    if not np.isclose(np.linalg.norm(q), 1, atol=1e-5):
        raise ValueError("normalized WXYZ quaternion required")
    return Rotation.from_quat(q[[1, 2, 3, 0]])


def pose_in_base(world_pose, base_pose):
    world, base = finite(world_pose, (7,)), finite(base_pose, (7,))
    inverse = rotation_wxyz(base[3:]).inv()
    orientation = inverse * rotation_wxyz(world[3:])
    return np.r_[inverse.apply(world[:3]-base[:3]), orientation.as_quat()[[3, 0, 1, 2]]]


def validate_boxes(boxes):
    if not boxes:
        raise ValueError("collision world cannot be empty")
    for name, box in boxes.items():
        finite(box['pose'], (7,))
        rotation_wxyz(box['pose'][3:])
        if np.any(finite(box['dims'], (3,)) <= 0):
            raise ValueError(f"box {name} must have positive full dimensions")


def sphere_obb_clearances(spheres, box):
    """Signed surface distance (negative penetration), independent NumPy check."""
    spheres = finite(spheres)
    if spheres.ndim != 2 or spheres.shape[1] != 4 or np.any(spheres[:, 3] < 0):
        raise ValueError("expected active nonnegative-radius spheres")
    validate_boxes({'box': box})
    local = rotation_wxyz(box['pose'][3:]).inv().apply(spheres[:, :3]-np.asarray(box['pose'][:3]))
    delta = np.abs(local)-np.asarray(box['dims'])/2
    return np.linalg.norm(np.maximum(delta, 0), axis=1) + np.minimum(np.max(delta, axis=1), 0) - spheres[:, 3]


def sphere_self_clearances(spheres, collision_pairs, sphere_padding):
    """Use CuRobo's eligible pair list and per-sphere self padding, not all pairs."""
    spheres = finite(spheres)
    if spheres.ndim != 2 or spheres.shape[1] != 4:
        raise ValueError("invalid sphere shape")
    pairs = np.asarray(collision_pairs)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or not len(pairs) or pairs.dtype.kind not in 'iu':
        raise ValueError("nonempty integer eligibility pairs required")
    if np.any(pairs < 0) or np.any(pairs >= len(spheres)) or np.any(pairs[:, 0] == pairs[:, 1]):
        raise ValueError("invalid eligible pair indices")
    padding = finite(sphere_padding, (len(spheres),))
    active = (spheres[pairs[:, 0], 3] >= 0) & (spheres[pairs[:, 1], 3] >= 0)
    pairs = pairs[active]
    if not len(pairs):
        raise ValueError("no active self-collision pairs")
    a, b = pairs.T
    return np.linalg.norm(spheres[a, :3]-spheres[b, :3], axis=1) - spheres[a, 3] - spheres[b, 3] - padding[a] - padding[b]
