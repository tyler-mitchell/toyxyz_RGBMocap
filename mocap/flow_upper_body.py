"""Pull FlowHMR's spine, neck and head toward SAM 3D Body's per-frame pose.

FlowHMR generates motion from per-frame SAM tokens, and its motion prior shrinks small, fast upper-body
motion (torso bob, shoulder rolls, nods). SAM 3D Body's own keypoints of every frame, kept in
flow_sam_pose.npz, still show it. Each frame's chest (acromion line across, hips to neck up) and head
(ear line across, neck to ears up) from those keypoints replace FlowHMR's chest and head-on-chest
orientation. One constant offset per part, averaged over the take, removes the difference between the two
skeletons' definitions, so the take's posture stays FlowHMR's and only the frame-to-frame motion follows
SAM. The chest change is spread over the three spine joints, the head change over neck and head.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

SPINE = (3, 6, 9)  # SMPL-H spine1, spine2, spine3; spine3 carries the chest
NECK = (12, 15)    # SMPL-H neck, head
USED = [3, 4, 9, 10, 67, 68, 69]  # MHR70 ears, hips, acromions, neck


def _basis(across, up):
    x = across / np.linalg.norm(across, axis=-1, keepdims=True)
    z = np.cross(x, up)
    z /= np.linalg.norm(z, axis=-1, keepdims=True)
    return np.stack((x, np.cross(z, x), z), axis=-1)


def _globals(local, parents):
    world = local[:, :16].copy()
    for joint in range(1, 16):
        world[:, joint] = world[:, parents[joint]] @ local[:, joint]
    return world


def _spread(local, parents, joints, change):
    """Turn the bones below `joints` by `change` (world rotation vectors per frame), split evenly over them."""
    step = Rotation.from_rotvec(change / len(joints))
    for joint in joints:
        parent = Rotation.from_matrix(_globals(local, parents)[:, parents[joint]])
        local[:, joint] = (parent.inv() * step * parent).as_matrix() @ local[:, joint]
    return local


def follow_sam(keypoints, local, parents, camera):
    """keypoints (n, 70, 3) SAM camera points; local (n, 52, 3, 3) SMPL-H rotations; camera (n, 3, 3) world to camera."""
    valid = np.isfinite(keypoints[:, USED]).all((1, 2))
    if valid.sum() < 2:
        return local
    points = np.nan_to_num(keypoints)
    ears, neck = (points[:, 3] + points[:, 4]) / 2, points[:, 69]
    chest = _basis(points[:, 68] - points[:, 67], neck - (points[:, 9] + points[:, 10]) / 2)
    head = _basis(points[:, 4] - points[:, 3], ears - neck)
    seen = Rotation.from_matrix(np.where(valid[:, None, None], camera.transpose(0, 2, 1) @ chest, np.eye(3)))
    local = local.copy()

    generated = Rotation.from_matrix(_globals(local, parents)[:, 9])
    target = seen * (generated[valid].inv() * seen[valid]).mean().inv()
    change = np.where(valid[:, None], (target * generated.inv()).as_rotvec(), 0.)
    local = _spread(local, parents, SPINE, gaussian_filter1d(change, 1, axis=0))

    world = _globals(local, parents)
    body, generated = Rotation.from_matrix(world[:, 9]), Rotation.from_matrix(world[:, 15])
    on_chest = Rotation.from_matrix(np.where(valid[:, None, None], chest.transpose(0, 2, 1) @ head, np.eye(3)))
    generated_on_chest = body.inv() * generated
    target = on_chest * (generated_on_chest[valid].inv() * on_chest[valid]).mean().inv()
    change = np.where(valid[:, None], (body * target * generated_on_chest.inv() * body.inv()).as_rotvec(), 0.)
    return _spread(local, parents, NECK, gaussian_filter1d(change, 1, axis=0))
