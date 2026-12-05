"""Pull FlowHMR's spine, neck and head toward SAM 3D Body's per-frame pose.

FlowHMR generates motion from per-frame SAM tokens, and its motion prior shrinks small, fast upper-body
motion (torso bob, shoulder rolls, nods). SAM 3D Body's own keypoints of every frame, kept in
flow_sam_pose.npz, still show it. Each frame's chest (acromion line across, hips to neck up) and head
(ear line across, neck to ears up) from those keypoints replace FlowHMR's chest and head-on-chest
orientation. One constant offset per part, averaged over the take, removes the difference between the two
skeletons' definitions, so the take's posture stays FlowHMR's and only the frame-to-frame motion follows
SAM. The chest change is spread over the three spine joints. With a face track, the neck aims along SAM's
neck-to-ears line and the head alone takes the face's rotation; without one, the head change is spread over
neck and head.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial.transform import Rotation

SPINE = (3, 6, 9)  # SMPL-H spine1, spine2, spine3; spine3 carries the chest
NECK = (12, 15)    # SMPL-H neck, head
USED = [3, 4, 9, 10, 67, 68, 69]  # MHR70 ears, hips, acromions, neck


def _basis(across, up, upright=False):
    """Columns x (across), y (up), z; `upright` keeps `up` exact and lets `across` only set the facing."""
    if upright:
        y = up / np.linalg.norm(up, axis=-1, keepdims=True)
        z = np.cross(across, y)
        z /= np.linalg.norm(z, axis=-1, keepdims=True)
        return np.stack((np.cross(y, z), y, z), axis=-1)
    x = across / np.linalg.norm(across, axis=-1, keepdims=True)
    z = np.cross(x, up)
    z /= np.linalg.norm(z, axis=-1, keepdims=True)
    return np.stack((x, np.cross(z, x), z), axis=-1)


def _globals(local, parents):
    world = local[:, :16].copy()
    for joint in range(1, 16):
        world[:, joint] = world[:, parents[joint]] @ local[:, joint]
    return world


def _fill(change, valid):
    """Per-frame rotation vectors with each rejected frame's value interpolated from the kept frames around it."""
    frames = np.arange(len(change))
    return np.stack([np.interp(frames, frames[valid], column[valid]) for column in change.T], -1)


def _spread(local, parents, joints, change):
    """Turn the bones below `joints` by `change` (world rotation vectors per frame), split evenly over them."""
    step = Rotation.from_rotvec(change / len(joints))
    for joint in joints:
        parent = Rotation.from_matrix(_globals(local, parents)[:, parents[joint]])
        local[:, joint] = (parent.inv() * step * parent).as_matrix() @ local[:, joint]
    return local


def _aim(local, parents, offsets, chest, bone, child, line, valid):
    """Turn `bone` so the bone to `child` points, in the chest's frame, where SAM's `line` (n, 3, camera) points."""
    world = _globals(local, parents)
    body = Rotation.from_matrix(world[:, 9])
    generated = body.inv().apply(Rotation.from_matrix(world[:, bone]).apply(offsets[child] - offsets[bone]))
    seen = np.einsum('tji,tj->ti', chest, line)
    seen /= np.linalg.norm(seen, axis=-1, keepdims=True) + 1e-9
    generated /= np.linalg.norm(generated, axis=-1, keepdims=True)
    # The take-constant turn between SAM's line and the SMPL-H bone, then each frame's remainder.
    offset, _ = Rotation.align_vectors(generated[valid], seen[valid])
    target = offset.apply(seen)
    axis = np.cross(generated, target)
    angle = np.arctan2(np.linalg.norm(axis, axis=-1), (generated * target).sum(-1))
    turn = axis / (np.linalg.norm(axis, axis=-1, keepdims=True) + 1e-9) * angle[:, None]
    return _spread(local, parents, (bone,), gaussian_filter1d(_fill(body.apply(turn), valid), 1, axis=0))


def _shrug(local, parents, offsets, chest, points, valid):
    """Turn each collar so its bone points, in the chest's frame, where SAM's neck-to-acromion line points."""
    for collar, shoulder, acromion in ((13, 16, 67), (14, 17, 68)):
        local = _aim(local, parents, offsets, chest, collar, shoulder, points[:, acromion] - points[:, 69], valid)
    return local


def _seen(keypoints):
    """The frames whose SAM keypoints describe this person, and the keypoints with NaN zeroed."""
    valid = np.isfinite(keypoints[:, USED]).all((1, 2))
    points = np.nan_to_num(keypoints)
    if valid.sum() < 2:
        return valid, points
    # A frame whose torso, shoulder or ear span leaves a quarter of the take's median is a misdetection
    # (another person's box, a half-visible body), not motion: keep FlowHMR's pose there.
    spans = np.linalg.norm(np.stack((points[:, 69] - (points[:, 9] + points[:, 10]) / 2,
                                     points[:, 68] - points[:, 67], points[:, 4] - points[:, 3]), 1), axis=-1)
    ratio = spans / np.median(spans[valid], axis=0)
    return valid & ((ratio > .75) & (ratio < 4 / 3)).all(1), points


def follow_pelvis_height(keypoints, trans, camera, trend=15):
    """trans (n, 3) the root's world translation; camera (n, 3, 3) world to camera. FlowHMR's prior also attenuates
    the pelvis's vertical oscillation, which SAM's per-frame pelvis keeps. The high-pass component of the root height
    (its residual from a `trend`-frame Gaussian low-pass, half a second at 30 fps) is replaced by the same component of
    SAM's pelvis height, seen in the world through the camera; the low-pass height (stepping up, sitting) and the
    horizontal path stay FlowHMR's."""
    valid, points = _seen(keypoints)
    if valid.sum() < 2:
        return trans
    seen = _fill(np.einsum('tji,tj->ti', camera, (points[:, 9] + points[:, 10]) / 2)[:, 1:2], valid)[:, 0]
    trans = trans.copy()
    own = trans[:, 1] - gaussian_filter1d(trans[:, 1], trend)
    trans[:, 1] += gaussian_filter1d(seen - gaussian_filter1d(seen, trend), 1) - own
    return trans


def follow_sam(keypoints, local, parents, camera, offsets, face=None):
    """keypoints (n, 70, 3) SAM camera points; local (n, 52, 3, 3) SMPL-H rotations; camera (n, 3, 3) world to camera;
    offsets (52, 3) the shaped rest joints; face (n, 3, 3) optional head rotations in the same camera, NaN untracked:
    the face track's fit to MediaPipe's canonical face, which sees the head more directly than SAM's ears."""
    valid, points = _seen(keypoints)
    if valid.sum() < 2:
        return local
    ears, neck = (points[:, 3] + points[:, 4]) / 2, points[:, 69]
    # Hips to neck sets the chest's lean and roll; the acromions, which also shrug, only set where it faces.
    chest = _basis(points[:, 68] - points[:, 67], neck - (points[:, 9] + points[:, 10]) / 2, upright=True)
    head = _basis(points[:, 4] - points[:, 3], ears - neck)
    seen = Rotation.from_matrix(np.where(valid[:, None, None], camera.transpose(0, 2, 1) @ chest, np.eye(3)))
    local = local.copy()

    generated = Rotation.from_matrix(_globals(local, parents)[:, 9])
    target = seen * (generated[valid].inv() * seen[valid]).mean().inv()
    change = _fill((target * generated.inv()).as_rotvec(), valid)
    local = _spread(local, parents, SPINE, gaussian_filter1d(change, 1, axis=0))
    local = _shrug(local, parents, offsets, chest, points, valid)

    tracked = np.isfinite(face).all((1, 2)) & valid if face is not None else np.zeros_like(valid)
    if tracked.sum() >= 2:
        # Past 60 deg from facing the camera the far side's landmarks are guessed; a fit more than 20 deg off the
        # take's half-second median is a flip or another face, not a head turn (about 13 deg a frame at most).
        fits = Rotation.from_matrix(np.where(tracked[:, None, None], face, np.eye(3)))
        facing = np.degrees(np.arccos(np.clip(-np.where(tracked, face[:, 2, 2], -1.), -1, 1)))
        steps = (fits[tracked][0].inv() * fits).as_rotvec()
        median = median_filter(_fill(steps, tracked), size=(15, 1), mode='nearest')
        tracked &= (facing < 60) & (np.degrees((Rotation.from_rotvec(median).inv() * Rotation.from_rotvec(steps)).magnitude()) < 20)
    joints = NECK
    if tracked.sum() >= 2:
        # With the face's own rotation for the head, neck flexion and head orientation are solved separately: the neck
        # follows SAM's neck-to-ears line (the head's translation over the chest), and the head alone takes the face's turn.
        local = _aim(local, parents, offsets, chest, 12, 15, ears - neck, valid)
        head, valid, joints = np.where(tracked[:, None, None], face, np.eye(3)), tracked, NECK[1:]
    world = _globals(local, parents)
    body, generated = Rotation.from_matrix(world[:, 9]), Rotation.from_matrix(world[:, 15])
    on_chest = Rotation.from_matrix(np.where(valid[:, None, None], chest.transpose(0, 2, 1) @ head, np.eye(3)))
    generated_on_chest = body.inv() * generated
    target = on_chest * (generated_on_chest[valid].inv() * on_chest[valid]).mean().inv()
    change = _fill((body * target * generated_on_chest.inv() * body.inv()).as_rotvec(), valid)
    return _spread(local, parents, joints, gaussian_filter1d(change, 1, axis=0))
