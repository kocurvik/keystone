"""Registration of images without a camera, as COLMAP's IncrementalMapper (FindNextImages,
RegisterNextImage) followed by TriangulateImage, with PoseLib for the absolute pose.

Images are ranked by the visibility pyramid of their keypoints that see a 3D point (6 levels), images not
tried before first. An image needs 30 keypoints that see a point; its 2D-3D correspondences go to PoseLib's
LO-RANSAC (12 pixels); with 30 inliers the pose is refined (Cauchy loss; the focal length and distortion
too when no registered image shares the camera), the inliers continue their tracks, and the image is
triangulated. At most 3 trials per image.
"""

import numpy as np
import poselib
import torch

from keystone_sfm.gpu.state import so3_exp
from keystone_sfm.gpu.tracks import triangulate_images

MIN_NUM_INLIERS = 30  # abs_pose_min_num_inliers
MAX_ERROR = 12.0  # abs_pose_max_error, pixels
MAX_TRIALS = 3  # max_reg_trials
PYRAMID_LEVELS = 6


def visible_keypoints(state):
    """Keypoints with a correspondence that belongs to a 3D point (COLMAP's visible points)."""
    seen = state.point_of[state.corr_target] >= 0
    visible = torch.zeros(state.num_keypoints, dtype=torch.bool, device=state.device)
    visible[state.corr_source[seen]] = True
    return visible


def rank_images(state, trials, candidates):
    """Candidate images in COLMAP's order (MIN_UNCERTAINTY): visibility pyramid score, untried first."""
    visible = visible_keypoints(state)
    num_visible = torch.bincount(state.image_of[visible], minlength=state.num_images)
    ok = candidates & ~state.registered & (num_visible >= MIN_NUM_INLIERS) & (trials < MAX_TRIALS)
    keypoints = torch.nonzero(visible & ok[state.image_of])[:, 0]
    images = state.image_of[keypoints]
    camera = state.camera[images]
    finest = 2 ** PYRAMID_LEVELS
    x = (finest * state.xy[keypoints, 0] / state.widths[camera]).long().clamp(0, finest - 1)
    y = (finest * state.xy[keypoints, 1] / state.heights[camera]).long().clamp(0, finest - 1)
    score = torch.zeros(state.num_images, dtype=torch.float64, device=state.device)
    for level in range(PYRAMID_LEVELS):
        shift = PYRAMID_LEVELS - 1 - level
        dim = 2 ** (level + 1)
        cells = torch.unique(images * dim * dim + (y >> shift) * dim + (x >> shift))
        score.index_add_(0, cells // (dim * dim), torch.full_like(cells, dim * dim, dtype=torch.float64))
    order = sorted(torch.nonzero(ok)[:, 0].tolist(), key=lambda i: (int(trials[i]) > 0, -float(score[i])))
    return order


def _refine_pose(state, image, xy, xyz, rotation, translation, params, free):
    """Cauchy-loss Levenberg-Marquardt on one pose (and the free intrinsics) with fixed points."""
    model = state.model
    free = torch.as_tensor(free, dtype=torch.long, device=state.device)
    damping = 1e-4

    def evaluate(rotation, translation, params, jacobians):
        camera = (rotation @ xyz.T).T + translation
        result = model.project(params.expand(len(xyz), -1), camera, jacobians)
        residuals = torch.where(result[1][:, None], result[0] - xy, torch.zeros_like(xy))
        squared = (residuals ** 2).sum(-1)
        cost = torch.log1p(squared).sum()
        if not jacobians:
            return cost
        weight = (1 + squared) ** -0.5
        skew = torch.zeros(len(xyz), 3, 3, dtype=xyz.dtype, device=xyz.device)
        rotated = (rotation @ xyz.T).T
        skew[:, 0, 1], skew[:, 0, 2], skew[:, 1, 2] = -rotated[:, 2], rotated[:, 1], -rotated[:, 0]
        skew = skew - skew.transpose(1, 2)
        jacobian = torch.cat((result[2] @ -skew, result[2], result[3][:, :, free]), -1) * weight[:, None, None]
        return cost, residuals * weight[:, None], jacobian

    cost, residuals, jacobian = evaluate(rotation, translation, params, True)
    for _ in range(100):
        a = torch.einsum("nij,nik->jk", jacobian, jacobian)
        g = torch.einsum("nij,ni->j", jacobian, residuals)
        step = torch.linalg.solve(a + damping * torch.diag(torch.diagonal(a).clamp_min(1e-12)), -g)
        new_rotation = so3_exp(step[None, :3])[0] @ rotation
        new_translation = translation + step[3:6]
        new_params = params.clone()
        new_params[free] += step[6:]
        new_cost = evaluate(new_rotation, new_translation, new_params, False)
        if new_cost < cost:
            converged = float(cost - new_cost) <= 1e-10 * float(cost)
            rotation, translation, params = new_rotation, new_translation, new_params
            cost, residuals, jacobian = evaluate(rotation, translation, params, True)
            damping = max(damping / 10, 1e-12)
            if converged:
                break
        else:
            damping *= 10
            if damping > 1e8:
                break
    return rotation, translation, params


def register_image(state, image, refine_focal, refine_extra, num_registered_per_camera):
    """COLMAP's RegisterNextImage with PoseLib. Returns whether the image was registered."""
    offset = int(state.image_offset[image])
    end = int(state.image_offset[image + 1])
    sources = torch.arange(offset, end, device=state.device)
    position, edges = (state.corr_ptr[sources], state.corr_ptr[sources + 1])
    lengths = edges - position
    source = torch.repeat_interleave(sources, lengths)
    edge = torch.arange(len(source), device=state.device) - torch.repeat_interleave(
        torch.cumsum(lengths, 0) - lengths, lengths) + torch.repeat_interleave(position, lengths)
    target = state.corr_target[edge]
    point = state.point_of[target]
    bogus = state.bogus_images()
    ok = (point >= 0) & state.registered[state.image_of[target]] & ~bogus[state.image_of[target]]
    pairs = torch.unique(source[ok] * (len(state.xyz) + 1) + point[ok])
    keypoints, points = pairs // (len(state.xyz) + 1), pairs % (len(state.xyz) + 1)
    if len(keypoints) < MIN_NUM_INLIERS:
        return False

    camera = int(state.camera[image])
    refine = refine_focal or refine_extra
    if num_registered_per_camera[camera] > 0:  # Refined from another image: keep, unless bogus.
        refine = refine and bool(state.model.bogus(state.params[camera:camera + 1], state.widths[camera:camera + 1],
                                                   state.heights[camera:camera + 1])[0])
    else:  # Not refined before: start again from the initial parameters.
        state.params[camera] = state.initial_params[camera]
        state.intrinsics_changed()
    params = state.params[camera]
    xy, xyz = state.xy[keypoints], state.xyz[points]
    pose, info = poselib.estimate_absolute_pose(
        xy.cpu().numpy(), xyz.cpu().numpy(),
        dict(model=state.model.name, width=int(state.widths[camera]), height=int(state.heights[camera]),
             params=params.cpu().numpy().tolist()),
        dict(max_reproj_error=MAX_ERROR, seed=0), {})
    inliers = torch.as_tensor(np.asarray(info["inliers"], dtype=bool), device=state.device)
    if int(inliers.sum()) < MIN_NUM_INLIERS:
        return False
    rotation = torch.tensor(pose.R, dtype=torch.float64, device=state.device)  # From a unit quaternion.
    translation = torch.tensor(pose.t, dtype=torch.float64, device=state.device)
    free = state.model.free_indices(refine and refine_focal, False, refine and refine_extra)
    rotation, translation, params = _refine_pose(state, image, xy[inliers], xyz[inliers], rotation, translation,
                                                 params.clone(), free)
    if not (torch.isfinite(rotation).all() and torch.isfinite(translation).all() and torch.isfinite(params).all()):
        return False
    state.rotation[image], state.translation[image] = rotation, translation
    if free:
        state.params[camera] = params
        state.intrinsics_changed()
    state.registered[image] = True
    num_registered_per_camera[camera] += 1
    # Inliers continue their tracks; a keypoint joins the first of its points.
    keypoints, points = keypoints[inliers], points[inliers]
    first = torch.ones(len(keypoints), dtype=torch.bool, device=state.device)
    first[1:] = keypoints[1:] != keypoints[:-1]
    keypoints, points = keypoints[first], points[first]
    free_keypoints = state.point_of[keypoints] < 0
    state.point_of[keypoints[free_keypoints]] = points[free_keypoints]
    return True


def register_images(state, refine_focal, refine_extra, generator):
    """Register images without a camera one at a time, best ranked first; each registered image is
    triangulated before the next is chosen. Returns the number of registered images."""
    trials = torch.zeros(state.num_images, dtype=torch.long, device=state.device)
    candidates = state.component >= 0
    num_registered_per_camera = torch.bincount(state.camera[state.registered], minlength=len(state.params)).cpu()
    count = 0
    while True:
        for image in rank_images(state, trials, candidates):
            trials[image] += 1
            if register_image(state, image, refine_focal, refine_extra, num_registered_per_camera):
                only = torch.zeros(state.num_images, dtype=torch.bool, device=state.device)
                only[image] = True
                triangulate_images(state, only, generator)
                count += 1
                break
        else:
            return count
