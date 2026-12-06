"""Camera pose metrics. All poses are camera-to-world; missing predictions are NaN and count as failures."""

import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation


MAX_LOOP_IMAGES = 2000  # Larger scenes compute the pairwise errors with array operations.


def pose_auc(errors, thresholds):
    """Area under the recall curve up to each threshold, in percent."""
    errors = np.sort(np.asarray(errors, dtype=np.float64))
    aucs = []
    for threshold in thresholds:
        points = np.concatenate(([0], errors[errors <= threshold], [threshold]))
        recall = np.searchsorted(errors, points, side="right") / len(errors)
        aucs.append(float(np.float32(np.trapezoid(recall, points) / threshold) * 100))
    return aucs


def relative_pose_errors(gt, predicted):
    """Rotation and translation-direction errors in degrees over all N (N - 1) ordered pairs.

    Pairs with a missing camera get a rotation error of 180 degrees and an infinite translation error.
    """
    count = len(gt)
    rotation_errors = np.full((count, count), 180.0)
    translation_errors = np.full((count, count), np.inf)
    valid = np.flatnonzero(np.isfinite(predicted).all(axis=(1, 2)))
    if count > MAX_LOOP_IMAGES:
        rotation_errors[np.ix_(valid, valid)], translation_errors[np.ix_(valid, valid)] = \
            pairwise_errors(np.asarray(gt, dtype=np.float64)[valid], np.asarray(predicted, dtype=np.float64)[valid])
    else:
        gt_w2c = [pycolmap.Rigid3d(pose[:3]).inverse() for pose in gt]
        pd_w2c = {index: pycolmap.Rigid3d(predicted[index, :3]).inverse() for index in valid}
        for source in valid:
            gt_inverse, pd_inverse = gt_w2c[source].inverse(), pd_w2c[source].inverse()
            for target in valid:
                gt_relative, pd_relative = gt_w2c[target] * gt_inverse, pd_w2c[target] * pd_inverse
                rotation_errors[source, target] = np.rad2deg((pd_relative.inverse() * gt_relative).rotation.angle())
                gt_t, pd_t = gt_relative.translation, pd_relative.translation
                gt_t = gt_t / max(1e-10, float(np.linalg.norm(gt_t)))
                pd_t = pd_t / max(1e-10, float(np.linalg.norm(pd_t)))
                translation_errors[source, target] = np.rad2deg(np.arccos(np.clip(gt_t @ pd_t, -1, 1)))
    off_diagonal = ~np.eye(count, dtype=bool)
    return rotation_errors[off_diagonal], translation_errors[off_diagonal]


def pairwise_errors(gt, predicted):
    """The same errors as (source, target) matrices, computed with array operations for large scenes."""
    # The relative rotations of a pair differ by D_target D_source^T, with D = R_predicted R_gt^T per camera.
    # Rotations read from files are orthonormalized first: the angle is sensitive to it near zero.
    difference = (Rotation.from_matrix(predicted[:, :3, :3]) * Rotation.from_matrix(gt[:, :3, :3]).inv()).as_matrix()
    chord = np.sqrt(np.maximum(0, 6 - 2 * difference.reshape(-1, 9) @ difference.reshape(-1, 9).T))
    rotation_errors = np.rad2deg(2 * np.arcsin(np.clip(chord / np.sqrt(8), 0, 1)))
    translation_errors = np.empty_like(rotation_errors)
    for target in range(len(gt)):  # Directions from the target camera to every source camera.
        gt_t, pd_t = gt[:, :3, 3] - gt[target, :3, 3], predicted[:, :3, 3] - predicted[target, :3, 3]
        gt_t = gt_t / np.maximum(1e-10, np.linalg.norm(gt_t, axis=1, keepdims=True))
        pd_t = pd_t / np.maximum(1e-10, np.linalg.norm(pd_t, axis=1, keepdims=True))
        cosine = np.einsum("ni,ni->n", gt_t @ difference[target].T, pd_t)
        translation_errors[:, target] = np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))
    return rotation_errors, translation_errors


def fit_similarity(gt, predicted):
    """Sim(3) (scale, rotation, translation) from predicted to ground-truth cameras, or None if degenerate.

    The rotation fits the camera centers and the orientations together; scale and translation follow
    from the centers.
    """
    source, target = predicted[:, :3, 3], gt[:, :3, 3]
    source_mean, target_mean = source.mean(axis=0), target.mean(axis=0)
    source, target = source - source_mean, target - target_mean
    if len(source) < 3 or np.linalg.matrix_rank(source) < 2 or np.linalg.matrix_rank(target) < 2:
        return None
    orientations = sum(pycolmap.Rigid3d(a[:3]).rotation.matrix() @ pycolmap.Rigid3d(b[:3]).rotation.matrix().T
                       for a, b in zip(gt, predicted)) / len(source)
    spread = np.sqrt(np.mean(np.sum(source**2, axis=1)) * np.mean(np.sum(target**2, axis=1)))
    u, _, vt = np.linalg.svd(target.T @ source / len(source) / spread + orientations)
    signs = np.ones(3)
    signs[-1] = np.linalg.det(u @ vt)
    rotation = (u * signs) @ vt
    scale = float(np.sum(target * (source @ rotation.T)) / np.sum(source**2))
    if not np.isfinite(scale) or scale <= 0:
        return None
    return scale, rotation, target_mean - scale * rotation @ source_mean


def aligned_errors(gt, predicted, similarity):
    """Position (ground-truth units) and rotation (degrees) errors after the similarity."""
    scale, rotation, translation = similarity
    position = np.linalg.norm(scale * (predicted[:, :3, 3] @ rotation.T) + translation - gt[:, :3, 3], axis=1)
    relative = np.einsum("nji,jk,nkl->nil", gt[:, :3, :3], rotation, predicted[:, :3, :3])
    cosine = np.clip((np.trace(relative, axis1=1, axis2=2) - 1) / 2, -1, 1)
    return position, np.rad2deg(np.arccos(cosine))


def absolute_pose_recall(gt, predicted, thresholds, inlier=(0.25, 5.0), trials=500, seed=0):
    """Percent of cameras within each (meters, degrees) threshold after a RANSAC Sim(3) alignment.

    Samples of three cameras are aligned; the largest set of cameras within the inlier thresholds is
    refit. Every ground-truth camera counts, registered or not.
    """
    rng = np.random.default_rng(seed)
    indices = np.flatnonzero(np.isfinite(predicted).all(axis=(1, 2)))
    best = None
    for _ in range(trials if len(indices) > 3 else 1):
        sample = indices if len(indices) <= 3 else rng.choice(indices, 3, replace=False)
        similarity = fit_similarity(gt[sample], predicted[sample])
        if similarity is None:
            continue
        position, rotation = aligned_errors(gt[indices], predicted[indices], similarity)
        inliers = indices[(position <= inlier[0]) & (rotation <= inlier[1])]
        if best is None or len(inliers) > len(best):
            best = inliers
            if len(best) == len(indices):
                break
    similarity = fit_similarity(gt[best], predicted[best]) if best is not None else None
    if similarity is None:
        return [0.0] * len(thresholds)
    position, rotation = aligned_errors(gt[indices], predicted[indices], similarity)
    return [float(np.sum((position <= distance) & (rotation <= angle)) / len(gt) * 100)
            for distance, angle in thresholds]


def evaluate_poses(gt, predicted, auc_thresholds, absolute_thresholds=None):
    """Registration rate, relative pose AUC and, with metric ground truth, absolute pose recall (percent)."""
    rotation, translation = relative_pose_errors(gt, predicted)
    result = dict(registration=float(np.isfinite(predicted).all(axis=(1, 2)).mean() * 100),
                  auc=pose_auc(np.maximum(rotation, translation), auc_thresholds))
    if absolute_thresholds is not None:
        result["absolute_recall"] = absolute_pose_recall(gt, predicted, absolute_thresholds)
    return result


def mpsfm_auc(gt, predicted, thresholds):
    """Relative pose AUC of the MP-SfM protocol, used for the SMERF collections.

    gt, predicted: lists of pose arrays, one per collection; their ordered pairs are pooled. The
    translation error ignores the sign of the direction, and the AUC is rank-based.
    """
    errors = []
    for gt_poses, predicted_poses in zip(gt, predicted):
        rotation, translation = relative_pose_errors(gt_poses, predicted_poses)
        translation = np.where(np.isfinite(translation), np.minimum(translation, 180 - translation), 180)
        errors.append(np.maximum(rotation, translation))
    errors = np.sort(np.concatenate(errors))
    sorted_errors = np.r_[0.0, errors]
    recall = np.r_[0.0, np.arange(1, len(errors) + 1) / len(errors)]
    aucs = []
    for threshold in thresholds:
        end = np.searchsorted(sorted_errors, threshold, side="left")
        x, y = np.r_[sorted_errors[:end], threshold], np.r_[recall[:end], recall[end - 1]]
        aucs.append(float(np.round(np.trapezoid(y, x=x) / threshold, 4) * 100))
    return aucs
