"""A synthetic scene: points in a box seen by cameras on an arc, projected through a camera model."""

import numpy as np
from scipy.spatial.transform import Rotation

import keystone_sfm
import keystone_sfm.camera_models


# Distortion of the true camera per model (extra parameters, in the order of the model).
TRUE_EXTRA = {
    "SIMPLE_RADIAL": [-0.05],
    "RADIAL": [-0.05, 0.01],
    "OPENCV": [-0.05, 0.01, 0.001, -0.001],
    "FULL_OPENCV": [-0.05, 0.01, 0.001, -0.001, 0.0, 0.0, 0.0, 0.0],
    "OPENCV_FISHEYE": [0.05, -0.01, 0.0, 0.0],
    "SIMPLE_RADIAL_FISHEYE": [0.05],
    "RADIAL_FISHEYE": [0.05, -0.01],
    "THIN_PRISM_FISHEYE": [0.05, -0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "RAD_TAN_THIN_PRISM_FISHEYE": [0.05, -0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "FOV": [0.3],
    "SIMPLE_DIVISION": [-0.05],
    "DIVISION": [-0.05],
    "EUCM": [0.2, 1.0],
}


def look_at(center, target):
    """cam_from_world (3, 4) of a camera at center looking at target, y down."""
    forward = (target - center) / np.linalg.norm(target - center)
    right = np.cross(forward, [0, -1.0, 0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    rotation = np.stack([right, down, forward])
    return np.column_stack([rotation, -rotation @ center])


def true_camera(model, width=800, height=600, focal=600.0, principal_offset=(7, -5)):
    camera = keystone_sfm.camera_models.create_camera(model, width, height, focal, focal,
                                                      width / 2 + principal_offset[0], height / 2 + principal_offset[1])
    params = np.asarray(camera.params).copy()
    extra = list(camera.extra_params_idxs())
    if model in TRUE_EXTRA:
        params[extra] = TRUE_EXTRA[model]
    camera.params = params
    return camera


def make_scene(model, num_images=8, num_points=1500, noise=0.3, seed=0, principal_offset=(7, -5)):
    """Matches of the scene and its true cameras (cam_from_world (N, 3, 4), the camera)."""
    rng = np.random.default_rng(seed)
    points = rng.uniform([-2, -1.5, -1], [2, 1.5, 1], (num_points, 3))
    angles = np.linspace(-0.6, 0.6, num_images)
    poses = np.stack([look_at(np.array([6 * np.sin(a), 0.3 * np.cos(3 * a), -6 * np.cos(a)]), np.zeros(3))
                      for a in angles])
    camera = true_camera(model, principal_offset=principal_offset)
    keypoints, visible = [], []
    for pose in poses:
        local = points @ pose[:, :3].T + pose[:, 3]
        pixels = np.asarray(camera.img_from_cam(local), dtype=np.float64) + rng.normal(0, noise, (num_points, 2))
        inside = (local[:, 2] > 0) & np.isfinite(pixels).all(axis=1) & (pixels[:, 0] > 0) & (pixels[:, 1] > 0) \
            & (pixels[:, 0] < camera.width) & (pixels[:, 1] < camera.height)
        keypoints.append(np.where(inside[:, None], pixels, -1.0))
        visible.append(inside)
    pairs = {}
    for i in range(num_images):
        for j in range(i + 1, num_images):
            both = np.flatnonzero(visible[i] & visible[j])
            pairs[i, j] = np.column_stack([both, both])
    names = [f"image_{index:02d}.jpg" for index in range(num_images)]
    matches = keystone_sfm.Matches(names, [(camera.height, camera.width)] * num_images, keypoints, pairs)
    return matches, poses, camera


def perturbed(poses, rotation_deg=2.0, translation=0.1, seed=1):
    """The poses with random rotation and translation errors."""
    rng = np.random.default_rng(seed)
    result = poses.copy()
    for index in range(len(poses)):
        axis = rng.normal(size=3)
        delta = Rotation.from_rotvec(axis / np.linalg.norm(axis) * np.deg2rad(rotation_deg)).as_matrix()
        result[index, :, :3] = delta @ poses[index, :, :3]
        result[index, :, 3] = delta @ poses[index, :, 3] + rng.normal(0, translation, 3)
    return result


def relative_rotation_errors(true, estimated):
    """Degrees, of the relative rotations of all pairs (independent of the gauge)."""
    errors = []
    for i in range(len(true)):
        for j in range(i + 1, len(true)):
            a = true[j, :, :3] @ true[i, :, :3].T
            b = estimated[j, :, :3] @ estimated[i, :, :3].T
            errors.append(np.rad2deg(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1))))
    return np.array(errors)
