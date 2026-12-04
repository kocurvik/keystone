"""COLMAP camera models: conversion between models, undistorted keypoints and undistorted images.

A camera is converted to another model by fitting the new model to the projection of the old one over the
image. Most models reduce to a pinhole camera when their distortion parameters are zero, so a pinhole camera
converts to them exactly. The fisheye models do not (at zero distortion they are equidistant): their focal
lengths and distortion parameters are fitted (least squares over a grid of pixels).
"""

from copy import deepcopy

import numpy as np
import pycolmap
from scipy.optimize import least_squares


# All COLMAP camera models except EQUIRECTANGULAR (a full sphere: two-view geometry does not apply).
CAMERA_MODELS = tuple(name for name in pycolmap.CameraModelId.__members__ if name not in {"INVALID", "EQUIRECTANGULAR"})
# Models that PoseLib's relative pose takes as they are; keypoints of other models are undistorted first.
POSELIB_MODELS = {"SIMPLE_PINHOLE", "PINHOLE", "RADIAL"}
FIT_GRID = 24  # Pixels per image side at which a converted camera is compared with the original.
MAX_DEVIATION = 1e-6  # Pixels: below this two cameras count as projecting alike.


def check_camera_model(name):
    if name not in CAMERA_MODELS:
        raise ValueError(f"Unsupported camera model {name!r}; choose from {', '.join(CAMERA_MODELS)}")
    return name


def pinhole_camera(width, height, fx, fy, cx, cy, camera_id=1):
    return pycolmap.Camera(camera_id=camera_id, model="PINHOLE", width=int(width), height=int(height),
                           params=[float(fx), float(fy), float(cx), float(cy)])


def image_grid(camera):
    """Pixels on a grid over the image and their unit rays through the camera (rays that fail are dropped)."""
    u, v = np.meshgrid(np.linspace(0, camera.width, FIT_GRID), np.linspace(0, camera.height, FIT_GRID))
    pixels = np.column_stack([u.ravel(), v.ravel()])
    rays = np.asarray(camera.cam_ray_from_img(pixels), dtype=np.float64).reshape(-1, 3)
    valid = np.isfinite(rays).all(axis=1)
    return pixels[valid], rays[valid]


def deviation(camera, pixels, rays):
    """Largest distance in pixels between the camera's projections of the rays and the pixels."""
    projected = np.asarray(camera.img_from_cam(rays), dtype=np.float64)
    return float(np.max(np.nan_to_num(np.abs(projected - pixels), nan=np.inf), initial=0))


def convert_camera(camera, model):
    """The camera as the given COLMAP model, projecting as closely as possible like it over the image.

    Same focal lengths (the mean for models with one) and principal point, distortion fitted when needed.
    """
    check_camera_model(model)
    if camera.model.name == model:
        return deepcopy(camera)
    focal = np.asarray(camera.params)[list(camera.focal_length_idxs())]
    principal = np.asarray(camera.params)[list(camera.principal_point_idxs())]
    converted = pycolmap.Camera.create_from_model_name(camera.camera_id, model, float(focal.mean()),
                                                       camera.width, camera.height)
    params = np.asarray(converted.params, dtype=np.float64).copy()
    focal_idxs = list(converted.focal_length_idxs())
    params[focal_idxs] = focal if len(focal_idxs) == len(focal) else focal.mean()
    params[list(converted.principal_point_idxs())] = principal
    converted.params = params
    if not has_distortion(camera) and not has_distortion(converted):
        return converted  # Pinhole to a model that is pinhole at its default parameters (fx, fy averaged if needed).
    pixels, rays = image_grid(camera)
    if deviation(converted, pixels, rays) <= MAX_DEVIATION:
        return converted
    free = focal_idxs + list(converted.extra_params_idxs())

    def residuals(values):
        trial = params.copy()
        trial[free] = values
        converted.params = trial
        return np.nan_to_num((np.asarray(converted.img_from_cam(rays)) - pixels).ravel(), nan=1e3)

    residuals(least_squares(residuals, params[free], method="lm").x)
    return converted


def create_camera(model, width, height, fx, fy, cx, cy, camera_id=1):
    """A camera of the model that projects like the pinhole camera (fx, fy, cx, cy) over the image."""
    return convert_camera(pinhole_camera(width, height, fx, fy, cx, cy, camera_id), model)


def pinhole_of(camera):
    """The pinhole camera with the camera's focal lengths and principal point."""
    params = np.asarray(camera.params)
    focal = params[list(camera.focal_length_idxs())]
    cx, cy = params[list(camera.principal_point_idxs())]
    fx, fy = (focal[0], focal[0]) if len(focal) == 1 else focal
    return pinhole_camera(camera.width, camera.height, fx, fy, cx, cy, camera.camera_id)


def has_distortion(camera):
    """Whether the camera projects differently from the pinhole camera of its focal lengths and principal point."""
    pixels, rays = image_grid(pinhole_of(camera))
    return deviation(camera, pixels, rays) > MAX_DEVIATION


def poselib_camera(camera):
    """The camera as a PoseLib dictionary."""
    return dict(model=camera.model.name, width=camera.width, height=camera.height, params=list(camera.params))


def undistort(camera, keypoints, pinhole=None):
    """Keypoints moved to a pinhole camera (default: of the camera's focal lengths and principal point); NaN
    for keypoints whose ray does not point forward."""
    pinhole = pinhole or pinhole_of(camera)
    rays = np.asarray(camera.cam_ray_from_img(np.asarray(keypoints, dtype=np.float64)), dtype=np.float64).reshape(-1, 3)
    result = np.full((len(rays), 2), np.nan)
    front = np.isfinite(rays).all(axis=1) & (rays[:, 2] > 1e-6)
    if front.any():
        result[front] = pinhole.img_from_cam(rays[front])
    return result


def undistorted_camera(camera, scale=1.0):
    """The pinhole camera an image of the camera is undistorted to: the same size, principal point at the
    image center, and the focal length of the camera times scale (below 1 keeps more of a wide field of view)."""
    focal = np.asarray(camera.params)[list(camera.focal_length_idxs())] * scale
    fx, fy = (focal[0], focal[0]) if len(focal) == 1 else focal
    return pinhole_camera(camera.width, camera.height, fx, fy, camera.width / 2, camera.height / 2, camera.camera_id)


def undistort_image(image, camera, pinhole=None):
    """An image (H, W[, C] array) of the camera resampled to a pinhole camera (default undistorted_camera()).

    Returns the image and the pinhole camera. The camera frame does not change: poses estimated from the
    undistorted image are poses of the original image.
    """
    import cv2

    pinhole = pinhole or undistorted_camera(camera)
    u, v = np.meshgrid(np.arange(pinhole.width) + 0.5, np.arange(pinhole.height) + 0.5)
    rays = np.asarray(pinhole.cam_ray_from_img(np.column_stack([u.ravel(), v.ravel()])), dtype=np.float64)
    source = np.asarray(camera.img_from_cam(rays), dtype=np.float64).reshape(pinhole.height, pinhole.width, 2) - 0.5
    source = np.nan_to_num(source, nan=-1e6).astype(np.float32)
    undistorted = cv2.remap(np.asarray(image), source[..., 0], source[..., 1], cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT)
    return undistorted, pinhole


def undistort_images(image_paths, cameras, output_dir, scale=1.0):
    """Undistort image files to pinhole cameras (see undistort_image) and write them to output_dir with the
    same file names. Returns the paths of the undistorted images and their pinhole cameras."""
    from pathlib import Path
    from PIL import Image

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths, pinholes = [], []
    for path, camera in zip(image_paths, cameras):
        with Image.open(path) as image:
            array = np.asarray(image.convert("RGB"))
        if (array.shape[1], array.shape[0]) != (camera.width, camera.height):
            raise ValueError(f"{path} is {array.shape[1]} x {array.shape[0]}, its camera {camera.width} x {camera.height}")
        undistorted, pinhole = undistort_image(array, camera, undistorted_camera(camera, scale))
        target = output_dir / Path(path).name
        Image.fromarray(undistorted).save(target, quality=95)
        paths.append(target)
        pinholes.append(pinhole)
    return paths, pinholes
