"""The result files of the release as keystone_sfm inputs: the initial cameras of a feed-forward (or converted)
result file, the matches of run_matching.py, and the refinement options of a dataset config."""

import numpy as np
import pycolmap

from keystone_sfm import Cameras, Matches, RefinementOptions
from keystone_sfm.models import original_intrinsics


def read_initial_cameras(predictions, image_names):
    """Camera-to-world poses and 3x3 intrinsics in original pixels, in the order of image_names.

    Images the initialization did not register have NaN poses and take the median intrinsics.
    Calibrated files supply their intrinsics; predicted ones are mapped back from prediction pixels, and the
    principal point of a feed-forward prediction is moved to the image center: some networks (DVLT, Solv3R)
    fit it freely and place it several percent of the focal length off center on distorted images, and the
    bundle adjustment cannot tell a principal-point offset from a small rotation.
    """
    rows = {name: row for row, name in enumerate(predictions["image_names"].asstr()[:])}
    order = [rows[name] for name in image_names]
    poses = np.asarray(predictions["cam_poses"], dtype=np.float64)[order]
    if "input_intrinsics" in predictions:
        intrinsics = np.asarray(predictions["input_intrinsics"], dtype=np.float64)[order]
    else:
        transforms = np.asarray(predictions["image_transforms"], dtype=np.float64)[order]
        predicted = np.asarray(predictions["intrinsics"], dtype=np.float64)[order]
        if predictions.attrs.get("source", "feed-forward") == "feed-forward":
            sizes = np.asarray(predictions["original_image_sizes"], dtype=np.float64)[order]  # (height, width)
            intrinsics = original_intrinsics(predicted, transforms, sizes)
        else:
            intrinsics = np.linalg.solve(transforms, predicted)
    registered = np.isfinite(poses).all(axis=(1, 2))
    if not registered.any():
        raise ValueError("No registered cameras in the initialization")
    intrinsics[~registered] = np.median(intrinsics[registered], axis=0)
    return poses, intrinsics


def group_cameras(intrinsics, sizes, shared):
    """Camera index per image and (fx, fy, cx, cy) per camera.

    Shared: one camera per image size, initialized with the median of the initial intrinsics.
    """
    groups = np.unique(sizes, axis=0, return_inverse=True)[1].reshape(-1) if shared else np.arange(len(intrinsics))
    matrices = np.stack([np.median(intrinsics[groups == group], axis=0) for group in range(groups.max() + 1)])
    return groups, matrices[:, (0, 1, 0, 1), (0, 1, 2, 2)]


def scene_inputs(predictions, matches, config, backend="cpu"):
    """Cameras, Matches and RefinementOptions of one scene: predictions and matches are the scene's groups of
    the result files, config a dataset config (benchmark.config.Config).

    The cameras are those of the paper's experiments: config.camera_model, one camera per image or, with
    config.shared_camera, one per image size starting at the median of the initial intrinsics; models with one
    focal length start at the mean of fx and fy, RADIAL without distortion (calibrated files: their distortion,
    kept fixed with the rest of their intrinsics).
    """
    names = tuple(matches["image_names"].asstr()[:])
    sizes = np.asarray(matches["original_image_sizes"])
    calibrated = "input_intrinsics" in predictions
    poses, intrinsics = read_initial_cameras(predictions, names)
    shared = config.shared_camera and not calibrated
    groups, params = group_cameras(intrinsics, sizes, shared)
    if config.camera_model != "PINHOLE":  # One focal length: f, cx, cy.
        params = np.column_stack((params[:, :2].mean(axis=1), params[:, 2:]))
    if config.camera_model == "RADIAL":  # f, cx, cy, k1, k2; predicted cameras start without distortion.
        distortion = np.zeros((len(params), 2))
        if calibrated:
            rows = {name: row for row, name in enumerate(predictions["image_names"].asstr()[:])}
            distortion[groups] = np.asarray(predictions["input_distortion"])[[rows[name] for name in names]]
        params = np.column_stack((params, distortion))
    params = params.astype(np.float64)
    cameras = [pycolmap.Camera(model=config.camera_model, width=int(width), height=int(height),
                               params=params[groups[index]]) for index, (height, width) in enumerate(sizes)]
    # World-to-camera through pycolmap.Rigid3d, whose normalized quaternion makes the (float32) predicted
    # rotations orthonormal.
    cam_from_world = np.full((len(names), 3, 4), np.nan)
    for index in np.flatnonzero(np.isfinite(poses).all(axis=(1, 2))):
        cam_from_world[index] = pycolmap.Rigid3d(poses[index, :3]).inverse().matrix()
    initial = Cameras(names, cam_from_world=cam_from_world, cameras=cameras, fixed=calibrated)

    keypoints = [np.asarray(matches[f"features/{index}/feats"], dtype=np.float64) for index in range(len(names))]
    pairs = {}
    for pair in matches["matches"].values():
        i, j = map(int, pair.attrs["image_indices"])
        pairs[i, j] = pair["matches"][:].astype(np.int64)
    scene_matches = Matches(names, sizes, keypoints, pairs)

    options = RefinementOptions(camera_sharing="size" if shared else "image",
                                refine_principal_point=bool(config.refine_principal_point), backend=backend)
    return initial, scene_matches, options
