"""Initial cameras of a scene, read from a feed-forward result file."""

import numpy as np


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
        intrinsics = np.linalg.solve(transforms, np.asarray(predictions["intrinsics"], dtype=np.float64)[order])
        if predictions.attrs.get("source", "feed-forward") == "feed-forward":
            sizes = np.asarray(predictions["original_image_sizes"], dtype=np.float64)[order]  # (height, width)
            intrinsics[:, 0, 2], intrinsics[:, 1, 2] = sizes[:, 1] / 2, sizes[:, 0] / 2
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
