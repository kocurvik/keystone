"""Networks used by Keystone: LoMa-B keypoints and matches (the default matcher), MegaLoc global descriptors
(retrieval of image pairs and chunks for large scenes), and the feed-forward models of the paper for the initial
cameras (each needs its own package, see the README).

A feed-forward model's predict(image_paths, ...) returns camera-to-world poses (N, 4, 4), intrinsics (N, 3, 3)
in the pixels of the model input, and the transforms (N, 3, 3) from original to model-input pixels;
predictor(name) wraps it into a function that returns Cameras, as reconstruct takes it.
"""

import numpy as np

FEED_FORWARD_MODELS = ("pi3x", "dvlt", "vggt_omega", "vggt_mu", "solv3r", "solv3r_streaming")


def create_model(name):
    """A feed-forward model by name: one of FEED_FORWARD_MODELS, or pi3x_calib (Pi3X conditioned on known
    intrinsics, whose predict also takes them). A model that is not installed says how to install it."""
    from keystone_sfm.install_models import ALIASES, MODELS
    try:
        return load_model(name)
    except ModuleNotFoundError as error:
        package = ALIASES.get(name, name)
        missing = (error.name or "").split(".")[0]
        if package in MODELS and missing in (MODELS[package][1], *(extra.split("-")[0] for extra in MODELS[package][2])):
            raise ModuleNotFoundError(f"{name} needs the module {missing!r}: run keystone-models install {package}",
                                      name=error.name) from error
        raise


def load_model(name):
    if name == "pi3x":
        from keystone_sfm.models.pi3x import Pi3X
        return Pi3X()
    if name == "pi3x_calib":
        from keystone_sfm.models.pi3x import Pi3X
        return Pi3X(calibrated=True)
    if name == "dvlt":
        from keystone_sfm.models.dvlt import DVLT
        return DVLT()
    if name == "vggt_omega":
        from keystone_sfm.models.vggt_omega import VGGTOmega
        return VGGTOmega()
    if name == "vggt_mu":
        from keystone_sfm.models.vggt_mu import VGGTMu
        return VGGTMu()
    if name in ("solv3r", "solv3r_streaming"):
        from keystone_sfm.models.solv3r import Solv3R
        return Solv3R(streaming=name == "solv3r_streaming")
    raise ValueError(f"Unknown model {name!r}; choose from {', '.join(FEED_FORWARD_MODELS)}, pi3x_calib")


def original_intrinsics(intrinsics, transforms, sizes):
    """Predicted intrinsics in original pixels, with the principal point at the image center: some networks
    (DVLT, Solv3R) fit it freely and place it several percent of the focal length off center on distorted
    images, and the bundle adjustment cannot tell a principal-point offset from a small rotation.
    sizes: (N, 2) heights and widths of the original images."""
    intrinsics = np.linalg.solve(np.asarray(transforms, dtype=np.float64), np.asarray(intrinsics, dtype=np.float64))
    sizes = np.asarray(sizes, dtype=np.float64)
    intrinsics[:, 0, 2], intrinsics[:, 1, 2] = sizes[:, 1] / 2, sizes[:, 0] / 2
    return intrinsics


def predictor(name):
    """A function of a list of image paths that returns their Cameras from the feed-forward model name
    (loaded on the first call), for reconstruct and predict_in_chunks."""
    from PIL import Image
    import torch

    from keystone_sfm.cameras import Cameras

    model = None

    def predict(image_paths):
        nonlocal model
        if model is None:
            model = create_model(name)
        poses, intrinsics, transforms = model.predict(list(image_paths))
        sizes = []
        for path in image_paths:
            with Image.open(path) as image:
                sizes.append((image.height, image.width))
        torch.cuda.empty_cache()
        return Cameras(image_paths, world_from_cam=np.asarray(poses, dtype=np.float64),
                       K=original_intrinsics(intrinsics, transforms, sizes))

    predict.__name__ = f"predict_{name}"
    return predict
