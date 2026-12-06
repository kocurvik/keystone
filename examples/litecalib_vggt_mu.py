"""Distorted images: LiteCalib intrinsics, VGGT-μ poses on undistorted images, Keystone on the original images.

1. LiteCalib (https://github.com/kocurvik/litecalib) estimates a camera with distortion for every image.
2. The images are undistorted with these cameras, and VGGT-μ, given the fields of view of the undistorted
   images, predicts the poses. Undistortion keeps the camera frame, so these are the poses of the originals.
3. Keystone matches the original images, verifies the matches with relative poses (5-point) from the
   LiteCalib cameras, and refines the poses and the LiteCalib cameras on the original images.

    pip install "litecalib[colmap]" vggtmu
    python examples/litecalib_vggt_mu.py path/to/images path/to/output
"""

import logging
from pathlib import Path
import sys

import litecalib
import numpy as np
from PIL import Image
import torch
from vggtmu import VGGTMu, build_conditioning, load_images

import keystone_sfm


@torch.inference_mode()
def predict_poses(model, image_paths, K):
    """VGGT-μ's camera-from-world poses (N, 3, 4) of images of one size, given the fields of view of known
    pinhole intrinsics K (N, 3, 3) in original pixels."""
    sizes = {Image.open(path).size for path in image_paths}
    if len(sizes) > 1:
        raise ValueError(f"The images must have one size, got {sorted(sizes)}")
    (width, height), = sizes
    images = load_images(image_paths).cuda()  # VGGT-μ's own preprocessing: resized to 256 px.
    count = len(image_paths)
    condition = build_conditioning(torch.eye(4).expand(1, count, 4, 4), torch.from_numpy(K).float()[None],
                                   (height, width), torch.zeros(1, count, dtype=torch.bool),
                                   torch.ones(1, count, dtype=torch.bool)).to("cuda")
    return model.predict(images, condition)["extrinsics"][0].float().cpu().numpy()


logging.basicConfig(level="INFO")
images, output = Path(sys.argv[1]), Path(sys.argv[2])
paths = sorted(path for path in images.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"})

# 1. A COLMAP camera per image (division model: one distortion parameter, also for fisheye lenses).
calibrator = litecalib.load("litecalib_vitl")
cameras = [calibrator.calibrate(str(path), cam_id="division:1").to_colmap() for path in paths]

# 2. Pinhole copies of the images, and the poses VGGT-μ predicts for them from their fields of view.
undistorted, pinholes = keystone_sfm.undistort_images(paths, cameras, output / "undistorted")
model = VGGTMu.from_pretrained().cuda()
cam_from_world = predict_poses(model, undistorted, np.stack([pinhole.calibration_matrix() for pinhole in pinholes]))
del calibrator, model  # Free the GPU for the matcher.

# 3. Keystone on the original images: VGGT-μ's poses with the LiteCalib cameras as the initial cameras.
initial = keystone_sfm.Cameras([path.name for path in paths], cam_from_world=cam_from_world, cameras=cameras)
config = {"refinement": {"verification": "relative_pose", "camera_sharing": "size"}}  # One camera per image size.
result = keystone_sfm.reconstruct(paths, initial, config, cache_dir=output)
result.write(output / "sparse")
