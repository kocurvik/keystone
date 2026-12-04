"""VGGT-μ (https://www.davnords.com/vggt-mu) as the initialization of Keystone, optionally given known intrinsics.

    pip install vggtmu
    python examples/vggt_mu.py path/to/images path/to/output

The weights download on first use. The images must have one size, with an aspect ratio within 2:1.
"""

import logging
import sys

import numpy as np
from PIL import Image
import torch
from vggtmu import VGGTMu, build_conditioning, load_images

import keystone_sfm

model = VGGTMu.from_pretrained().cuda()  # Loaded once, at import.


def predict(image_paths, K=None):
    """K: known (N, 3, 3) pinhole intrinsics in original pixels; VGGT-μ is given their fields of view."""
    sizes = {Image.open(path).size for path in image_paths}
    if len(sizes) > 1:
        raise ValueError(f"The images must have one size, got {sorted(sizes)}")
    (width, height), = sizes
    images = load_images(image_paths).cuda()  # VGGT-μ's own preprocessing: resized to 256 px.
    condition = None
    if K is not None:  # Give VGGT-μ the fields of view of the known intrinsics (no poses).
        count = len(image_paths)
        condition = build_conditioning(torch.eye(4).expand(1, count, 4, 4), torch.from_numpy(K).float()[None],
                                       (height, width), torch.zeros(1, count, dtype=torch.bool),
                                       torch.ones(1, count, dtype=torch.bool)).to("cuda")
    cameras = model.predict(images, condition)  # Camera-from-world poses, and K in model-input pixels.
    # VGGT-μ predicts fields of view: the same K, rescaled from the model input to the original images.
    scale = np.diag([width / images.shape[-1], height / images.shape[-2], 1])
    K = scale @ cameras["intrinsics"][0].float().cpu().numpy()
    return keystone_sfm.Cameras(image_paths, cam_from_world=cameras["extrinsics"][0].float().cpu().numpy(), K=K)


if __name__ == "__main__":
    logging.basicConfig(level="INFO")
    images, output = sys.argv[1:3]
    # Initial cameras from predict (in chunks for large scenes), LoMa matches, refinement; a COLMAP model out.
    keystone_sfm.reconstruct(images, predict, cache_dir=output).write(f"{output}/sparse")
