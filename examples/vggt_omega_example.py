"""VGGT-Ω (https://github.com/facebookresearch/vggt-omega) as the initialization of Keystone.

    pip install git+https://github.com/facebookresearch/vggt-omega.git --no-deps
    python examples/vggt_omega_example.py path/to/images path/to/output

Request the checkpoint on https://huggingface.co/facebook/VGGT-Omega and give its path in
KEYSTONE_VGGT_OMEGA_CHECKPOINT (default checkpoints/vggt_omega_1b_512.pt). The weights are for non-commercial
use only. The images must have one size, with an aspect ratio within 2:1.
"""

import logging
import os
import sys

from PIL import Image
import torch
from vggt_omega.models import VGGTOmega
from vggt_omega.utils.load_fn import load_and_preprocess_images
from vggt_omega.utils.pose_enc import encoding_to_camera

import keystone_sfm

# Loaded once, at import.
model = VGGTOmega().eval()
checkpoint = os.environ.get("KEYSTONE_VGGT_OMEGA_CHECKPOINT", "checkpoints/vggt_omega_1b_512.pt")
model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
model = model.cuda()


@torch.inference_mode()
def predict(image_paths):
    sizes = {Image.open(path).size for path in image_paths}
    if len(sizes) > 1:
        raise ValueError(f"The images must have one size, got {sorted(sizes)}")
    (width, height), = sizes
    images = load_and_preprocess_images([str(path) for path in image_paths]).cuda()  # VGGT-Ω's own.
    # VGGT-Ω predicts camera-from-world poses and fields of view; the fields of view with the original image
    # size give K in original pixels.
    cam_from_world, K = encoding_to_camera(model(images)["pose_enc"], (height, width))
    return keystone_sfm.Cameras(image_paths, cam_from_world=cam_from_world[0].float().cpu().numpy(),
                                K=K[0].float().cpu().numpy())


if __name__ == "__main__":
    logging.basicConfig(level="INFO")
    images, output = sys.argv[1:3]
    # Initial cameras from predict (in chunks for large scenes), LoMa matches, refinement; a COLMAP model out.
    keystone_sfm.reconstruct(images, predict, cache_dir=output).write(f"{output}/sparse")
