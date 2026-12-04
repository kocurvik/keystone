"""DVLT (https://huggingface.co/nvidia/dvlt) as the initialization of Keystone.

    pip install git+https://github.com/nv-tlabs/dvlt.git --no-deps
    pip install accelerate hydra-core omegaconf pydantic open3d plotly
    python examples/dvlt_example.py path/to/images path/to/output

The weights download on first use; they are for non-commercial use only. The images must have one size.
"""

import logging
import sys

from accelerate import Accelerator
import numpy as np
from PIL import Image
import torch
from dvlt.common.rays import rays_to_pose
from dvlt.model.dvlt.model import DVLT
from dvlt.util.preprocess import preprocess_images

import keystone_sfm

# Loaded once, at import.
accelerator = Accelerator(mixed_precision="bf16")
model = DVLT(img_size=504, decode_chunk_size=8)
model.load_pretrained("nvidia/dvlt", strict=True)
model.setup_test(accelerator)


@torch.inference_mode()
def predict(image_paths):
    images = [Image.open(path) for path in image_paths]
    sizes = {image.size for image in images}
    if len(sizes) > 1:
        raise ValueError(f"The images must have one size, got {sorted(sizes)}")
    (width, height), = sizes
    batch = preprocess_images(images, img_size=504, patch_size=14, device=accelerator.device)  # DVLT's own.
    with accelerator.autocast():
        rays = model.model(batch)["rays"].float()  # A world-space ray per pixel.
    # Camera-to-world poses and K (in model-input pixels) fitted to the rays, all pixels weighted equally.
    world_from_cam, K = rays_to_pose(rays, torch.ones_like(rays[..., 0]), *batch["images"].shape[-2:], 14)
    # DVLT resizes the long side to 504 and crops to multiples of 14: same focal length scale, central
    # principal point.
    K = np.diag([max(width, height) / 504, max(width, height) / 504, 1]) @ K[0].cpu().numpy()
    K[:, :2, 2] = width / 2, height / 2
    return keystone_sfm.Cameras(image_paths, world_from_cam=world_from_cam[0][:, :3].cpu().numpy(), K=K)


if __name__ == "__main__":
    logging.basicConfig(level="INFO")
    images, output = sys.argv[1:3]
    # Initial cameras from predict (in chunks for large scenes), LoMa matches, refinement; a COLMAP model out.
    keystone_sfm.reconstruct(images, predict, cache_dir=output).write(f"{output}/sparse")
