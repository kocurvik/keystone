"""Pi3X (https://github.com/yyfz/Pi3) as the initialization of Keystone.

    pip install git+https://github.com/yyfz/Pi3.git --no-deps
    python examples/pi3x.py path/to/images path/to/output

The weights download on first use; they are for non-commercial use only.
"""

import logging
import sys

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from pi3.models.pi3x import Pi3X
from pi3.utils.geometry import recover_intrinsic_from_rays_d

import keystone_sfm

# Loaded once, at import; without the branches for known cameras and depths, which are not used here.
model = Pi3X.from_pretrained("yyfz233/Pi3X").eval()
model.disable_multimodal()
model = model.cuda()


def load_images(image_paths, num_pixels=255_000):
    """Pi3's preprocessing for a list of images: all resized to the first image's aspect ratio, about
    num_pixels pixels, sides in multiples of 14. Returns the images and the original-to-input transforms."""
    width, height = Image.open(image_paths[0]).size
    scale = np.sqrt(num_pixels / (width * height))
    size = round(width * scale / 14) * 14, round(height * scale / 14) * 14
    images = [Image.open(path).convert("RGB") for path in image_paths]
    transforms = [np.diag([size[0] / image.width, size[1] / image.height, 1]) for image in images]
    tensors = [torch.from_numpy(np.asarray(image.resize(size, Image.Resampling.LANCZOS))) for image in images]
    return torch.stack(tensors).permute(0, 3, 1, 2).float() / 255, np.stack(transforms)


@torch.inference_mode()
def predict(image_paths):
    images, transforms = load_images(image_paths)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        results = model(imgs=images[None].cuda())
    # Pi3X predicts camera-to-world poses and per-pixel points; K follows from the points' viewing rays.
    rays = F.normalize(results["local_points"][0], dim=-1)
    K = recover_intrinsic_from_rays_d(rays, force_center_principal_point=True).float().cpu().numpy()
    K = np.linalg.solve(transforms, K)  # Model-input pixels to original pixels.
    return keystone_sfm.Cameras(image_paths, world_from_cam=results["camera_poses"][0].float().cpu().numpy(), K=K)


if __name__ == "__main__":
    logging.basicConfig(level="INFO")
    images, output = sys.argv[1:3]
    # Initial cameras from predict (in chunks for large scenes), LoMa matches, refinement; a COLMAP model out.
    keystone_sfm.reconstruct(images, predict, cache_dir=output).write(f"{output}/sparse")
