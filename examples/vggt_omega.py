"""VGGT-Omega (https://github.com/facebookresearch/vggt-omega) as the initialization of Keystone.

    pip install git+https://github.com/facebookresearch/vggt-omega.git --no-deps
    python examples/vggt_omega.py --images path/to/images --output out
    keystone --images path/to/images --init examples/vggt_omega.py:predict --output out

Request the checkpoint on https://huggingface.co/facebook/VGGT-Omega and save it as
checkpoints/vggt_omega_1b_512.pt, or give its path in KEYSTONE_VGGT_OMEGA_CHECKPOINT. The weights are for
non-commercial use only.
"""

import os

import numpy as np
from PIL import Image
import torch

from vggt_omega.models import VGGTOmega as VGGTOmegaModel
from vggt_omega.utils.load_fn import load_and_preprocess_images
from vggt_omega.utils.pose_enc import encoding_to_camera

import keystone
import keystone.cli


RESOLUTION = 512  # About 512 x 512 pixels per image.


def image_transforms(sizes):
    """Original-to-input pixel transforms of the "balanced" preprocessing: crop aspect ratios beyond 2:1,
    resize to about RESOLUTION squared pixels in multiples of the patch size 16, pad to the largest image.
    sizes: (N, 2) heights and widths."""
    sizes = np.asarray(sizes, dtype=np.float64)
    cropped = sizes.copy()
    cropped[:, 1] = np.minimum(sizes[:, 1], np.maximum(1, np.round(sizes[:, 0] * 2)))
    cropped[:, 0] = np.minimum(sizes[:, 0], np.maximum(1, np.round(sizes[:, 1] * 2)))
    width_patches = np.sqrt((RESOLUTION // 16) ** 2 * cropped[:, 1] / cropped[:, 0])
    height_patches = (RESOLUTION // 16) ** 2 / width_patches
    resized = np.maximum(1, np.round(np.column_stack([height_patches, width_patches]))).astype(int) * 16
    scales = resized / cropped
    offsets = (resized.max(axis=0) - resized) // 2 - (sizes - cropped) // 2 * scales
    transforms = np.repeat(np.eye(3)[None], len(sizes), axis=0)
    transforms[:, 0, 0], transforms[:, 1, 1] = scales[:, 1], scales[:, 0]
    transforms[:, 0, 2], transforms[:, 1, 2] = offsets[:, 1], offsets[:, 0]
    return transforms


class VGGTOmega:
    def __init__(self, checkpoint=None):
        """checkpoint: path of vggt_omega_1b_512.pt (requested on https://huggingface.co/facebook/VGGT-Omega);
        default $KEYSTONE_VGGT_OMEGA_CHECKPOINT, else checkpoints/vggt_omega_1b_512.pt."""
        checkpoint = checkpoint or os.environ.get("KEYSTONE_VGGT_OMEGA_CHECKPOINT", "checkpoints/vggt_omega_1b_512.pt")
        if not os.path.isfile(checkpoint):
            raise FileNotFoundError(f"VGGT-Omega checkpoint {checkpoint} not found: request access on "
                                    "https://huggingface.co/facebook/VGGT-Omega and pass its path as checkpoint "
                                    "or in KEYSTONE_VGGT_OMEGA_CHECKPOINT")
        self.model = VGGTOmegaModel().eval()
        self.model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
        self.model = self.model.cuda()

    @torch.inference_mode()
    def __call__(self, image_paths):
        """keystone.Cameras of the images."""
        images = load_and_preprocess_images([str(path) for path in image_paths], mode="balanced",
                                            image_resolution=RESOLUTION).cuda()
        cam_from_world, K = encoding_to_camera(self.model(images)["pose_enc"], images.shape[-2:])
        sizes = []
        for path in image_paths:
            with Image.open(path) as image:
                sizes.append((image.height, image.width))
        K = np.linalg.solve(image_transforms(sizes), K[0].float().cpu().numpy())  # To original pixels.
        # VGGT-Omega: world-to-camera, OpenCV axes.
        return keystone.Cameras(image_paths, cam_from_world=cam_from_world[0].float().cpu().numpy(), K=K)


MODEL = None


def predict(image_paths):
    """VGGT-Omega cameras of a list of images, for keystone --init examples/vggt_omega.py:predict."""
    global MODEL
    MODEL = MODEL or VGGTOmega()
    return MODEL(image_paths)


if __name__ == "__main__":
    keystone.cli.main(init=predict)  # The options of the keystone command, with VGGT-Omega as --init.
