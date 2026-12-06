"""VGGT-Omega (https://github.com/facebookresearch/vggt-omega); the checkpoint is requested on its model page."""

import numpy as np
from PIL import Image
import torch

from vggt_omega.models import VGGTOmega as VGGTOmegaModel
from vggt_omega.utils.load_fn import load_and_preprocess_images
from vggt_omega.utils.pose_enc import encoding_to_camera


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
    def __init__(self, checkpoint="checkpoints/vggt_omega_1b_512.pt"):
        self.model = VGGTOmegaModel().eval()
        self.model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
        self.model = self.model.cuda()

    @torch.inference_mode()
    def predict(self, image_paths):
        images = load_and_preprocess_images(image_paths, mode="balanced", image_resolution=RESOLUTION).cuda()
        world_to_camera, intrinsics = encoding_to_camera(self.model(images)["pose_enc"], images.shape[-2:])
        world_to_camera = world_to_camera[0].float().cpu().numpy()
        poses = np.repeat(np.eye(4)[None], len(world_to_camera), axis=0)
        poses[:, :3, :3] = world_to_camera[:, :, :3].transpose(0, 2, 1)
        poses[:, :3, 3] = -np.einsum("nij,nj->ni", poses[:, :3, :3], world_to_camera[:, :, 3])
        sizes = []
        for path in image_paths:
            with Image.open(path) as image:
                sizes.append((image.height, image.width))
        return poses, intrinsics[0].float().cpu().numpy(), image_transforms(sizes)
