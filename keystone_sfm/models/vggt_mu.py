"""VGGT-μ (https://github.com/davnords/vggt-mu); the weights download on first use."""

import numpy as np
from PIL import Image
import torch

from vggtmu import VGGTMu as VGGTMuModel, load_images
from vggtmu.io import input_transform


class VGGTMu:
    def __init__(self):
        self.model = VGGTMuModel.from_pretrained().cuda()

    @torch.inference_mode()
    def predict(self, image_paths):
        images = load_images(image_paths).cuda()  # Long side 256, aspect ratios cropped to [1:2, 2:1].
        output = self.model.predict(images)
        world_to_camera = output["extrinsics"][0].double().cpu().numpy()
        poses = np.repeat(np.eye(4)[None], len(world_to_camera), axis=0)
        poses[:, :3, :3] = world_to_camera[:, :, :3].transpose(0, 2, 1)
        poses[:, :3, 3] = -np.einsum("nij,nj->ni", poses[:, :3, :3], world_to_camera[:, :, 3])
        transforms = []
        for path in image_paths:
            with Image.open(path) as image:
                transforms.append(input_transform(image.size, images.shape[-2:]))
        return poses, output["intrinsics"][0].float().cpu().numpy(), np.stack(transforms)
