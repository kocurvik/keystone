"""DVLT (https://huggingface.co/nvidia/dvlt) as the initialization of Keystone.

    pip install git+https://github.com/nv-tlabs/dvlt.git --no-deps
    pip install accelerate hydra-core omegaconf pydantic open3d plotly
    python examples/dvlt.py --images path/to/images --output out
    keystone --images path/to/images --init examples/dvlt.py:predict --output out

The weights download on first use; they are for non-commercial use only.
"""

from accelerate import Accelerator
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from dvlt.common.amp import force_fp32
from dvlt.common.rays import rays_to_pose
from dvlt.model.dvlt.model import DVLT as DVLTModel
from dvlt.util.preprocess import preprocess_images

import keystone
import keystone.cli


class CameraModel(DVLTModel):
    """DVLT returning only its cameras, fitted to the rays of real image pixels (not of the padding)."""

    @force_fp32
    def _postprocess_predictions(self, batch, predictions):
        valid = batch["gradio_valid_pixels"]
        # The pose fit samples rays bilinearly: also drop the pixels next to the padding.
        near_padding = F.max_pool2d((~valid).float().flatten(0, 1)[:, None], 3, stride=1, padding=1)
        confidence = predictions["depth_conf"].float()
        weights = confidence if self.use_depth_conf_for_pose else torch.ones_like(confidence)
        weights = weights.masked_fill((near_padding[:, 0] > 0).reshape_as(valid), 0)
        height, width = batch["images"].shape[-2:]
        return rays_to_pose(predictions["rays"].float(), weights, height, width, self.patch_size)


def image_transforms(sizes):
    """Original-to-input pixel transforms of DVLT's preprocessing: resize the longer side to 504, crop to
    a multiple of the patch size 14, pad to the largest image. sizes: (N, 2) heights and widths."""
    sizes = np.asarray(sizes, dtype=np.float64)
    resized = np.round(sizes * (504 / sizes.max(axis=1))[:, None]).astype(int)
    cropped = np.maximum(14, resized // 14 * 14)
    offsets = (cropped.max(axis=0) - cropped) // 2 - (resized - cropped) // 2
    scales = resized / sizes
    transforms = np.repeat(np.eye(3)[None], len(sizes), axis=0)
    transforms[:, 0, 0], transforms[:, 1, 1] = scales[:, 1], scales[:, 0]
    transforms[:, 0, 2], transforms[:, 1, 2] = offsets[:, 1], offsets[:, 0]
    return transforms


class DVLT:
    def __init__(self):
        self.accelerator = Accelerator(mixed_precision="bf16")
        self.model = CameraModel(img_size=504, decode_chunk_size=8)
        self.model.load_pretrained("nvidia/dvlt", strict=True)
        self.model.setup_test(self.accelerator)

    @torch.inference_mode()
    def __call__(self, image_paths):
        """keystone.Cameras of the images."""
        frames = []
        for path in image_paths:
            with Image.open(path) as image:
                frames.append(image.convert("RGB"))
        batch = preprocess_images(frames, img_size=504, patch_size=14, device=self.accelerator.device)
        with self.accelerator.autocast():
            poses, intrinsics = self.model.predict(batch, self.accelerator)
        sizes = [(frame.height, frame.width) for frame in frames]
        K = np.linalg.solve(image_transforms(sizes), intrinsics[0].float().cpu().numpy())  # To original pixels.
        # DVLT: camera-to-world, OpenCV axes.
        return keystone.Cameras(image_paths, world_from_cam=poses[0][:, :3].float().cpu().numpy(), K=K)


MODEL = None


def predict(image_paths):
    """DVLT cameras of a list of images, for keystone --init examples/dvlt.py:predict."""
    global MODEL
    MODEL = MODEL or DVLT()
    return MODEL(image_paths)


if __name__ == "__main__":
    keystone.cli.main(init=predict)  # The options of the keystone command, with DVLT as --init.
