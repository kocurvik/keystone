"""Pi3X (https://github.com/yyfz/Pi3), optionally conditioned on known intrinsics (pi3x_calib)."""

import math

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import to_tensor

from pi3.models.pi3x import Pi3X as Pi3XModel
from pi3.utils.geometry import recover_intrinsic_from_rays_d


def load_images(image_paths, pixel_limit=255000):
    """Resize the images into one canvas of about pixel_limit pixels with the first image's aspect ratio,
    padding other aspect ratios in white. Returns the image tensor and the original-to-input transforms."""
    with Image.open(image_paths[0]) as first:
        width, height = first.size
    scale = math.sqrt(pixel_limit / (width * height))
    k, m = max(1, round(width * scale / 14)), max(1, round(height * scale / 14))
    while (k * 14) * (m * 14) > pixel_limit:
        if k > 1 and (m == 1 or k / m > width / height):
            k -= 1
        else:
            m -= 1
    target_width, target_height = k * 14, m * 14
    images, transforms = [], []
    for path in image_paths:
        with Image.open(path) as source:
            width, height = source.size
            scale = min(target_width / width, target_height / height)
            new_width, new_height = max(1, round(width * scale)), max(1, round(height * scale))
            left, top = (target_width - new_width) // 2, (target_height - new_height) // 2
            canvas = Image.new("RGB", (target_width, target_height), (255, 255, 255))
            canvas.paste(source.convert("RGB").resize((new_width, new_height), Image.Resampling.LANCZOS), (left, top))
        images.append(to_tensor(canvas))
        transforms.append([[new_width / width, 0, left], [0, new_height / height, top], [0, 0, 1]])
    return torch.stack(images), np.asarray(transforms, dtype=np.float64)


def radial_rays(intrinsics, distortion, transforms, height, width):
    """Unit camera rays (N, H, W, 3) of the input pixels through radial cameras given in original pixels."""
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    pixels = np.stack([u, v, np.ones_like(u)], axis=-1)
    rays = []
    for K, (k1, k2), transform in zip(np.asarray(intrinsics, dtype=np.float64), distortion, transforms):
        original = pixels @ np.linalg.inv(transform).T
        distorted = (original[..., :2] - K[[0, 1], [2, 2]]) / K[[0, 1], [0, 1]]
        distorted_radius = np.linalg.norm(distorted, axis=-1)
        radius = distorted_radius.copy()
        for _ in range(10):  # Newton's method on r (1 + k1 r^2 + k2 r^4) = distorted radius.
            r2 = radius**2
            radius -= (radius * (1 + k1 * r2 + k2 * r2**2) - distorted_radius) / (1 + 3 * k1 * r2 + 5 * k2 * r2**2)
        scale = np.divide(radius, distorted_radius, out=np.ones_like(radius), where=distorted_radius > 0)
        ray = np.concatenate([distorted * scale[..., None], np.ones_like(scale[..., None])], axis=-1)
        rays.append(ray / np.linalg.norm(ray, axis=-1, keepdims=True))
    return np.stack(rays).astype(np.float32)


class Pi3X:
    def __init__(self, calibrated=False):
        self.calibrated = calibrated
        self.model = Pi3XModel.from_pretrained("yyfz233/Pi3X").eval()
        if not calibrated:
            self.model.disable_multimodal()
        self.model = self.model.cuda()

    @torch.inference_mode()
    def predict(self, image_paths, intrinsics=None, distortion=None):
        """intrinsics (N, 3, 3) and distortion (N, 2), in original pixels, condition a calibrated model."""
        images, transforms = load_images(image_paths)
        known = rays = None
        if self.calibrated:
            known = torch.from_numpy((transforms @ intrinsics).astype(np.float32))[None].cuda()
            if distortion is not None and np.any(distortion):  # Pi3X takes rays for non-pinhole cameras.
                rays = torch.from_numpy(radial_rays(intrinsics, distortion, transforms, *images.shape[-2:]))[None].cuda()
        with torch.amp.autocast("cuda", dtype=torch.float16):
            results = self.model(imgs=images[None].cuda(), intrinsics=known, rays=rays)
        if known is not None:
            predicted = known[0]
        else:
            rays_d = F.normalize(results["local_points"][0], dim=-1)
            predicted = recover_intrinsic_from_rays_d(rays_d, force_center_principal_point=True)
        return results["camera_poses"][0].float().cpu().numpy(), predicted.float().cpu().numpy(), transforms
