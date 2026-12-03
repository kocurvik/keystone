"""Pi3X (https://github.com/yyfz/Pi3) as the initialization of Keystone, optionally conditioned on known cameras.

    pip install git+https://github.com/yyfz/Pi3.git --no-deps
    python examples/pi3x.py --images path/to/images --output out
    keystone --images path/to/images --init examples/pi3x.py:predict --output out

The weights download on first use; they are for non-commercial use only.
"""

import math

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import to_tensor

from pi3.models.pi3x import Pi3X as Pi3XModel
from pi3.utils.geometry import recover_intrinsic_from_rays_d

import keystone
import keystone.cli
from keystone.camera_models import has_distortion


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


def camera_rays(cameras, transforms, height, width):
    """Unit camera rays (N, H, W, 3) of the input pixels through COLMAP cameras given in original pixels."""
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    pixels = np.stack([u, v, np.ones_like(u)], axis=-1).reshape(-1, 3)
    rays = []
    for camera, transform in zip(cameras, transforms):
        original = pixels @ np.linalg.inv(transform).T
        ray = np.asarray(camera.cam_ray_from_img(original[:, :2] / original[:, 2:]), dtype=np.float64)
        ray = np.nan_to_num(ray.reshape(-1, 3), nan=0.0)
        rays.append((ray / np.maximum(np.linalg.norm(ray, axis=-1, keepdims=True), 1e-12)).reshape(height, width, 3))
    return np.stack(rays).astype(np.float32)


class Pi3X:
    def __init__(self, calibrated=False):
        self.calibrated = calibrated
        self.model = Pi3XModel.from_pretrained("yyfz233/Pi3X").eval()
        if not calibrated:
            self.model.disable_multimodal()
        self.model = self.model.cuda()

    @torch.inference_mode()
    def __call__(self, image_paths, cameras=None):
        """keystone.Cameras of the images. cameras: one pycolmap.Camera per image (original pixels), for the
        calibrated model; the returned cameras are these, fixed."""
        images, transforms = load_images(image_paths)
        known = rays = None
        if self.calibrated:
            if cameras is None:
                raise ValueError("The calibrated Pi3X needs the known cameras")
            intrinsics = np.stack([camera.calibration_matrix() for camera in cameras])
            known = torch.from_numpy((transforms @ intrinsics).astype(np.float32))[None].cuda()
            if any(has_distortion(camera) for camera in cameras):  # Pi3X takes rays for non-pinhole cameras.
                rays = torch.from_numpy(camera_rays(cameras, transforms, *images.shape[-2:]))[None].cuda()
        with torch.amp.autocast("cuda", dtype=torch.float16):
            results = self.model(imgs=images[None].cuda(), intrinsics=known, rays=rays)
        world_from_cam = results["camera_poses"][0].float().cpu().numpy()  # Pi3X: camera-to-world, OpenCV axes.
        if known is not None:
            return keystone.Cameras(image_paths, world_from_cam=world_from_cam, cameras=cameras, fixed=True)
        rays_d = F.normalize(results["local_points"][0], dim=-1)
        K = recover_intrinsic_from_rays_d(rays_d, force_center_principal_point=True).float().cpu().numpy()
        K = np.linalg.solve(transforms, K)  # Model-input pixels to original pixels.
        return keystone.Cameras(image_paths, world_from_cam=world_from_cam, K=K)


MODEL = None


def predict(image_paths):
    """Pi3X cameras of a list of images, for keystone --init examples/pi3x.py:predict."""
    global MODEL
    MODEL = MODEL or Pi3X()
    return MODEL(image_paths)


if __name__ == "__main__":
    keystone.cli.main(init=predict)  # The options of the keystone command, with Pi3X as --init.
