"""Solv3R (https://github.com/ubc-vision/solv3r); the weights download on first use.

Offline (solv3r): all images of a scene are solved together with 16 calls of the looped block, and the cameras are
fitted to the predicted rays, as in Solv3R's offline benchmark. Streaming (solv3r_streaming): the frames of a video
are pushed one at a time with the L8 setting, and every frame keeps the camera it got on arrival, as in Solv3R's
streaming benchmark.

Images are resized to Solv3R's size (long side 504, sides multiples of 14). Images of another shape are centered on
a canvas of the largest size instead of being stretched, and the padding is left out of the ray fit.
"""

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from solv3r import Solv3R as Solv3RModel, cameras_from_rays, run_stream
from solv3r.images import model_size, resize

CALLS = 16  # Offline: calls of the looped block.
STREAMING_PRESET = "L8"


class SceneImages:
    """The images of a scene at Solv3R's sizes, padded to a common canvas."""

    def __init__(self, image_paths):
        self.paths = list(image_paths)
        self.sizes = []  # (height, width) of the original images
        for path in self.paths:
            with Image.open(path) as image:
                self.sizes.append((image.height, image.width))
        self.model_sizes = [model_size(*size) for size in self.sizes]
        self.height = max(size[0] for size in self.model_sizes)
        self.width = max(size[1] for size in self.model_sizes)

    def offsets(self, index):
        height, width = self.model_sizes[index]
        return (self.height - height) // 2, (self.width - width) // 2

    def load(self, index):
        """One image (3, H, W) in [0, 1] on the canvas."""
        with Image.open(self.paths[index]) as image:
            pixels = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1).float() / 255
        pixels = resize(pixels[None], self.model_sizes[index])[0]
        top, left = self.offsets(index)
        return F.pad(pixels, (left, self.width - pixels.shape[2] - left, top, self.height - pixels.shape[1] - top))

    def fit_weights(self):
        """(N, H, W) ray-fit weights: 0 on the padding and on the pixel next to it."""
        valid = torch.zeros(len(self.paths), self.height, self.width)
        for index, (height, width) in enumerate(self.model_sizes):
            top, left = self.offsets(index)
            valid[index, top:top + height, left:left + width] = 1
        return 1 - F.max_pool2d(1 - valid[:, None], 3, stride=1, padding=1)[:, 0]

    def transforms(self):
        """(N, 3, 3) maps from original pixels to canvas pixels."""
        transforms = np.repeat(np.eye(3)[None], len(self.paths), axis=0)
        for index, ((height, width), (model_height, model_width)) in enumerate(zip(self.sizes, self.model_sizes)):
            top, left = self.offsets(index)
            transforms[index, 0, 0], transforms[index, 1, 1] = model_width / width, model_height / height
            transforms[index, 0, 2], transforms[index, 1, 2] = left, top
        return transforms


class Solv3R:
    def __init__(self, streaming=False):
        self.model = Solv3RModel.from_pretrained()
        self.streaming = streaming

    @torch.inference_mode()
    def predict(self, image_paths):
        images = SceneImages(image_paths)
        if self.streaming:
            result = run_stream(self.model, (images.load(index) for index in range(len(image_paths))),
                                STREAMING_PRESET)
            poses, intrinsics = result.c2w, result.intrinsics
        else:
            pixels = torch.stack([images.load(index) for index in range(len(image_paths))])
            context = self.model.encode(pixels)
            prediction = self.model.decode(self.model.solve(context, CALLS), context)
            poses, intrinsics = cameras_from_rays(prediction["rays"], images.fit_weights().to(self.model.device))
            poses, intrinsics = poses.double().cpu().numpy(), intrinsics.double().cpu().numpy()
        return np.asarray(poses, dtype=np.float64), np.asarray(intrinsics, dtype=np.float32), images.transforms()
