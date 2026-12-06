"""LoMa-B keypoints and matches (https://github.com/davnords/LoMa), the default matcher of Keystone."""

import numpy as np
import torch

from loma import LoMa as LoMaModel
from loma.loma import LoMaB, filter_matches, to_pixel_coords


class LoMa:
    """A Matcher (see keystone_sfm.matching) with LoMa-B."""

    def __init__(self, num_keypoints=4096):
        self.num_keypoints = num_keypoints
        self.model = LoMaModel(LoMaB()).eval()

    @torch.inference_mode()
    def extract(self, path):
        """Keypoints in pixels (K, 2), and the normalized keypoints and descriptors for match()."""
        keypoints, descriptors, height, width = self.model.detect_and_describe(
            str(path), num_keypoints=self.num_keypoints)
        pixels = to_pixel_coords(keypoints[0], height, width).cpu().numpy().astype(np.float32)
        return pixels, (keypoints.cpu(), descriptors.cpu())

    @torch.inference_mode()
    def match(self, features1, features2):
        """Matched keypoint indices (M, 2) of two images."""
        (keypoints1, descriptors1), (keypoints2, descriptors2) = features1, features2
        scores = self.model(keypoints1, keypoints2, descriptors1, descriptors2)["scores"]
        indices = filter_matches(scores, self.model.cfg.filter_threshold)[0][0].cpu()
        return torch.stack([torch.where(indices >= 0)[0], indices[indices >= 0]], dim=-1).numpy().astype(np.uint32)
