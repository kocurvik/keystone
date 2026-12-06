"""Matchers of vismatch (https://github.com/gmberton/vismatch) as Keystone pair matchers.

    pip install keystone_sfm[vismatch]
    matches = keystone_sfm.match_images(paths, matcher=keystone_sfm.VismatchMatcher("superpoint-lightglue", resize=1024))

vismatch's own homography RANSAC is switched off (Keystone verifies the matches with an epipolar model) and
the matched coordinates are scaled back to the original image pixels.
"""

from PIL import Image
import numpy as np


class VismatchMatcher:
    """A PairMatcher (see keystone_sfm.matching) with a vismatch matcher.

    name: a vismatch matcher name (vismatch.available_models), e.g. "superpoint-lightglue", "roma", "loma".
    resize: long side in pixels of the images given to the matcher; None for the original size.
    kwargs go to vismatch.get_matcher.
    """

    def __init__(self, name, device="cuda", resize=None, max_num_keypoints=4096, **kwargs):
        try:
            from vismatch import get_matcher
        except ModuleNotFoundError as error:
            raise ModuleNotFoundError("The vismatch matchers need vismatch: pip install keystone_sfm[vismatch]") \
                from error
        self.name = name
        self.resize = resize
        self.matcher = get_matcher(name, device=device, max_num_keypoints=max_num_keypoints, **kwargs)
        self.matcher.skip_ransac = True

    def load(self, path):
        """The image as the matcher takes it, and the scale (x, y) from its pixels to the original pixels."""
        with Image.open(path) as image:
            width, height = image.size
        if self.resize is None:
            return self.matcher.load_image(str(path)), np.array([1.0, 1.0])
        scale = self.resize / max(width, height)
        size = max(1, round(height * scale)), max(1, round(width * scale))
        return self.matcher.load_image(str(path), resize=size), np.array([width / size[1], height / size[0]])

    def match_pair(self, path1, path2):
        image1, scale1 = self.load(path1)
        image2, scale2 = self.load(path2)
        result = self.matcher(image1, image2)
        points1 = np.asarray(result["matched_kpts0"], dtype=np.float64).reshape(-1, 2)
        points2 = np.asarray(result["matched_kpts1"], dtype=np.float64).reshape(-1, 2)
        return points1 * scale1, points2 * scale2
