"""Keypoints and matches of a scene, from LoMa or any other matcher.

Keypoints are xy in original image pixels, with (0, 0) at the top-left corner of the image (the convention
of COLMAP: the center of the top-left pixel is (0.5, 0.5)).

Two kinds of matchers plug into match_images():
- feature matchers (LoMa, the default): extract(path) once per image, match(features1, features2) per pair;
- pair matchers (vismatch, dense matchers): match_pair(path1, path2) returns matched coordinates of a pair;
  the coordinates of every image are merged into keypoints (within MatchingOptions.merge_radius).
"""

from itertools import combinations
import logging
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import h5py
import numpy as np
from PIL import Image

from keystone_sfm.options import MatchingOptions, options as make_options


LOGGER = logging.getLogger(__name__)


class Matches:
    """Keypoints of every image and the matches of image pairs.

    image_names: one name per image (the same names as in the Cameras).
    image_sizes: (N, 2) height and width of every image in pixels.
    keypoints: per image, (K, 2) xy in original pixels.
    pairs: {(i, j): (M, 2) indices into keypoints[i] and keypoints[j]} for image indices i < j. The matches
        need not be verified: the refinement verifies them with RANSAC.
    image_paths: optional, the image files (for camera_sharing "exif").
    """

    def __init__(self, image_names, image_sizes, keypoints, pairs, image_paths=None):
        self.image_names = tuple(str(name) for name in image_names)
        self.image_sizes = np.asarray(image_sizes, dtype=np.int64).reshape(-1, 2)
        self.keypoints = [np.asarray(points, dtype=np.float64).reshape(-1, 2) for points in keypoints]
        self.image_paths = None if image_paths is None else [Path(path) for path in image_paths]
        count = len(self.image_names)
        if len(set(self.image_names)) != count:
            raise ValueError("Image names are not unique")
        if len(self.image_sizes) != count or len(self.keypoints) != count:
            raise ValueError(f"Expected image sizes and keypoints for N = {count} images")
        merged = {}
        for (i, j), indices in pairs.items():
            i, j = int(i), int(j)
            indices = np.asarray(indices, dtype=np.int64).reshape(-1, 2)
            if i > j:
                i, j, indices = j, i, indices[:, ::-1]
            if i == j or not 0 <= i < count or j >= count:
                raise ValueError(f"Invalid image pair ({i}, {j})")
            if len(indices) and ((indices < 0).any() or indices[:, 0].max() >= len(self.keypoints[i])
                                 or indices[:, 1].max() >= len(self.keypoints[j])):
                raise ValueError(f"Match indices of pair ({i}, {j}) out of range")
            merged[i, j] = np.concatenate([merged[i, j], indices]) if (i, j) in merged else indices
        self.pairs = dict(sorted(merged.items()))

    def __len__(self):
        return len(self.image_names)

    def __repr__(self):
        return (f"Matches({len(self)} images, {len(self.pairs)} pairs, "
                f"{sum(map(len, self.pairs.values()))} matches)")

    @classmethod
    def from_named(cls, keypoints, matches, image_sizes):
        """Matches keyed by image names.

        keypoints: {name: (K, 2)}; matches: {(name1, name2): (M, 2)}; image_sizes: {name: (height, width)},
        or a folder to read the sizes from (the names are paths relative to it).
        """
        names = tuple(keypoints)
        paths = None
        if isinstance(image_sizes, (str, Path)):
            paths = [Path(image_sizes) / name for name in names]
            image_sizes = {name: read_image_size(path) for name, path in zip(names, paths)}
        index = {name: row for row, name in enumerate(names)}
        pairs = {(index[a], index[b]): value for (a, b), value in matches.items()}
        return cls(names, [image_sizes[name] for name in names], [keypoints[name] for name in names], pairs, paths)

    @classmethod
    def load(cls, source):
        """Matches from an HDF5 file (or group) written by save()."""
        if isinstance(source, (str, Path)):
            with h5py.File(source, "r") as file:
                return cls.load(file)
        names = tuple(source["image_names"].asstr()[:])
        keypoints = [np.asarray(source[f"features/{index}/feats"]) for index in range(len(names))]
        pairs = {tuple(map(int, pair.attrs["image_indices"])): np.asarray(pair["matches"])
                 for pair in source["matches"].values()} if "matches" in source else {}
        paths = list(source["image_paths"].asstr()[:]) if "image_paths" in source else None
        return cls(names, np.asarray(source["original_image_sizes"]), keypoints, pairs, paths)

    def save(self, target):
        """Write the matches to an HDF5 file (path) or into an h5py group."""
        if isinstance(target, (str, Path)):
            Path(target).parent.mkdir(parents=True, exist_ok=True)
            with h5py.File(target, "w") as file:
                return self.save(file)
        target.create_dataset("image_names", data=self.image_names, dtype=h5py.string_dtype("utf-8"))
        target.create_dataset("original_image_sizes", data=self.image_sizes, dtype="int32")
        if self.image_paths is not None:
            target.create_dataset("image_paths", data=[str(path) for path in self.image_paths],
                                  dtype=h5py.string_dtype("utf-8"))
        for index, points in enumerate(self.keypoints):
            target.create_dataset(f"features/{index}/feats", data=points.astype(np.float32), compression="lzf")
        target.require_group("matches")
        for (i, j), indices in self.pairs.items():
            pair = target.create_group(f"matches/{i}_{j}")
            pair.attrs["image_indices"] = (i, j)
            pair.create_dataset("matches", data=indices.astype(np.uint32), compression="lzf")


@runtime_checkable
class FeatureMatcher(Protocol):
    """A matcher that extracts features once per image (LoMa, the default)."""

    def extract(self, path: Path) -> tuple[np.ndarray, Any]:
        """Keypoints (K, 2) in original pixels, and whatever match() needs about the image (descriptors)."""

    def match(self, features1: Any, features2: Any) -> np.ndarray:
        """Matched keypoint indices (M, 2) of two images, from the second values returned by extract()."""


@runtime_checkable
class PairMatcher(Protocol):
    """A matcher that matches image pairs directly (vismatch, dense matchers)."""

    def match_pair(self, path1: Path, path2: Path) -> tuple[np.ndarray, np.ndarray]:
        """Matched coordinates (M, 2) in the first and in the second image, in original pixels."""


def read_image_size(path):
    """(height, width) of an image file."""
    with Image.open(path) as image:
        return image.height, image.width


def all_pairs(count):
    return list(combinations(range(count), 2))


def create_matcher(options=None, device="cuda"):
    """The matcher of MatchingOptions: LoMa-B, or a vismatch matcher for "vismatch:<name>"."""
    options = make_options(MatchingOptions, options)
    if options.matcher == "loma":
        from keystone_sfm.models.loma import LoMa
        return LoMa(num_keypoints=options.num_keypoints)
    from keystone_sfm.vismatch import VismatchMatcher
    return VismatchMatcher(options.matcher.removeprefix("vismatch:"), device=device, resize=options.resize,
                           max_num_keypoints=options.num_keypoints)


def merge_keypoints(coordinates, radius):
    """Keypoints of one image from matched coordinates of several pairs: coordinates in the same cell of a
    grid of the given size are merged into their mean. Returns the keypoints and, per input array, the
    keypoint index of every coordinate."""
    if not coordinates:
        return np.zeros((0, 2)), []
    stacked = np.concatenate(coordinates)
    cells, inverse = np.unique(np.floor(stacked / radius).astype(np.int64), axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    keypoints = np.zeros((len(cells), 2))
    np.add.at(keypoints, inverse, stacked)
    keypoints /= np.bincount(inverse, minlength=len(cells))[:, None]
    return keypoints, np.split(inverse, np.cumsum([len(c) for c in coordinates])[:-1])


def match_images(image_paths, pairs=None, matcher=None, image_names=None, options=None):
    """Keypoints of every image and the matches of the image pairs.

    pairs: (i, j) index pairs to match; default all pairs (see keystone_sfm.select_pairs for large scenes).
    matcher: a FeatureMatcher or a PairMatcher; default from options (LoMa-B).
    image_names: default the file names.
    options: MatchingOptions or a dict of them.
    """
    options = make_options(MatchingOptions, options)
    image_paths = [Path(path) for path in image_paths]
    matcher = matcher if matcher is not None else create_matcher(options)
    pairs = all_pairs(len(image_paths)) if pairs is None else sorted({tuple(sorted(map(int, p))) for p in pairs})
    names = tuple(image_names) if image_names is not None else tuple(path.name for path in image_paths)
    sizes = [read_image_size(path) for path in image_paths]
    if isinstance(matcher, FeatureMatcher):
        LOGGER.info("Extracting keypoints of %d images", len(image_paths))
        keypoints, features = [], []
        for path in image_paths:
            points, extra = matcher.extract(path)
            keypoints.append(np.asarray(points, dtype=np.float64))
            features.append(extra)
        LOGGER.info("Matching %d image pairs", len(pairs))
        matches = {(i, j): matcher.match(features[i], features[j]) for i, j in pairs}
        return Matches(names, sizes, keypoints, matches, image_paths)
    if not isinstance(matcher, PairMatcher):
        raise TypeError("matcher must have extract() and match(), or match_pair()")
    LOGGER.info("Matching %d image pairs", len(pairs))
    coordinates = [[] for _ in image_paths]  # Per image: (pair number, side, coordinates).
    for number, (i, j) in enumerate(pairs):
        points1, points2 = matcher.match_pair(image_paths[i], image_paths[j])
        coordinates[i].append((number, 0, np.asarray(points1, dtype=np.float64).reshape(-1, 2)))
        coordinates[j].append((number, 1, np.asarray(points2, dtype=np.float64).reshape(-1, 2)))
    keypoints, indices = [], {}
    for image, entries in enumerate(coordinates):
        points, assigned = merge_keypoints([entry[2] for entry in entries], options.merge_radius)
        keypoints.append(points)
        for (number, side, _), index in zip(entries, assigned):
            indices[number, side] = index
    matches = {(i, j): np.unique(np.column_stack([indices[number, 0], indices[number, 1]]), axis=0)
               for number, (i, j) in enumerate(pairs)}
    return Matches(names, sizes, keypoints, matches, image_paths)
