"""Keystone: refinement of camera reconstructions from any initialization by triangulation and bundle adjustment.

    import keystone
    cameras = keystone.Cameras.from_colmap("sparse/0")                     # or from any model, see examples/
    matches = keystone.match_images(image_paths)                            # LoMa, or your own matcher
    result = keystone.refine(cameras, matches, camera_model="OPENCV", camera_sharing="size")
    result.write("refined/sparse")

or in one call: keystone.reconstruct("images/", init="sparse/0", config="my.yaml").
"""

__version__ = "0.1.0"

from keystone.camera_models import CAMERA_MODELS, convert_camera, undistort_image, undistort_images
from keystone.cameras import Cameras
from keystone.matching import FeatureMatcher, Matches, PairMatcher, match_images
from keystone.options import PRESETS, ChunkingOptions, Config, MatchingOptions, RefinementOptions
from keystone.pipeline import reconstruct
from keystone.prediction import compute_descriptors, predict_in_chunks, select_pairs
from keystone.refinement import Result, refine


def __getattr__(name):
    if name == "VismatchMatcher":  # Imported on use: vismatch is an optional dependency.
        from keystone.vismatch import VismatchMatcher
        return VismatchMatcher
    raise AttributeError(f"module 'keystone' has no attribute {name!r}")


__all__ = ["CAMERA_MODELS", "Cameras", "ChunkingOptions", "Config", "FeatureMatcher", "Matches", "MatchingOptions",
           "PRESETS", "PairMatcher", "RefinementOptions", "Result", "VismatchMatcher", "compute_descriptors",
           "convert_camera", "match_images", "predict_in_chunks", "reconstruct", "refine", "select_pairs",
           "undistort_image", "undistort_images"]
