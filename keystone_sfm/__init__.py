"""Keystone: refinement of camera reconstructions from any initialization by triangulation and bundle adjustment.

    import keystone_sfm
    cameras = keystone_sfm.Cameras.from_colmap("sparse/0")                     # or Cameras(...) from any model
    matches = keystone_sfm.match_images(image_paths)                            # LoMa, or your own matcher
    result = keystone_sfm.refine(cameras, matches, camera_model="OPENCV", camera_sharing="size")
    result.write("refined/sparse")

or in one call: keystone_sfm.reconstruct("images/", init="sparse/0", config="my.yaml"); init="pi3x" starts from Pi3X.
"""

__version__ = "0.2.0"

from keystone_sfm.camera_models import CAMERA_MODELS, convert_camera, undistort_image, undistort_images
from keystone_sfm.cameras import Cameras
from keystone_sfm.matching import FeatureMatcher, Matches, PairMatcher, match_images
from keystone_sfm.options import PRESETS, ChunkingOptions, Config, MatchingOptions, RefinementOptions
from keystone_sfm.pipeline import reconstruct
from keystone_sfm.prediction import compute_descriptors, predict_in_chunks, select_pairs
from keystone_sfm.refinement import Result, refine


def __getattr__(name):
    if name == "VismatchMatcher":  # Imported on use: vismatch is an optional dependency.
        from keystone_sfm.vismatch import VismatchMatcher
        return VismatchMatcher
    raise AttributeError(f"module 'keystone_sfm' has no attribute {name!r}")


__all__ = ["CAMERA_MODELS", "Cameras", "ChunkingOptions", "Config", "FeatureMatcher", "Matches", "MatchingOptions",
           "PRESETS", "PairMatcher", "RefinementOptions", "Result", "VismatchMatcher", "compute_descriptors",
           "convert_camera", "match_images", "predict_in_chunks", "reconstruct", "refine", "select_pairs",
           "undistort_image", "undistort_images"]
