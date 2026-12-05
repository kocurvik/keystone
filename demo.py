"""Refine the cameras of your own images, end to end: initialization, matching, refinement.

    python demo.py --images path/to/images --output path/to/output --init pi3x
    python demo.py --images path/to/images --output path/to/output --init path/to/sparse/0

--init is a feed-forward model (pi3x, dvlt, vggt_omega, vggt_mu, solv3r) or the COLMAP model of another method for the same
images. The refined COLMAP model is written to <output>/sparse. The initial cameras and the matches are kept
in <output> and reused when the script runs again; delete them to recompute.

More than 60 images are predicted in chunks and matched in selected pairs; --layout says how the images
relate: sequence (a video, frames in name order), sessions (several videos, images named
<session>_<timestamp>.<ext>) or retrieval (unordered photos).
"""

import argparse
import logging
from pathlib import Path

import h5py
import numpy as np
import pycolmap

from convert_colmap_model import read_model
from keystone.config import Config
from keystone.datasets import read_scene
from keystone.io import ResultFile, write_cameras
from keystone.models import create_model
from keystone.models.loma import LoMa
from keystone.refinement import refine_scene
from run_ff import predict_scene
from run_matching import match_scene, scene_pairs


LOGGER = logging.getLogger(__name__)
MODELS = ("pi3x", "dvlt", "vggt_omega", "vggt_mu", "solv3r")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", required=True, type=Path, help="Folder with the images")
    parser.add_argument("--output", required=True, type=Path, help="Folder for the results")
    parser.add_argument("--init", default="pi3x", help=f"One of {', '.join(MODELS)}, or the path of a COLMAP model")
    parser.add_argument("--camera-model", default="PINHOLE", choices=["PINHOLE", "SIMPLE_PINHOLE", "RADIAL"],
                        help="RADIAL adds two distortion coefficients")
    parser.add_argument("--shared-camera", action="store_true",
                        help="All images of one size come from one camera (default: one camera per image)")
    parser.add_argument("--fix-principal-point", action="store_true",
                        help="With --shared-camera: do not refine the principal point (poorly constrained when "
                             "the camera mostly moves forward, as in many videos)")
    parser.add_argument("--calibrated", action="store_true",
                        help="Keep the intrinsics of the COLMAP model in --init fixed")
    parser.add_argument("--layout", default="retrieval", choices=["sequence", "sessions", "retrieval"],
                        help="How more than 60 images are split into chunks")
    args = parser.parse_args()
    logging.basicConfig(level="INFO", format="%(asctime)s %(levelname)s %(message)s")

    name = args.init if args.init in MODELS else "colmap"
    config = Config(dataset="demo", root=args.images, output=args.output, camera_model=args.camera_model,
                    shared_camera=args.shared_camera, chunk_layout=args.layout,
                    refine_principal_point=False if args.fix_principal_point else None)
    scene = read_scene("scene", args.images)

    with ResultFile(config.ff_path(name), dataset=config.dataset, model=name) as result:
        if not result.has_scene(scene):
            if name == "colmap":
                LOGGER.info("Reading the initial cameras of %d images from %s", len(scene.image_names), args.init)
                poses, intrinsics, distortion = read_model(scene, pycolmap.Reconstruction(args.init))
                transforms, calibration = None, (np.nan_to_num(intrinsics), distortion) if args.calibrated else None
            else:
                LOGGER.info("Predicting the cameras of %d images with %s", len(scene.image_names), name)
                poses, intrinsics, transforms = predict_scene(create_model(name), config, scene)
                calibration = None
            with result.scene(scene) as group:
                write_cameras(group, poses, intrinsics, scene.image_sizes, transforms, calibration,
                              source="colmap" if name == "colmap" else "feed-forward")

    with ResultFile(config.matches_path, dataset=config.dataset, model="LoMaB") as result:
        if not result.has_scene(scene):
            pairs = scene_pairs(config, scene)
            LOGGER.info("Matching %d image pairs", len(pairs))
            with result.scene(scene) as group:
                match_scene(LoMa(), scene, group, pairs)

    LOGGER.info("Refining the cameras")
    with h5py.File(config.ff_path(name)) as cameras, h5py.File(config.matches_path) as matches:
        reconstruction, report = refine_scene(cameras["scenes/scene"], matches["scenes/scene"], config.camera_model,
                                              config.shared_camera, config.refine_principal_point)
    model_dir = args.output / "sparse"
    model_dir.mkdir(parents=True, exist_ok=True)
    reconstruction.write_binary(model_dir)
    if not report["refined"]:
        LOGGER.warning("The refinement left no 3D points: %s holds the initial cameras", model_dir)
    LOGGER.info("%d of %d images, %d points, %.2f px mean reprojection error: %s", reconstruction.num_reg_images(),
                len(scene.image_names), report["num_points"], report["mean_reprojection_error"], model_dir)


if __name__ == "__main__":
    main()
