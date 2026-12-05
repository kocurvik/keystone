"""Refine the cameras of a feed-forward result file with Keystone.

Reads <output>/<dataset>_<model>.h5 and <output>/<dataset>_matches.h5; writes
<output>/<dataset>_<model>_refined.h5 and a COLMAP model per scene in <output>/<dataset>_<model>_refined/.
--device cuda runs the PyTorch port of the refinement on the GPU (keystone/gpu); the default is the COLMAP
backend on the CPU.
"""

import argparse
import logging

import h5py

from keystone.config import load_config
from keystone.datasets import load_scenes
from keystone.io import ResultFile, write_reconstruction


LOGGER = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", required=True, help="Dataset YAML, e.g. configs/eth3d.yaml")
    parser.add_argument("--model", required=True, help="Initialization to refine, e.g. pi3x")
    parser.add_argument("--overwrite", action="store_true", help="Recompute scenes that are already saved")
    parser.add_argument("--device", default="cpu", help="cpu (COLMAP backend) or cuda (PyTorch port on the GPU)")
    args = parser.parse_args()
    if args.device == "cpu":
        from keystone.refinement import refine_scene
    else:
        from functools import partial
        from keystone.gpu.refinement import refine_scene
        refine_scene = partial(refine_scene, device=args.device)
    logging.basicConfig(level="INFO", format="%(asctime)s %(levelname)s %(message)s")
    config = load_config(args.config)
    output = config.refined_path(args.model)
    with (h5py.File(config.ff_path(args.model), "r") as ff_file, h5py.File(config.matches_path, "r") as match_file,
          ResultFile(output, dataset=config.dataset, model=f"{args.model}-refined") as result):
        for scene in load_scenes(config.root, config.scenes):
            if result.has_scene(scene) and not args.overwrite:
                continue
            LOGGER.info("Refining %s (%d images)", scene.name, len(scene.image_names))
            reconstruction, report = refine_scene(ff_file["scenes"][scene.name], match_file["scenes"][scene.name],
                                                  config.camera_model, config.shared_camera,
                                                  config.refine_principal_point)
            model_dir = output.with_suffix("") / scene.name
            model_dir.mkdir(parents=True, exist_ok=True)
            reconstruction.write_binary(model_dir)
            with result.scene(scene) as group:
                write_reconstruction(group, scene.image_names, reconstruction, report)
            LOGGER.info("%s: %d points, %.2f px mean reprojection error, %.0f s", scene.name, report["num_points"],
                        report["mean_reprojection_error"], report["refinement_seconds"])


if __name__ == "__main__":
    main()
