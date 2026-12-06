"""Refine the cameras of a feed-forward result file with Keystone (keystone_sfm.refine).

Reads <output>/<dataset>_<model>.h5 and <output>/<dataset>_matches.h5; writes
<output>/<dataset>_<model>_refined.h5 and a COLMAP model per scene in <output>/<dataset>_<model>_refined/.
--device cuda refines on the GPU (keystone_sfm/gpu); the default is the COLMAP backend on the CPU.
"""

import argparse
import logging

import h5py

import keystone_sfm
from benchmark.config import load_config
from benchmark.datasets import load_scenes
from benchmark.inputs import scene_inputs
from benchmark.io import ResultFile, write_reconstruction


LOGGER = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", required=True, help="Dataset YAML, e.g. paper/configs/eth3d.yaml")
    parser.add_argument("--model", required=True, help="Initialization to refine, e.g. pi3x")
    parser.add_argument("--overwrite", action="store_true", help="Recompute scenes that are already saved")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"],
                        help="cpu (COLMAP backend) or cuda (GPU backend)")
    args = parser.parse_args()
    logging.basicConfig(level="INFO", format="%(asctime)s %(levelname)s %(message)s")
    config = load_config(args.config)
    output = config.refined_path(args.model)
    backend = "gpu" if args.device == "cuda" else "cpu"
    with (h5py.File(config.ff_path(args.model), "r") as ff_file, h5py.File(config.matches_path, "r") as match_file,
          ResultFile(output, dataset=config.dataset, model=f"{args.model}-refined") as result):
        for scene in load_scenes(config.root, config.scenes):
            if result.has_scene(scene) and not args.overwrite:
                continue
            LOGGER.info("Refining %s (%d images)", scene.name, len(scene.image_names))
            cameras, matches, options = scene_inputs(ff_file["scenes"][scene.name], match_file["scenes"][scene.name],
                                                     config, backend)
            refined = keystone_sfm.refine(cameras, matches, options)
            report = refined.report
            model_dir = output.with_suffix("") / scene.name
            refined.write(model_dir)
            with result.scene(scene) as group:
                write_reconstruction(group, scene.image_names, refined.reconstruction, report)
            LOGGER.info("%s: %d points, %.2f px mean reprojection error, %.0f s on the %s", scene.name,
                        report["num_points"], report["mean_reprojection_error"], report["refinement_seconds"],
                        report["backend"].upper())


if __name__ == "__main__":
    main()
