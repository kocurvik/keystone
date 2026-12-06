"""Predict the cameras of every scene with a feed-forward model; writes <output>/<dataset>_<model>.h5."""

import argparse
import logging

import numpy as np
import torch

from keystone_sfm.alignment import merge_chunks
from keystone_sfm.chunking import make_chunks
from benchmark.config import load_config
from benchmark.datasets import load_scenes, read_calibration
from benchmark.io import ResultFile, read_descriptors, write_cameras
from keystone_sfm.models import create_model


LOGGER = logging.getLogger(__name__)


def predict_chunked(model, image_paths, calibration, chunks):
    """Predict a scene chunk by chunk and place the chunks in one frame."""
    predictions = []
    for number, chunk in enumerate(chunks):
        LOGGER.info("Chunk %d of %d (%d images)", number + 1, len(chunks), len(chunk))
        predictions.append(model.predict([image_paths[index] for index in chunk], *(v[chunk] for v in calibration)))
        torch.cuda.empty_cache()
    poses, owner = merge_chunks(chunks, [prediction[0] for prediction in predictions], len(image_paths))
    rows = [int(np.flatnonzero(chunks[k] == index)[0]) for index, k in enumerate(owner)]
    intrinsics, transforms = (np.stack([predictions[k][part][row] for k, row in zip(owner, rows)]) for part in (1, 2))
    return poses, intrinsics, transforms


def predict_scene(model, config, scene, calibration=()):
    """Poses, intrinsics and image transforms of a scene, predicted at once or, for a large scene, in chunks."""
    if config.chunk_layout and len(scene.image_names) > config.chunk_size:
        descriptors = None if config.chunk_layout == "sequence" else read_descriptors(config, scene)
        chunks = make_chunks(config.chunk_layout, scene.image_names, config.chunk_size, descriptors)
        return predict_chunked(model, scene.image_paths, calibration, chunks)
    return model.predict(scene.image_paths, *calibration)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", required=True, help="Dataset YAML, e.g. paper/configs/eth3d.yaml")
    parser.add_argument("--model", required=True,
                        choices=["pi3x", "pi3x_calib", "dvlt", "vggt_omega", "vggt_mu", "solv3r", "solv3r_streaming"],
                        help="pi3x_calib conditions Pi3X on the ground-truth intrinsics")
    parser.add_argument("--overwrite", action="store_true", help="Recompute scenes that are already saved")
    args = parser.parse_args()
    logging.basicConfig(level="INFO", format="%(asctime)s %(levelname)s %(message)s")
    config = load_config(args.config)
    model = create_model(args.model)
    with ResultFile(config.ff_path(args.model), dataset=config.dataset, model=args.model) as result:
        for scene in load_scenes(config.root, config.scenes):
            if result.has_scene(scene) and not args.overwrite:
                continue
            LOGGER.info("Running %s on %s (%d images)", args.model, scene.name, len(scene.image_names))
            calibration = []
            if args.model == "pi3x_calib":
                known = read_calibration(config.root, scene.name)
                calibration = [np.stack([known[name][k] for name in scene.image_names]) for k in range(2)]
            poses, intrinsics, transforms = predict_scene(model, config, scene, calibration)
            with result.scene(scene) as group:
                write_cameras(group, poses, intrinsics, scene.image_sizes, transforms, calibration or None)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
