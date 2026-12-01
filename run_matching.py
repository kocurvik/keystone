"""Match the image pairs of every scene with LoMa-B; writes <output>/<dataset>_matches.h5.

Small scenes match all pairs. Scenes predicted in chunks (chunk_layout in the config) match the pairs inside
each feed-forward chunk plus every image's MegaLoc neighbors.
Per scene: features/<i>/feats (keypoints, xy in original pixels) and matches/<i>_<j>/matches
(keypoint index pairs) for every matched pair i < j.
"""

import argparse
from itertools import combinations
import logging

from keystone.chunking import chunk_pairs, make_chunks
from keystone.config import load_config
from keystone.datasets import load_scenes
from keystone.io import ResultFile, read_descriptors
from keystone.models.loma import LoMa


LOGGER = logging.getLogger(__name__)


def scene_pairs(config, scene):
    """Image pairs (i < j) to match: all pairs, or for a scene predicted in chunks the pairs inside each chunk
    plus every image's MegaLoc neighbors."""
    count = len(scene.image_names)
    if config.chunk_layout and count > config.chunk_size:
        descriptors = read_descriptors(config, scene)
        chunks = make_chunks(config.chunk_layout, scene.image_names, config.chunk_size, descriptors)
        return chunk_pairs(chunks, descriptors, config.retrieval_neighbors)
    return list(combinations(range(count), 2))


def match_scene(model, scene, group, pairs):
    features = []
    for index, path in enumerate(scene.image_paths):
        pixels, keypoints, descriptors = model.extract(path)
        group.create_dataset(f"features/{index}/feats", data=pixels, compression="lzf")
        features.append((keypoints, descriptors))
    group.create_dataset("original_image_sizes", data=scene.image_sizes, dtype="int32")
    for i, j in pairs:
        matches = model.match(features[i][0], features[j][0], features[i][1], features[j][1])
        pair = group.create_group(f"matches/{i}_{j}")
        pair.attrs["image_indices"] = (i, j)
        pair.create_dataset("matches", data=matches, compression="lzf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", required=True, help="Dataset YAML, e.g. configs/eth3d.yaml")
    parser.add_argument("--overwrite", action="store_true", help="Recompute scenes that are already saved")
    args = parser.parse_args()
    logging.basicConfig(level="INFO", format="%(asctime)s %(levelname)s %(message)s")
    config = load_config(args.config)
    model = LoMa()
    with ResultFile(config.matches_path, dataset=config.dataset, model="LoMaB") as result:
        for scene in load_scenes(config.root, config.scenes):
            if result.has_scene(scene) and not args.overwrite:
                continue
            pairs = scene_pairs(config, scene)
            LOGGER.info("Matching %s (%d images, %d pairs)", scene.name, len(scene.image_names), len(pairs))
            with result.scene(scene) as group:
                match_scene(model, scene, group, pairs)


if __name__ == "__main__":
    main()
