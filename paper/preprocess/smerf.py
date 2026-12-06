"""SMERF overlap collections of the four ZipNeRF scenes (paper/configs/smerf.yaml).

Download and extract alameda, berlin, london and nyc of the undistorted Zip-NeRF scenes
(https://smerf-3d.github.io, "Zip-NeRF (undistorted)"), so that <input>/<scene> holds images_2/ and sparse/0, then

    python paper/preprocess/smerf.py --input /path/to/zipnerf --output data/smerf

Every collection becomes a scene <output>/<scene>__<level>__<collection>: 10 collections with minimal overlap
and 5 each with low, medium and high overlap per scene. The collections are those of MP-SfM
(paper/preprocess/smerf_collections, lists of COLMAP image ids). The half-resolution images are linked, not copied.
"""

import argparse
import os
from pathlib import Path
import shutil

from PIL import Image
import pycolmap
import yaml

from common import adapt_camera, write_ground_truth


SCENES = ("alameda", "berlin", "london", "nyc")
LEVELS = ("minimal", "low", "medium", "high")
COLLECTIONS = Path(__file__).parent / "smerf_collections"


def preprocess_scene(input_dir, output, scene):
    model = pycolmap.Reconstruction(input_dir / "sparse" / "0")
    cameras, adapted = dict(model.cameras), {}
    for level in LEVELS:
        collections = yaml.safe_load((COLLECTIONS / scene / f"{level}.yaml").read_text())
        for collection, image_ids in collections.items():
            scene_dir = output / f"{scene}__{level}__{collection}"
            shutil.rmtree(scene_dir, ignore_errors=True)
            (scene_dir / "images").mkdir(parents=True)
            images = []
            for image_id in image_ids:
                image = model.images[image_id]
                source = (input_dir / "images_2" / image.name).resolve(strict=True)
                os.symlink(source, scene_dir / "images" / image.name)
                if image.camera_id not in adapted:  # The model describes the full-resolution images.
                    with Image.open(source) as half:
                        adapted[image.camera_id] = half.size
                    adapt_camera(cameras[image.camera_id], adapted[image.camera_id])
                images.append((image_id, image.name, image.camera_id, image.cam_from_world()))
            write_ground_truth(scene_dir, cameras, images)
        print(f"{scene} {level}: {len(collections)} collections")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, type=Path, help="Folder with the extracted ZipNeRF scenes")
    parser.add_argument("--output", required=True, type=Path, help="Dataset root, e.g. data/smerf")
    args = parser.parse_args()
    for scene in SCENES:
        preprocess_scene(args.input / scene, args.output, scene)


if __name__ == "__main__":
    main()
