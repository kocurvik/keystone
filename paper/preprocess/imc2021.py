"""Image Matching Challenge 2021, Phototourism validation bags (https://www.cs.ubc.ca/research/image-matching-challenge/2021/data/).

Download and extract imc-2021-validation-phototourism.tar.gz, so that <input> holds <scene>/set_100 with images/,
calibration/ and sub_set/<size>bag_<number>.txt, then

    python paper/preprocess/imc2021.py --input /path/to/imc-2021/phototourism --output data/imc2021

Every bag becomes a scene <output>/<size>/phototourism_<scene>_<size>bag_<number> (paper/configs/imc2021_5.yaml,
imc2021_10.yaml, imc2021_25.yaml), with the images copied unchanged and one PINHOLE camera per image.
"""

import argparse
from pathlib import Path
from shutil import copy2

import h5py
import numpy as np
from PIL import Image
import pycolmap

from common import write_ground_truth


def preprocess_bag(set_dir, bag_path, output_dir):
    (output_dir / "images").mkdir(parents=True, exist_ok=True)
    cameras, images = {}, []
    names = [line.strip() for line in bag_path.read_text().splitlines() if line.strip()]
    for image_id, name in enumerate(names, start=1):
        source = set_dir / name
        copy2(source, output_dir / "images" / source.name)
        with Image.open(source) as image:
            width, height = image.size
        with h5py.File(set_dir / "calibration" / f"calibration_{source.stem}.h5") as calibration:
            intrinsics, rotation = np.asarray(calibration["K"]), np.asarray(calibration["R"])  # World to camera.
            translation = np.asarray(calibration["T"]).reshape(3)
        cameras[image_id] = pycolmap.Camera(
            camera_id=image_id, model="PINHOLE", width=width, height=height,
            params=[intrinsics[0, 0], intrinsics[1, 1], intrinsics[0, 2], intrinsics[1, 2]])
        images.append((image_id, source.name, image_id, pycolmap.Rigid3d(pycolmap.Rotation3d(rotation), translation)))
    write_ground_truth(output_dir, cameras, images)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, type=Path, help="Folder with <scene>/set_100")
    parser.add_argument("--output", required=True, type=Path, help="Root of the three datasets, e.g. data/imc2021")
    args = parser.parse_args()
    for set_dir in sorted(args.input.glob("*/set_100")):
        bags = sorted(path for path in (set_dir / "sub_set").glob("*bag_*.txt") if not path.name.startswith("."))
        print(f"{set_dir.parent.name}: {len(bags)} bags")
        for bag_path in bags:
            size = bag_path.stem.split("bag_")[0]
            preprocess_bag(set_dir, bag_path, args.output / size / f"phototourism_{set_dir.parent.name}_{bag_path.stem}")


if __name__ == "__main__":
    main()
