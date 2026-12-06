"""RD-Bench, the 62 GoPro images of the Rotunda scene (paper/configs/rd_bench.yaml).

Download the RD Benchmark linked from https://github.com/kocurvik/rdnet, so that <input>/rotunda holds the
images in images/ and their COLMAP model with RADIAL cameras in colmap_gt/, then

    python paper/preprocess/rd_bench.py --input /path/to/rd_bench --output data/rd_bench

The images are downscaled by 2 (no crop); the cameras keep their distortion coefficients. Only images whose
name matches --include are kept, by default the GoPro images.
"""

import argparse
from pathlib import Path
import re

from PIL import Image
import pycolmap

from common import adapt_camera, resize_long_edge, write_ground_truth


def preprocess_scene(input_dir, output_dir, include):
    model = pycolmap.Reconstruction(input_dir / "colmap_gt")
    cameras, sizes, images = dict(model.cameras), {}, []
    (output_dir / "images").mkdir(parents=True, exist_ok=True)
    for image in sorted(model.images.values(), key=lambda image: image.name):
        if not re.search(include, image.name):
            continue
        camera = cameras[image.camera_id]
        if camera.model != pycolmap.CameraModelId.RADIAL:
            raise ValueError(f"Expected a RADIAL camera for {image.name}, got {camera.model.name}")
        with Image.open(input_dir / "images" / image.name) as source:
            if source.size != (camera.width, camera.height):  # Never rotate by EXIF: the model describes the pixels.
                raise ValueError(f"The model does not describe the pixels of {image.name}")
            half = resize_long_edge(source.convert("RGB"), round(max(source.size) / 2))
        half.save(output_dir / "images" / image.name, quality=95)
        if sizes.setdefault(image.camera_id, half.size) != half.size:
            raise ValueError(f"Images of camera {image.camera_id} have different sizes")
        images.append((image.image_id, image.name, image.camera_id, image.cam_from_world()))
    for camera_id, size in sizes.items():
        adapt_camera(cameras[camera_id], size)
    if not images:
        raise ValueError(f"No image of {input_dir} matches {include!r}")
    write_ground_truth(output_dir, cameras, images)
    print(f"{input_dir.name}: {len(images)} of {model.num_images()} images")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, type=Path, help="Folder with <scene>/images and <scene>/colmap_gt")
    parser.add_argument("--output", required=True, type=Path, help="Dataset root, e.g. data/rd_bench")
    parser.add_argument("--include", default=r"^GOPR.*\.JPG$", help="Regular expression of the image names to keep")
    args = parser.parse_args()
    for scene_dir in sorted(path for path in args.input.iterdir() if (path / "colmap_gt").is_dir()):
        preprocess_scene(scene_dir, args.output / scene_dir.name, args.include)


if __name__ == "__main__":
    main()
