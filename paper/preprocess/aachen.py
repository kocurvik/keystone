"""Aachen Day-Night v1.1: the database photos and the nine sequences of the reference model
(paper/configs/aachen_db.yaml, paper/configs/aachen_seq.yaml).

Download the reference model and images_upright (https://www.visuallocalization.net/datasets), then

    python paper/preprocess/aachen.py --model /path/to/3D-models/aachen_v_1_1 --images /path/to/images/images_upright \\
        --output-db data/aachen_db --output-seq data/aachen_seq

The images of the reference model are undistorted with COLMAP and get PINHOLE cameras; the poses do not change.
The 4,324 database photos become one scene (aachen_v_1_1, images db_<number>_0.jpg), and each sequence becomes
a scene of its own (gopro3, nexus4_seq1 to nexus4_seq8; 2,369 frames). The queries have no public poses.
"""

import argparse
from pathlib import Path
import re
from shutil import move, rmtree

import pycolmap

from common import write_ground_truth


SEQUENCE = re.compile(r"sequences/.*/(?:aachen_)?(gopro3|nexus4_seq\d)_(\d+\.\w+)")


def scene_and_name(name):
    """Output scene and image name of an image of the reference model."""
    path = Path(name)
    if path.parts[0] == "db":
        return "aachen_v_1_1", f"db_{path.stem}_0{path.suffix}"
    scene, frame = SEQUENCE.fullmatch(name).groups()
    return scene, f"{scene}_{frame}"


def cannot_undistort(camera, options):
    """Whether the radial distortion r (1 + k r^2) stops increasing inside the undistorted image.

    Past that radius, several directions map to one source pixel. It happens for four database photos with a
    wrong calibration (13 to 72 points in the reference model); they are left out.
    """
    undistorted = pycolmap.undistort_camera(options, camera)
    fx, fy, cx, cy = undistorted.params
    x, y = max(cx, undistorted.width - cx) / fx, max(cy, undistorted.height - cy) / fy
    return 1 + 3 * camera.params[3] * (x * x + y * y) <= 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, type=Path, help="Reference COLMAP model aachen_v_1_1")
    parser.add_argument("--images", required=True, type=Path, help="images_upright")
    parser.add_argument("--output-db", required=True, type=Path, help="Dataset root, e.g. data/aachen_db")
    parser.add_argument("--output-seq", required=True, type=Path, help="Dataset root, e.g. data/aachen_seq")
    args = parser.parse_args()

    options = pycolmap.UndistortCameraOptions()
    model = pycolmap.Reconstruction(args.model)
    names = sorted(image.name for image in model.images.values()
                   if not cannot_undistort(model.cameras[image.camera_id], options))
    kept = set(names)
    print(f"Undistorting {len(names)} of {model.num_images()} images")
    del model
    work_dir = args.output_db / "undistorted"  # COLMAP also writes its sparse model and stereo files here.
    work_dir.mkdir(parents=True, exist_ok=True)
    pycolmap.undistort_images(work_dir, args.model, args.images, image_names=names, undistort_options=options,
                              jpeg_quality=95)

    undistorted = pycolmap.Reconstruction(work_dir / "sparse")  # Holds all images, also those left out.
    scenes = {}
    for image in sorted(undistorted.images.values(), key=lambda image: image.name):
        if image.name not in kept:
            continue
        scene, name = scene_and_name(image.name)
        scene_dir = (args.output_db if scene == "aachen_v_1_1" else args.output_seq) / scene
        (scene_dir / "images").mkdir(parents=True, exist_ok=True)
        move(work_dir / "images" / image.name, scene_dir / "images" / name)
        scenes.setdefault(scene_dir, []).append((image.image_id, name, image.camera_id, image.cam_from_world()))
    for scene_dir, images in scenes.items():
        write_ground_truth(scene_dir, undistorted.cameras, images)
        print(f"{scene_dir.name}: {len(images)} images")
    rmtree(work_dir)


if __name__ == "__main__":
    main()
