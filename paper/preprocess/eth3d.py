"""ETH3D high-resolution multi-view scenes (25 DSLR scenes, https://www.eth3d.net/datasets).

Undistorted images (paper/configs/eth3d.yaml): extract multi_view_training_dslr_undistorted.7z and
multi_view_test_dslr_undistorted.7z into one folder, then

    python paper/preprocess/eth3d.py --input /path/to/eth3d_undistorted --output data/eth3d

Original distorted images (paper/configs/eth3d_distorted.yaml): extract multi_view_training_dslr_jpg.7z and
multi_view_test_dslr_jpg.7z into one folder, then

    python paper/preprocess/eth3d.py --input /path/to/eth3d_jpg --output data/eth3d_distorted --distorted

The images are resized to 1600 pixels on the long edge and cropped to multiples of 16 pixels. ETH3D calibrates
the distorted images with a fisheye model; --distorted replaces each camera by its best RADIAL fit, and the
images keep their real distortion.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import pycolmap
from scipy.optimize import least_squares

from common import adapt_camera, crop_to_multiple, resize_long_edge, write_ground_truth


IMAGE_SIZE = 1600  # Long edge, pixels.


def project_radial(params, normalized):
    f, cx, cy, k1, k2 = params
    r2 = (normalized ** 2).sum(axis=1, keepdims=True)
    return f * normalized * (1 + k1 * r2 + k2 * r2 ** 2) + (cx, cy)


def fit_radial_camera(camera):
    """Replace a camera's model by the RADIAL model that fits it best over a pixel grid covering the image.

    A grid, not the scene's observations, so that the corners are constrained as well. Returns the pixel errors.
    """
    x, y = np.meshgrid(np.linspace(0, camera.width - 1, 120), np.linspace(0, camera.height - 1, 80))
    pixels = np.stack([x.ravel(), y.ravel()], axis=1)
    normalized = camera.cam_from_img(pixels)
    focal = np.mean([camera.params[index] for index in camera.focal_length_idxs()])
    initial = [focal, camera.principal_point_x, camera.principal_point_y, 0, 0]
    params = least_squares(lambda p: (project_radial(p, normalized) - pixels).ravel(), initial).x
    camera.model = pycolmap.CameraModelId.RADIAL
    camera.params = params
    return np.linalg.norm(project_radial(params, normalized) - pixels, axis=1)


def preprocess_scene(input_dir, output_dir, distorted):
    image_dir = input_dir / "images" / ("dslr_images" if distorted else "dslr_images_undistorted")
    model = pycolmap.Reconstruction(input_dir / ("dslr_calibration_jpg" if distorted else "dslr_calibration_undistorted"))
    cameras = dict(model.cameras)
    if distorted:
        for camera_id, camera in cameras.items():
            errors = fit_radial_camera(camera) * IMAGE_SIZE / max(camera.width, camera.height)
            print(f"  camera {camera_id}: RADIAL fit error {np.sqrt((errors ** 2).mean()):.2f} px rms, "
                  f"{errors.max():.2f} px max")
    (output_dir / "images").mkdir(parents=True, exist_ok=True)
    sizes, images = {}, []
    for image in sorted(model.images.values(), key=lambda image: image.name):
        name = Path(image.name).name
        with Image.open(image_dir / name) as source:
            output = crop_to_multiple(resize_long_edge(source, IMAGE_SIZE))
            output = Image.fromarray(np.asarray(output.convert("RGB")))  # Pixels only, no metadata.
        output.save(output_dir / "images" / name)
        if sizes.setdefault(image.camera_id, output.size) != output.size:
            raise ValueError(f"Images of camera {image.camera_id} have different sizes")
        images.append((image.image_id, name, image.camera_id, image.cam_from_world()))
    for camera_id, size in sizes.items():
        adapt_camera(cameras[camera_id], size, IMAGE_SIZE)
    write_ground_truth(output_dir, cameras, images)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, type=Path, help="Folder with the extracted scenes")
    parser.add_argument("--output", required=True, type=Path, help="Dataset root, e.g. data/eth3d")
    parser.add_argument("--distorted", action="store_true", help="The original distorted images (dslr_jpg archives)")
    args = parser.parse_args()
    for scene_dir in sorted(path for path in args.input.iterdir() if (path / "images").is_dir()):
        print(scene_dir.name)
        preprocess_scene(scene_dir, args.output / scene_dir.name, args.distorted)


if __name__ == "__main__":
    main()
