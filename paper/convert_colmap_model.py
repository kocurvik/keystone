"""Use the COLMAP models of another method as initialization; writes <output>/<dataset>_<name>.h5.

Expects <models>/<scene>/sparse/<k> and takes the model with the most registered images per scene.
Images without a pose have no initial camera; the refinement registers them. Example:

    python paper/convert_colmap_model.py -c paper/configs/eth3d.yaml --models /path/to/colmap --name colmap
    python paper/run_refinement.py -c paper/configs/eth3d.yaml --model colmap
"""

import argparse
from pathlib import Path

import numpy as np
import pycolmap

from benchmark.config import load_config
from benchmark.datasets import load_scenes
from benchmark.io import ResultFile, write_cameras


def read_model(scene, model):
    """Camera-to-world poses, intrinsics and distortion of the scene's images in a COLMAP model.

    Images the model does not register are NaN. Focal lengths below 0.1 or above 10 image diagonals are
    replaced by the median of the scene.
    """
    count = len(scene.image_names)
    poses, intrinsics, distortion = np.full((count, 4, 4), np.nan), np.full((count, 3, 3), np.nan), np.zeros((count, 2))
    rows = {name: row for row, name in enumerate(scene.image_names)}
    for image_id in model.reg_image_ids() if model else []:
        image = model.images[image_id]
        camera, row = model.cameras[image.camera_id], rows[image.name]
        cam_from_world = image.cam_from_world()
        cam_from_world.rotation.normalize()
        poses[row] = np.vstack([cam_from_world.inverse().matrix(), [0, 0, 0, 1]])
        intrinsics[row] = camera.calibration_matrix()
        if camera.model.name == "RADIAL":
            distortion[row] = camera.params[3:5]
    registered = np.isfinite(poses).all(axis=(1, 2))
    focal = intrinsics[:, (0, 1), (0, 1)] / np.hypot(*np.asarray(scene.image_sizes).T)[:, None]
    plausible = registered & (focal.min(axis=1) > 0.1) & (focal.max(axis=1) < 10)
    if plausible.any():
        intrinsics[registered & ~plausible] = np.median(intrinsics[plausible], axis=0)
    return poses, intrinsics, distortion


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-c", "--config", required=True, help="Dataset YAML, e.g. paper/configs/eth3d.yaml")
    parser.add_argument("--models", required=True, type=Path, help="Directory with <scene>/sparse/<k>")
    parser.add_argument("--name", required=True, help="Name of the initialization, used as --model afterwards")
    parser.add_argument("--calibrated", action="store_true",
                        help="The models were built with known intrinsics: the refinement keeps them fixed")
    args = parser.parse_args()
    if not args.models.is_dir():
        parser.error(f"{args.models} is not a directory")
    config = load_config(args.config)
    with ResultFile(config.ff_path(args.name), dataset=config.dataset, model=args.name) as result:
        for scene in load_scenes(config.root, config.scenes):
            models = [pycolmap.Reconstruction(path) for path in sorted((args.models / scene.name).glob("sparse/*"))
                      if path.is_dir()]
            model = max(models, key=lambda model: model.num_reg_images()) if models else None
            poses, intrinsics, distortion = read_model(scene, model)
            calibration = (np.nan_to_num(intrinsics), distortion) if args.calibrated else None
            with result.scene(scene) as group:
                write_cameras(group, poses, intrinsics, scene.image_sizes, calibration=calibration, source="colmap")
            registered = np.isfinite(poses).all(axis=(1, 2))
            print(f"{scene.name}: {registered.sum()}/{len(registered)} images registered")


if __name__ == "__main__":
    main()
