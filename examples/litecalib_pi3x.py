"""Distorted images: LiteCalib intrinsics, Pi3X poses on undistorted images, Keystone on the original images.

1. LiteCalib (https://github.com/kocurvik/litecalib) estimates a camera with distortion for every image.
2. The images are undistorted with these cameras, and Pi3X, conditioned on the pinhole cameras of the
   undistorted images, predicts the poses. Undistortion keeps the camera frame, so these are the poses of
   the original images.
3. Keystone matches the original (distorted) images, verifies the matches with relative poses (5-point) from
   the LiteCalib cameras, and refines the poses and the LiteCalib cameras (not fixed) on the original images.

    pip install "litecalib[colmap]"
    python examples/litecalib_pi3x.py --images path/to/images --output out [--litecalib-cam kb:4] [keystone options]

--litecalib-cam is the camera model LiteCalib fits (radial:1 by default; kb:4 for fisheye lenses, see the
LiteCalib README); the refinement keeps the COLMAP model it maps to unless --camera-model says otherwise.
"""

import argparse
from pathlib import Path
import sys

import litecalib

import keystone
import keystone.cli

sys.path.insert(0, str(Path(__file__).parent))
from pi3x import Pi3X  # noqa: E402


def make_predict(output, cam_id="radial:1", litecalib_model="litecalib_vitl"):
    """A predict function for keystone: LiteCalib cameras with Pi3X poses from undistorted images."""
    calibrator = litecalib.load(litecalib_model)
    model = Pi3X(calibrated=True)

    def predict(image_paths):
        # One pycolmap.Camera per image, in original pixels.
        cameras = [calibrator.calibrate(str(path), cam_id=cam_id).to_colmap() for path in image_paths]
        undistorted, pinholes = keystone.undistort_images(image_paths, cameras, Path(output) / "undistorted")
        poses = model(undistorted, pinholes)
        # Poses of the undistorted images, intrinsics of the original images; refined, not fixed.
        return keystone.Cameras(image_paths, cam_from_world=poses.cam_from_world, cameras=cameras)

    return predict


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--litecalib-cam", default="radial:1")
    parser.add_argument("--litecalib-model", default="litecalib_vitl")
    args, rest = parser.parse_known_args()
    output = rest[rest.index("--output") + 1] if "--output" in rest else "."
    # Verify with the LiteCalib cameras (a later --set refinement.verification=... overrides this).
    rest = ["--set", "refinement.verification=relative_pose"] + rest
    keystone.cli.main(rest, init=make_predict(output, args.litecalib_cam, args.litecalib_model))
