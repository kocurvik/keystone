"""Distorted images: LiteCalib intrinsics, Pi3X poses on undistorted images, Keystone on the original images.

1. LiteCalib (https://github.com/kocurvik/litecalib) estimates a camera with distortion for every image.
2. The images are undistorted with these cameras, and Pi3X, conditioned on the pinhole cameras of the
   undistorted images, predicts the poses. Undistortion keeps the camera frame, so these are the poses of
   the original images.
3. Keystone matches the original images and refines the LiteCalib cameras (not fixed) and the poses.

    python examples/litecalib_pi3x.py --images path/to/images --output out [--camera-sharing single]
"""

from pathlib import Path
import sys

import keystone
import keystone.cli

sys.path.insert(0, str(Path(__file__).parent))
from pi3x import Pi3X  # noqa: E402


def calibrate(image_paths):
    """One pycolmap.Camera per image (original pixels) from LiteCalib.

    Replace this with the LiteCalib call once it returns COLMAP cameras, e.g.
        return [litecalib_model.predict_colmap_camera(path) for path in image_paths]
    """
    raise NotImplementedError("Fill in the LiteCalib call in examples/litecalib_pi3x.py:calibrate")


def make_predict(output):
    """A predict function for keystone: LiteCalib cameras with Pi3X poses from undistorted images."""
    model = None

    def predict(image_paths):
        nonlocal model
        model = model or Pi3X(calibrated=True)
        cameras = calibrate(image_paths)
        undistorted, pinholes = keystone.undistort_images(image_paths, cameras, Path(output) / "undistorted")
        poses = model(undistorted, pinholes)
        # Poses of the undistorted images, intrinsics of the original images; refined, not fixed.
        return keystone.Cameras(image_paths, cam_from_world=poses.cam_from_world, cameras=cameras)

    return predict


if __name__ == "__main__":
    output = sys.argv[sys.argv.index("--output") + 1] if "--output" in sys.argv else "."
    keystone.cli.main(init=make_predict(output))
