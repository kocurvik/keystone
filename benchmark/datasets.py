"""Scenes on disk: <root>/<scene>/images with ground truth in <root>/<scene>/colmap_gt."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
import pycolmap


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


@dataclass(frozen=True)
class Scene:
    name: str
    image_dir: Path
    image_names: tuple[str, ...]  # Sorted paths relative to image_dir.

    @property
    def image_paths(self):
        return tuple(self.image_dir / name for name in self.image_names)

    @property
    def image_sizes(self):
        """(height, width) of every image."""
        sizes = []
        for path in self.image_paths:
            with Image.open(path) as image:
                sizes.append((image.height, image.width))
        return sizes


def read_scene(name, image_dir):
    """The scene of all images in a folder (and its subfolders), sorted by path."""
    image_dir = Path(image_dir)
    images = sorted(path.relative_to(image_dir).as_posix() for path in image_dir.rglob("*")
                    if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        raise ValueError(f"No images in {image_dir}")
    return Scene(name, image_dir, tuple(images))


def load_scenes(root, scenes=None):
    """All scenes of a dataset root, or the selected ones, sorted by name."""
    root = Path(root)
    names = sorted(path.name for path in root.iterdir() if (path / "images").is_dir() and (path / "colmap_gt").is_dir())
    if scenes is not None:
        if set(scenes) - set(names):
            raise ValueError(f"Unknown scenes: {sorted(set(scenes) - set(names))}")
        names = sorted(set(scenes))
    if not names:
        raise ValueError(f"No scenes with images/ and colmap_gt/ in {root}")
    return [read_scene(name, root / name / "images") for name in names]


def read_ground_truth(root, scene):
    """Image names and camera-to-world poses of <root>/<scene>/colmap_gt, sorted by name."""
    images = sorted(pycolmap.Reconstruction(Path(root) / scene / "colmap_gt").images.values(),
                    key=lambda image: image.name)
    poses = np.repeat(np.eye(4)[None], len(images), axis=0)
    for index, image in enumerate(images):
        poses[index, :3] = image.cam_from_world().inverse().matrix()
    return tuple(image.name for image in images), poses


def read_calibration(root, scene):
    """Ground-truth 3x3 intrinsics and RADIAL (k1, k2) per image name (zeros for pinhole cameras)."""
    reconstruction = pycolmap.Reconstruction(Path(root) / scene / "colmap_gt")
    calibration = {}
    for image in reconstruction.images.values():
        camera = reconstruction.cameras[image.camera_id]
        distortion = camera.params[3:5] if camera.model.name == "RADIAL" else np.zeros(2)
        calibration[image.name] = camera.calibration_matrix(), np.asarray(distortion)
    return calibration
