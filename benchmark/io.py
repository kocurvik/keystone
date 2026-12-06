"""HDF5 result files: one group per scene under /scenes, published once it is complete.

Shared by all stages. Poses are camera-to-world in the OpenCV convention (x right, y down, z forward),
image sizes are (height, width), keypoints are xy in original image pixels.

Datasets of a scene group:
- Initial cameras: image_names, cam_poses (N, 4, 4), intrinsics (N, 3, 3) in model-input pixels,
  image_transforms (N, 3, 3) from original to model-input pixels, original_image_sizes (height, width); with
  known calibration also input_intrinsics and input_distortion in original pixels. Attribute source:
  feed-forward or colmap. Images without a camera have NaN poses.
- Matches: image_names, original_image_sizes, features/<i>/feats (K, 2) keypoints, matches/<i>_<j>/matches
  (M, 2) keypoint indices with the attribute image_indices.
- Refined cameras: image_names, cam_poses, intrinsics and distortion in original pixels, num_observations.
"""

from contextlib import contextmanager
import json
from pathlib import Path

import h5py
import numpy as np


class ResultFile:
    def __init__(self, path, **attributes):
        """Open or create a result file; attributes (dataset, model, ...) must match an existing file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.file = h5py.File(path, "a")
        for key, value in attributes.items():
            if self.file.attrs.setdefault(key, value) != value:
                self.file.close()
                raise ValueError(f"{path} was written with a different {key}")
        self.file.require_group("scenes")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.file.close()

    def has_scene(self, scene):
        return scene.name in self.file["scenes"]

    @contextmanager
    def scene(self, scene):
        """A group to fill for the scene; it replaces the saved scene only if the block succeeds."""
        if "_pending" in self.file:
            del self.file["_pending"]
        group = self.file.create_group("_pending")
        group.create_dataset("image_names", data=scene.image_names, dtype=h5py.string_dtype("utf-8"))
        yield group
        group.attrs["complete"] = True
        if scene.name in self.file["scenes"]:
            del self.file["scenes"][scene.name]
        self.file.move("_pending", f"scenes/{scene.name}")
        self.file.flush()


def write_cameras(group, poses, intrinsics, sizes, transforms=None, calibration=None, source="feed-forward"):
    """Initial cameras of a scene. Intrinsics are in prediction pixels; transforms map original
    to prediction pixels. calibration: known (intrinsics, distortion) in original pixels. source:
    "feed-forward" (the refinement starts the principal point at the image center) or "colmap"."""
    group.attrs.update(pose_convention="camera_to_world, OpenCV (right, down, forward)",
                       intrinsics_space="prediction pixels", source=source)
    group.create_dataset("cam_poses", data=np.asarray(poses, dtype=np.float32))
    group.create_dataset("intrinsics", data=np.asarray(intrinsics, dtype=np.float32))
    group.create_dataset("original_image_sizes", data=np.asarray(sizes), dtype="int32")
    count = len(group["cam_poses"])
    transforms = np.repeat(np.eye(3)[None], count, axis=0) if transforms is None else transforms
    group.create_dataset("image_transforms", data=np.asarray(transforms, dtype=np.float64))
    if calibration is not None:
        group.create_dataset("input_intrinsics", data=np.asarray(calibration[0], dtype=np.float64))
        group.create_dataset("input_distortion", data=np.asarray(calibration[1], dtype=np.float64))


def write_reconstruction(group, image_names, reconstruction, report):
    """Refined cameras in original pixels; images without a pose are NaN."""
    count = len(image_names)
    poses = np.full((count, 4, 4), np.nan)
    intrinsics = np.full((count, 3, 3), np.nan)
    distortion = np.full((count, 2), np.nan)
    observations = np.zeros(count, dtype=np.int64)
    for index, name in enumerate(image_names):
        image = reconstruction.find_image_with_name(name)
        if image is None or not image.has_pose:
            continue
        camera = reconstruction.cameras[image.camera_id]
        poses[index] = np.eye(4)
        poses[index, :3] = image.cam_from_world().inverse().matrix()
        intrinsics[index] = camera.calibration_matrix()
        distortion[index] = camera.params[3:5] if camera.model.name == "RADIAL" else 0
        observations[index] = image.num_points3D
    group.attrs.update(pose_convention="camera_to_world, OpenCV (right, down, forward)",
                       intrinsics_space="original image pixels", refinement_report=json.dumps(report))
    group.create_dataset("cam_poses", data=poses)
    group.create_dataset("intrinsics", data=intrinsics)
    group.create_dataset("distortion", data=distortion)
    group.create_dataset("num_observations", data=observations)


def read_descriptors(config, scene):
    """Unit-length MegaLoc descriptors (N, D) of a scene, computed once and kept in <dataset>_retrieval.h5."""
    def saved():
        with h5py.File(config.retrieval_path, "r") as file:
            if scene.name in file["scenes"]:
                return np.asarray(file["scenes"][scene.name]["descriptors"], dtype=np.float32)

    descriptors = saved() if config.retrieval_path.exists() else None
    if descriptors is None:
        from keystone_sfm.models.megaloc import MegaLoc
        with ResultFile(config.retrieval_path, dataset=config.dataset, model="MegaLoc") as result:
            with result.scene(scene) as group:
                group.create_dataset("descriptors", data=MegaLoc().describe(scene.image_paths), dtype="float16")
        descriptors = saved()
    return descriptors
