"""Initial cameras of a scene, from any source: a feed-forward model, a COLMAP model, a calibration tool or
your own arrays."""

from copy import deepcopy
from pathlib import Path

import h5py
import numpy as np
import pycolmap


OPENGL_TO_OPENCV = np.diag([1.0, -1.0, -1.0])  # Camera axes: OpenGL (x right, y up, z back) to OpenCV.


def as_rigid(matrices, count, name):
    """(N, 3, 4) from (N, 3, 4) or (N, 4, 4) matrices."""
    matrices = np.asarray(matrices, dtype=np.float64)
    if matrices.shape not in {(count, 3, 4), (count, 4, 4)}:
        raise ValueError(f"{name} must be (N, 3, 4) or (N, 4, 4) for N = {count} images, got {matrices.shape}")
    return matrices[:, :3].copy()


def invert(rigid):
    """Inverse of (N, 3, 4) rigid transformations (NaN stays NaN)."""
    rotation = np.transpose(rigid[:, :, :3], (0, 2, 1))
    return np.concatenate([rotation, -np.einsum("nij,nj->ni", rotation, rigid[:, :, 3])[..., None]], axis=2)


class Cameras:
    """The cameras of the images of a scene: poses and intrinsics.

    image_names: one name per image (the same names as in the Matches).
    Poses, one of (NaN for an image without a camera; the refinement registers it):
        cam_from_world: (N, 3, 4) or (N, 4, 4) world-to-camera, as COLMAP, VGGT and VGGT-Omega give them;
        world_from_cam: (N, 3, 4) or (N, 4, 4) camera-to-world, as Pi3, DUSt3R and DVLT give them.
    axes: "opencv" (x right, y down, z forward; COLMAP and most models) or "opengl" (x right, y up, z back).
    Intrinsics, one of:
        K: (N, 3, 3) or (3, 3) in original image pixels, (0, 0) at the top-left corner of the image; the
            cameras are PINHOLE (zero distortion). NaN for unknown intrinsics (median of the others).
        cameras: a list of pycolmap.Camera, one per image (None where unknown), or one camera for all images.
    fixed: keep the intrinsics of all cameras fixed in the refinement (known calibration).

    Internally the poses are cam_from_world in OpenCV axes, as in COLMAP.
    """

    def __init__(self, image_names, cam_from_world=None, world_from_cam=None, K=None, cameras=None, fixed=False,
                 axes="opencv"):
        self.image_names = tuple(str(name) for name in image_names)
        count = len(self.image_names)
        if len(set(self.image_names)) != count:
            raise ValueError("Image names are not unique")
        if (cam_from_world is None) == (world_from_cam is None):
            raise ValueError("Give one of cam_from_world and world_from_cam")
        poses = as_rigid(cam_from_world, count, "cam_from_world") if world_from_cam is None else \
            invert(as_rigid(world_from_cam, count, "world_from_cam"))
        if axes == "opengl":
            poses = np.einsum("ij,njk->nik", OPENGL_TO_OPENCV, poses)
        elif axes != "opencv":
            raise ValueError(f"axes must be 'opencv' or 'opengl', got {axes!r}")
        self.cam_from_world = poses
        if (K is None) == (cameras is None):
            raise ValueError("Give one of K and cameras")
        self.K = None
        self.cameras = None
        if K is not None:
            K = np.asarray(K, dtype=np.float64)
            self.K = np.tile(K, (count, 1, 1)) if K.shape == (3, 3) else K.copy()
            if self.K.shape != (count, 3, 3):
                raise ValueError(f"K must be (3, 3) or (N, 3, 3) for N = {count} images, got {K.shape}")
        else:
            if isinstance(cameras, pycolmap.Camera):
                cameras = [cameras] * count
            cameras = list(cameras)
            if len(cameras) != count:
                raise ValueError(f"Expected {count} cameras, got {len(cameras)}")
            if all(camera is None for camera in cameras):
                raise ValueError("No known camera")
            self.cameras = [None if camera is None else deepcopy(camera) for camera in cameras]
        if not isinstance(fixed, (bool, np.bool_)):
            raise TypeError("fixed must be True or False: the intrinsics are all fixed or all refined")
        self.fixed = bool(fixed)

    def __len__(self):
        return len(self.image_names)

    def __repr__(self):
        kind = "K" if self.K is not None else "cameras " + ", ".join(sorted(self.camera_models))
        return (f"Cameras({len(self)} images, {int(self.registered.sum())} with a pose, {kind}"
                f"{', fixed' if self.fixed else ''})")

    @property
    def world_from_cam(self):
        return invert(self.cam_from_world)

    @property
    def registered(self):
        """Whether each image has a pose."""
        return np.isfinite(self.cam_from_world).all(axis=(1, 2))

    @property
    def camera_models(self):
        return {"PINHOLE"} if self.cameras is None else {c.model.name for c in self.cameras if c is not None}

    def colmap_cameras(self, sizes):
        """One pycolmap.Camera per image; sizes: (N, 2) heights and widths, for cameras from K.

        Unknown cameras (NaN K, None) take the median parameters of the cameras of the same model and size.
        """
        sizes = np.asarray(sizes, dtype=np.int64).reshape(-1, 2)
        if self.cameras is None:
            K = self.K.copy()
            known = np.isfinite(K).all(axis=(1, 2))
            if not known.any():
                raise ValueError("No known intrinsics")
            K[~known] = np.median(K[known], axis=0)
            return [pycolmap.Camera(model="PINHOLE", width=int(w), height=int(h), params=k[(0, 1, 0, 1), (0, 1, 2, 2)])
                    for k, (h, w) in zip(K, sizes)]
        cameras = [deepcopy(camera) for camera in self.cameras]
        for index, camera in enumerate(cameras):
            if camera is not None and (camera.height, camera.width) != tuple(sizes[index]):
                raise ValueError(f"The camera of {self.image_names[index]} is {camera.width} x {camera.height}, "
                                 f"the image {sizes[index][1]} x {sizes[index][0]}")
        known = [camera for camera in cameras if camera is not None]
        for index, camera in enumerate(cameras):
            if camera is None:
                same = [c for c in known if (c.height, c.width) == tuple(sizes[index])] or known
                if len({c.model.name for c in same}) != 1:
                    raise ValueError(f"No camera for {self.image_names[index]}, and the others differ in model")
                camera = deepcopy(same[0])
                camera.params = np.median([c.params for c in same], axis=0)
                if (camera.height, camera.width) != tuple(sizes[index]):
                    camera.rescale(int(sizes[index][1]), int(sizes[index][0]))
                cameras[index] = camera
        return cameras

    def select(self, image_names):
        """The cameras of the given images in their order; images not in self have no pose or intrinsics."""
        rows = {name: row for row, name in enumerate(self.image_names)}
        order = np.array([rows.get(name, -1) for name in image_names], dtype=np.int64)
        known = order >= 0
        poses = np.full((len(order), 3, 4), np.nan)
        poses[known] = self.cam_from_world[order[known]]
        fixed = self.fixed
        if self.K is not None:
            K = np.full((len(order), 3, 3), np.nan)
            K[known] = self.K[order[known]]
            return Cameras(image_names, cam_from_world=poses, K=K, fixed=fixed)
        cameras = [self.cameras[row] if row >= 0 else None for row in order]
        return Cameras(image_names, cam_from_world=poses, cameras=cameras, fixed=fixed)

    @classmethod
    def from_colmap(cls, model, image_names=None, fixed=False):
        """The cameras of a COLMAP model (a pycolmap.Reconstruction or the path of one).

        image_names: the images to return, in this order (default: all images of the model, sorted); images
            the model does not register have no pose. Cameras with a focal length below 0.1 or above 10 image
            diagonals count as unknown.
        fixed: keep the model's intrinsics fixed in the refinement.
        """
        if not isinstance(model, pycolmap.Reconstruction):
            model = pycolmap.Reconstruction(str(model))
        images = {image.name: image for image in model.images.values()}
        if image_names is None:
            image_names = sorted(images)
        count = len(image_names)
        poses, cameras = np.full((count, 3, 4), np.nan), [None] * count
        for row, name in enumerate(image_names):
            if name not in images:
                continue
            image = images[name]
            camera = model.cameras[image.camera_id]
            focal = np.asarray(camera.params)[list(camera.focal_length_idxs())] / np.hypot(camera.width, camera.height)
            if 0.1 < focal.min() and focal.max() < 10:
                cameras[row] = deepcopy(camera)
            if image.has_pose:
                cam_from_world = image.cam_from_world()
                cam_from_world.rotation.normalize()
                poses[row] = cam_from_world.matrix()
        return cls(tuple(image_names), cam_from_world=poses, cameras=cameras, fixed=fixed)

    @classmethod
    def load(cls, path):
        """Cameras from an HDF5 file written by save()."""
        with h5py.File(path, "r") as file:
            names = tuple(file["image_names"].asstr()[:])
            poses, fixed = np.asarray(file["cam_from_world"]), bool(file.attrs["fixed"])
            if "K" in file:
                return cls(names, cam_from_world=poses, K=np.asarray(file["K"]), fixed=fixed)
            models, sizes = file["camera_models"].asstr()[:], np.asarray(file["camera_sizes"])
            params = np.asarray(file["camera_params"])
            cameras = [None if not model else pycolmap.Camera(model=model, width=int(w), height=int(h),
                                                               params=p[np.isfinite(p)])
                       for model, (h, w), p in zip(models, sizes, params)]
            return cls(names, cam_from_world=poses, cameras=cameras, fixed=fixed)

    def save(self, path):
        """Write the cameras to an HDF5 file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as file:
            file.attrs["pose_convention"] = "cam_from_world, OpenCV (x right, y down, z forward)"
            file.create_dataset("image_names", data=self.image_names, dtype=h5py.string_dtype("utf-8"))
            file.create_dataset("cam_from_world", data=self.cam_from_world)
            file.attrs["fixed"] = self.fixed
            if self.K is not None:
                file.create_dataset("K", data=self.K)
                return
            size = max(len(camera.params) for camera in self.cameras if camera is not None)
            params = np.full((len(self), size), np.nan)
            sizes = np.zeros((len(self), 2), dtype=np.int64)
            models = []
            for index, camera in enumerate(self.cameras):
                models.append("" if camera is None else camera.model.name)
                if camera is not None:
                    params[index, :len(camera.params)] = camera.params
                    sizes[index] = camera.height, camera.width
            file.create_dataset("camera_models", data=models, dtype=h5py.string_dtype("utf-8"))
            file.create_dataset("camera_sizes", data=sizes)
            file.create_dataset("camera_params", data=params)
