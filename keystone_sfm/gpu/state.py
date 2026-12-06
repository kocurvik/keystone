"""Scene state of the GPU refinement: cameras, keypoints, the correspondence graph and the 3D points.

Keypoints of all images are concatenated (global ids in image order). The correspondence graph holds the
verified matches of all pairs in both directions, sorted by source keypoint (CSR), as COLMAP's
CorrespondenceGraph. A 3D point is the set of keypoints with its id in point_of (COLMAP's track); a point may
have two observations in one image after a merge, as in COLMAP. Removed points stay in the arrays as dead
entries until compact().
"""

import math

import numpy as np
import pycolmap
import torch

from keystone_sfm.gpu.cameras import CameraModel


def so3_exp(omega):
    """Rotation matrices (n, 3, 3) of axis-angle vectors (n, 3)."""
    theta = omega.norm(dim=-1, keepdim=True)[..., None]
    zero = torch.zeros_like(omega[:, 0])
    skew = torch.stack((zero, -omega[:, 2], omega[:, 1], omega[:, 2], zero, -omega[:, 0],
                        -omega[:, 1], omega[:, 0], zero), -1).reshape(-1, 3, 3)
    small = theta < 1e-8
    safe = torch.where(small, torch.ones_like(theta), theta)
    a = torch.where(small, 1 - theta ** 2 / 6, torch.sin(safe) / safe)
    b = torch.where(small, 0.5 - theta ** 2 / 24, (1 - torch.cos(safe)) / safe ** 2)
    eye = torch.eye(3, dtype=omega.dtype, device=omega.device).expand_as(skew)
    return eye + a * skew + b * skew @ skew


def segment_ptr(sorted_ids, count):
    """CSR pointer (count + 1,) of sorted segment ids."""
    return torch.searchsorted(sorted_ids, torch.arange(count + 1, device=sorted_ids.device))


def expand_segments(ptr, rows):
    """For CSR ptr and selected rows (n,): (row position (m,), element index (m,)) of all their elements."""
    starts, ends = ptr[rows], ptr[rows + 1]
    lengths = ends - starts
    position = torch.repeat_interleave(torch.arange(len(rows), device=rows.device), lengths)
    offsets = torch.arange(len(position), device=rows.device) - torch.repeat_interleave(
        torch.cumsum(lengths, 0) - lengths, lengths)
    return position, starts[position] + offsets


class SceneState:
    def __init__(self, scene, camera_model, device):
        """scene: a dict with names, sizes (N, 2) heights and widths, poses (N, 4, 4) camera-to-world (NaN
        without a pose), groups (camera index per image), params (cameras, model parameters), keypoints (per
        image (n_i, 2)) and verified ((i, j, inlier matches (m, 2)) per image pair, i < j)."""
        self.device = device
        self.max_angle_error = math.radians(2.0)  # Triangulation thresholds (RefinementOptions' defaults).
        self.min_triangulation_angle = math.radians(1.5)
        self.max_reprojection_error = 4.0
        self.names = scene["names"]
        self.model = CameraModel(camera_model)
        f64 = dict(dtype=torch.float64, device=device)
        sizes = np.asarray(scene["sizes"])
        groups = np.asarray(scene["groups"]).reshape(-1)
        self.camera = torch.as_tensor(groups, dtype=torch.long, device=device)
        self.params = torch.as_tensor(scene["params"], **f64)
        self.initial_params = self.params.clone()
        num_cameras = len(self.params)
        heights = np.zeros(num_cameras, dtype=np.int64)
        widths = np.zeros(num_cameras, dtype=np.int64)
        heights[groups], widths[groups] = sizes[:, 0], sizes[:, 1]
        self.heights = torch.as_tensor(heights, device=device)
        self.widths = torch.as_tensor(widths, device=device)

        poses = np.asarray(scene["poses"], dtype=np.float64)
        self.registered = torch.as_tensor(np.isfinite(poses).all(axis=(1, 2)), device=device)
        world_to_camera = np.repeat(np.eye(4)[None], len(poses), axis=0)
        # As the CPU backend: through pycolmap.Rigid3d, whose normalized quaternion makes the (float32)
        # predicted rotations orthonormal; the exported quaternions then match these matrices.
        for index in np.nonzero(np.isfinite(poses).all(axis=(1, 2)))[0]:
            world_to_camera[index, :3] = pycolmap.Rigid3d(poses[index, :3]).inverse().matrix()
        self.rotation = torch.as_tensor(world_to_camera[:, :3, :3], **f64)
        self.translation = torch.as_tensor(world_to_camera[:, :3, 3], **f64)

        counts = [len(points) for points in scene["keypoints"]]
        self.num_images = len(counts)
        self.keypoints_per_image = counts
        self.image_offset = torch.as_tensor(np.concatenate(([0], np.cumsum(counts))), device=device)
        self.xy = torch.as_tensor(np.concatenate(scene["keypoints"]).reshape(-1, 2), **f64)
        self.image_of = torch.repeat_interleave(torch.arange(self.num_images, device=device),
                                                torch.as_tensor(counts, device=device))
        self.num_keypoints = len(self.xy)

        # Matches: (E, 2) global keypoint ids, pair index per match; pairs (M, 2) image indices.
        offsets = self.image_offset.cpu().numpy()
        pair_images, match_ids, match_pair = [], [], []
        for index, (i, j, inliers) in enumerate(scene["verified"]):
            pair_images.append((i, j))
            match_ids.append(np.column_stack((inliers[:, 0] + offsets[i], inliers[:, 1] + offsets[j])))
            match_pair.append(np.full(len(inliers), index))
        self.pair_images = torch.as_tensor(np.asarray(pair_images, dtype=np.int64).reshape(-1, 2), device=device)
        self.matches = torch.as_tensor(np.concatenate(match_ids).astype(np.int64) if match_ids
                                       else np.zeros((0, 2), np.int64), device=device)
        self.match_pair = torch.as_tensor(np.concatenate(match_pair).astype(np.int64) if match_pair
                                          else np.zeros(0, np.int64), device=device)
        source = torch.cat((self.matches[:, 0], self.matches[:, 1]))
        target = torch.cat((self.matches[:, 1], self.matches[:, 0]))
        order = torch.argsort(source, stable=True)
        self.corr_source, self.corr_target = source[order], target[order]
        self.corr_ptr = segment_ptr(self.corr_source, self.num_keypoints)

        self.point_of = torch.full((self.num_keypoints,), -1, dtype=torch.long, device=device)
        self.xyz = torch.zeros(0, 3, **f64)
        self.alive = torch.zeros(0, dtype=torch.bool, device=device)
        self.component = self._components()
        self._rays = None

    # Cameras -----------------------------------------------------------------------------------------------

    def _components(self):
        """Connected component per image over the verified pairs; -1 for images without a verified pair."""
        parent = list(range(self.num_images))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        in_pair = np.zeros(self.num_images, dtype=bool)
        for i, j in self.pair_images.tolist():
            in_pair[i] = in_pair[j] = True
            parent[find(i)] = find(j)
        roots = np.array([find(i) for i in range(self.num_images)])
        labels = np.unique(roots[in_pair], return_inverse=True)[1] if in_pair.any() else np.zeros(0, int)
        component = np.full(self.num_images, -1)
        component[in_pair] = labels
        return torch.as_tensor(component, device=self.device)

    def projections(self, images=None):
        """cam_from_world (n, 3, 4)."""
        rotation = self.rotation if images is None else self.rotation[images]
        translation = self.translation if images is None else self.translation[images]
        return torch.cat((rotation, translation[..., None]), -1)

    def centers(self, images=None):
        rotation = self.rotation if images is None else self.rotation[images]
        translation = self.translation if images is None else self.translation[images]
        return -(rotation.transpose(-1, -2) @ translation[..., None])[..., 0]

    def bogus_images(self):
        """Images whose camera has bogus parameters (COLMAP's HasCameraBogusParams)."""
        return self.model.bogus(self.params, self.widths, self.heights)[self.camera]

    def usable_images(self):
        """Registered images whose camera is not bogus: the images the triangulator uses."""
        return self.registered & ~self.bogus_images()

    def intrinsics_changed(self):
        self._rays = None

    def rays(self):
        """Unit camera-frame rays (K, 3) and valid (K,) of all keypoints at the current intrinsics."""
        if self._rays is None:
            self._rays = self.model.rays(self.params[self.camera[self.image_of]], self.xy)
        return self._rays

    # Points ------------------------------------------------------------------------------------------------

    @property
    def num_points(self):
        return int(self.alive.sum())

    def num_observations(self):
        return int((self.point_of >= 0).sum())

    def add_points(self, xyz):
        """Append points; returns their ids."""
        ids = torch.arange(len(self.xyz), len(self.xyz) + len(xyz), device=self.device)
        self.xyz = torch.cat((self.xyz, xyz))
        self.alive = torch.cat((self.alive, torch.ones(len(xyz), dtype=torch.bool, device=self.device)))
        return ids

    def track_lengths(self):
        observed = self.point_of[self.point_of >= 0]
        return torch.bincount(observed, minlength=len(self.xyz))

    def observations(self):
        """Observed keypoints sorted by point (O,), their points (O,), and the CSR pointer over points."""
        keypoints = torch.nonzero(self.point_of >= 0)[:, 0]
        points = self.point_of[keypoints]
        order = torch.argsort(points, stable=True)
        keypoints, points = keypoints[order], points[order]
        return keypoints, points, segment_ptr(points, len(self.xyz))

    def delete_points(self, ids):
        self.alive[ids] = False
        self.point_of[torch.isin(self.point_of, ids)] = -1

    def kill_points(self, mask):
        """Delete the points of a (num points,) mask."""
        self.alive &= ~mask
        if len(mask):
            self.point_of[(self.point_of >= 0) & mask[self.point_of.clamp_min(0)]] = -1

    def remove_dead(self):
        """Delete points with fewer than two observations."""
        lengths = self.track_lengths()
        dead = self.alive & (lengths < 2)
        if bool(dead.any()):
            self.delete_points(torch.nonzero(dead)[:, 0])

    def compact(self):
        """Drop dead points from the arrays and renumber the live ones."""
        keep = self.alive
        if bool(keep.all()):
            return
        new_id = torch.cumsum(keep.long(), 0) - 1
        observed = self.point_of >= 0
        self.point_of[observed] = new_id[self.point_of[observed]]
        self.xyz = self.xyz[keep]
        self.alive = self.alive[keep]

    def squared_errors(self, keypoints, points_xyz):
        """Squared reprojection errors in pixels (COLMAP's CalculateSquaredReprojectionError: max if the
        point is not in front of the camera)."""
        images = self.image_of[keypoints]
        in_camera = (self.rotation[images] * points_xyz[:, None, :]).sum(-1) + self.translation[images]
        pixels, valid = self.model.project(self.params[self.camera[images]], in_camera)
        errors = ((pixels - self.xy[keypoints]) ** 2).sum(-1)
        return torch.where(valid, errors, torch.full_like(errors, float("inf")))

    def angular_errors(self, keypoints, points_xyz):
        """COLMAP's CalculateAngularReprojectionError (pi where the ray is invalid)."""
        rays, valid = self.rays()
        images = self.image_of[keypoints]
        in_camera = (self.rotation[images] * points_xyz[:, None, :]).sum(-1) + self.translation[images]
        cosine = (rays[keypoints] * in_camera).sum(-1) / in_camera.norm(dim=-1)
        errors = torch.arccos(torch.clamp(cosine, -1.0, 1.0))
        return torch.where(valid[keypoints], errors, torch.full_like(errors, torch.pi))

    # Input and output --------------------------------------------------------------------------------------

    @classmethod
    def from_reconstruction(cls, reconstruction, graph, device):
        """The state of a pycolmap.Reconstruction (cameras of one model, images with their keypoints, poses
        where registered) and the verified matches of its pycolmap.CorrespondenceGraph. Images in image id
        order, cameras in camera id order; the reconstruction's 3D points are not used."""
        image_ids = sorted(reconstruction.images)
        camera_ids = sorted(reconstruction.cameras)
        camera_index = {camera_id: index for index, camera_id in enumerate(camera_ids)}
        image_index = {image_id: index for index, image_id in enumerate(image_ids)}
        cameras = [reconstruction.cameras[camera_id] for camera_id in camera_ids]
        sizes, groups, poses, keypoints = [], [], [], []
        for image_id in image_ids:
            image = reconstruction.images[image_id]
            camera = reconstruction.cameras[image.camera_id]
            sizes.append((camera.height, camera.width))
            groups.append(camera_index[image.camera_id])
            poses.append(image.cam_from_world().inverse().matrix() if image.has_pose else np.full((3, 4), np.nan))
            keypoints.append(np.asarray([point.xy for point in image.points2D], dtype=np.float64).reshape(-1, 2))
        verified = []
        for pair_id in graph.image_pairs():
            first, second = pycolmap.pair_id_to_image_pair(pair_id)
            if first not in image_index or second not in image_index:
                continue
            matches = np.asarray(graph.extract_two_view_geometry(first, second, True).inlier_matches, dtype=np.int64)
            i, j = image_index[first], image_index[second]
            if i > j:
                i, j, matches = j, i, matches[:, ::-1]
            verified.append((i, j, matches.reshape(-1, 2)))
        verified.sort(key=lambda pair: pair[:2])
        poses = np.concatenate([np.asarray(poses), np.tile([[[0, 0, 0, 1.0]]], (len(poses), 1, 1))], axis=1)
        scene = dict(names=tuple(reconstruction.images[image_id].name for image_id in image_ids),
                     sizes=np.asarray(sizes, dtype=np.int64).reshape(-1, 2), poses=poses, groups=np.asarray(groups),
                     params=np.stack([np.asarray(camera.params, dtype=np.float64) for camera in cameras]),
                     keypoints=keypoints, verified=verified)
        state = cls(scene, cameras[0].model.name, device)
        state.image_ids, state.camera_ids = image_ids, camera_ids
        return state

    def write_to(self, reconstruction):
        """Write the cameras, poses and 3D points into the reconstruction of from_reconstruction (its earlier
        points removed; images registered here become registered)."""
        params = self.params.cpu().numpy()
        for index, camera_id in enumerate(self.camera_ids):
            reconstruction.cameras[camera_id].params = params[index]
        registered = self.registered.cpu().numpy()
        rotation, translation = self.rotation.cpu().numpy(), self.translation.cpu().numpy()
        for index, image_id in enumerate(self.image_ids):
            if not registered[index]:
                continue
            image = reconstruction.images[image_id]
            pose = pycolmap.Rigid3d(np.column_stack((rotation[index], translation[index])))
            was_registered = image.has_pose
            reconstruction.frames[image.frame_id].set_cam_from_world(image.camera_id, pose)
            if not was_registered:
                reconstruction.register_frame(image.frame_id)
        for point_id in list(reconstruction.point3D_ids()):
            reconstruction.delete_point3D(point_id)
        if not self.num_points:
            return
        self.compact()
        keypoints, points, ptr = (tensor.cpu().numpy() for tensor in self.observations())
        images = self.image_of.cpu().numpy()[keypoints]
        local = keypoints - self.image_offset.cpu().numpy()[images]
        image_ids = np.asarray(self.image_ids)[images]
        xyz = self.xyz.cpu().numpy()
        color = np.zeros(3, dtype=np.uint8)
        for point in range(len(xyz)):
            track = pycolmap.Track()
            for k in range(ptr[point], ptr[point + 1]):
                track.add_element(int(image_ids[k]), int(local[k]))
            reconstruction.add_point3D(xyz[point], track, color)
