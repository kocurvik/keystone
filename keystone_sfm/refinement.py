"""Keystone refinement: rounds of triangulation and bundle adjustment at the current cameras.

The initial cameras come from any source; matches are verified once and linked into tracks by COLMAP's
correspondence graph. Every round triangulates, at the current cameras, all matches that have no 3D point
yet, and then runs COLMAP's iterative global refinement: bundle adjustment, track completion, track merging
and outlier filtering. Points of earlier rounds are kept: each has passed the filter at the cameras of the
round before. Images that come without a pose are registered against the 3D points after the first round.

The cameras can be of any COLMAP model (keystone_sfm.CAMERA_MODELS). Before verification, keypoints of cameras
with distortion are moved to the pinhole camera of the same focal length and principal point.
The rounds run on the CPU (COLMAP and Ceres, run_rounds) or on the GPU (keystone_sfm.gpu.refinement, the same
steps batched in torch), by options.backend.
Requires pycolmap >= 4.2.
"""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict
import logging
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import poselib
import pycolmap

from keystone_sfm.camera_models import (POSELIB_MODELS, convert_camera, has_distortion, pinhole_of, poselib_camera,
                                    undistort)
from keystone_sfm.cameras import Cameras
from keystone_sfm.options import RefinementOptions, options as make_options


LOGGER = logging.getLogger(__name__)


def verify_pair(points1, points2, matches, cameras, seed, options):
    """Inlier matches of an image pair from PoseLib RANSAC.

    The epipolar model is a fundamental matrix, or a relative pose when the intrinsics are known
    (cameras: the two PoseLib cameras, else None). When a homography explains nearly all of its inliers,
    the pair is planar or a pure rotation and the epipolar model is not reliable: the homography's
    inliers are kept instead.
    """
    matches = matches[np.sort(np.unique(matches, axis=0, return_index=True)[1])]
    matches = matches[np.isfinite(points1[matches[:, 0]]).all(axis=1) & np.isfinite(points2[matches[:, 1]]).all(axis=1)]
    if len(matches) < options.min_num_inliers:
        return None
    a, b = points1[matches[:, 0]], points2[matches[:, 1]]
    ransac = dict(max_epipolar_error=options.verification_max_error, max_reproj_error=options.verification_max_error,
                  max_iterations=10000, success_prob=0.999, seed=seed)
    if cameras is None:
        _, info = poselib.estimate_fundamental(a, b, ransac, {})
    else:
        _, info = poselib.estimate_relative_pose(a, b, *cameras, ransac, {})
    inliers = np.asarray(info["inliers"], dtype=bool)
    _, info = poselib.estimate_homography(a, b, dict(ransac, max_iterations=256), {})
    planar = np.asarray(info["inliers"], dtype=bool)
    if len(planar) and planar.sum() >= options.planar_inlier_ratio * inliers.sum():
        inliers = planar
    if len(inliers) == 0 or inliers.sum() < options.min_num_inliers:
        return None
    return matches[inliers]


def default_num_threads():
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1


def exif_key(path, size):
    """Camera make, model and focal length from the EXIF of an image, with its size."""
    from PIL import ExifTags, Image
    with Image.open(path) as image:
        exif = image.getexif()
        details = exif.get_ifd(ExifTags.IFD.Exif)
    return (exif.get(ExifTags.Base.Make), exif.get(ExifTags.Base.Model),
            str(details.get(ExifTags.Base.FocalLength)), tuple(size))


def sharing_groups(sharing, image_names, sizes, image_paths=None):
    """Camera index per image from the camera_sharing option (see RefinementOptions)."""
    count = len(image_names)
    if sharing == "image":
        return np.arange(count)
    if sharing == "size":
        return np.unique(sizes, axis=0, return_inverse=True)[1].reshape(-1)
    if sharing == "single":
        return np.zeros(count, dtype=np.int64)
    if sharing == "exif":
        if image_paths is None:
            raise ValueError("camera_sharing 'exif' needs the image files: pass images to refine()")
        keys = [exif_key(path, size) for path, size in zip(image_paths, sizes)]
        return np.unique([str(key) for key in keys], return_inverse=True)[1].reshape(-1)
    sharing = list(sharing)
    index = {name: row for row, name in enumerate(image_names)}

    def row(item):
        if isinstance(item, str):
            if item not in index:
                raise ValueError(f"Unknown image {item!r} in camera_sharing")
            return index[item]
        if not 0 <= int(item) < count:
            raise ValueError(f"Image index {item} in camera_sharing out of range")
        return int(item)

    if all(isinstance(item, (list, tuple)) for item in sharing):  # Groups of images.
        groups = np.full(count, -1)
        for number, group in enumerate(sharing):
            for item in group:
                if groups[row(item)] >= 0:
                    raise ValueError(f"Image {item!r} is in two groups of camera_sharing")
                groups[row(item)] = number
        alone = groups < 0
        groups[alone] = len(sharing) + np.arange(alone.sum())
        return np.unique(groups, return_inverse=True)[1].reshape(-1)
    if len(sharing) != count:
        raise ValueError(f"camera_sharing as a list of camera ids needs one id per image ({count}), got {len(sharing)}")
    return np.unique([str(item) for item in sharing], return_inverse=True)[1].reshape(-1)


def initial_cameras(cameras, sizes, groups, camera_model):
    """The pycolmap camera of every group.

    The cameras of a group are converted to the camera model (default: theirs) and start at the median of
    their parameters; fixed cameras shared by several images keep the parameters of the first image.
    """
    per_image = cameras.colmap_cameras(sizes)
    result = []
    for group in range(groups.max() + 1):
        members = np.flatnonzero(groups == group)
        if len({tuple(sizes[index]) for index in members}) > 1:
            raise ValueError("Images of different sizes share a camera: use camera_sharing 'size' or 'exif'")
        models = {per_image[index].model.name for index in members}
        model = camera_model or (next(iter(models)) if len(models) == 1 else None)
        if model is None:
            raise ValueError(f"Shared cameras of different models {sorted(models)}: set camera_model")
        first = deepcopy(per_image[members[0]])
        if cameras.fixed:
            if any(not np.allclose(per_image[index].params, first.params) for index in members):
                LOGGER.warning("Camera %d: the fixed cameras of the images that share it differ; keeping the first",
                               group + 1)
        elif len(models) == 1:  # The median in the input model, then converted (as the paper code).
            first.params = np.median([per_image[index].params for index in members], axis=0)
        else:
            converted = [convert_camera(per_image[index], model) for index in members]
            first = deepcopy(converted[0])
            first.params = np.median([c.params for c in converted], axis=0)
        result.append(convert_camera(first, model))
    return result


def build_reconstruction(cameras, matches, options, image_paths=None):
    """Cameras at their initial poses, and the correspondence graph of the verified matches.

    Images without an initial pose are added unregistered. Returns the reconstruction, the graph and a report.
    """
    names, sizes = matches.image_names, matches.image_sizes
    cameras = cameras.select(names)
    groups = sharing_groups(options.camera_sharing, names, sizes, image_paths or matches.image_paths)
    group_cameras = initial_cameras(cameras, sizes, groups, options.camera_model)

    reconstruction = pycolmap.Reconstruction()
    graph = pycolmap.CorrespondenceGraph()
    for index, name in enumerate(names):
        image_id, camera_id = index + 1, int(groups[index]) + 1
        if camera_id not in reconstruction.cameras:
            camera = deepcopy(group_cameras[groups[index]])
            camera.camera_id, camera.has_prior_focal_length = camera_id, True
            reconstruction.add_camera_with_trivial_rig(camera)
        image = pycolmap.Image(name=name, image_id=image_id, camera_id=camera_id, keypoints=matches.keypoints[index])
        if np.isfinite(cameras.cam_from_world[index]).all():
            reconstruction.add_image_with_trivial_frame(image, pycolmap.Rigid3d(cameras.cam_from_world[index]))
        else:
            reconstruction.add_image_with_trivial_frame(image)
        graph.add_image(image_id, len(matches.keypoints[index]))

    # Verification: a fundamental matrix, or a relative pose with the initial cameras. Keypoints stay as they
    # are for cameras without distortion and, for a relative pose, for cameras that PoseLib takes directly;
    # others are moved to the pinhole camera of the same focal length and principal point.
    relative_pose = options.verification == "relative_pose" or (options.verification == "auto" and cameras.fixed)
    verification = {}
    for group, camera in enumerate(group_cameras):
        if relative_pose and camera.model.name in POSELIB_MODELS:
            verification[group] = (None, poselib_camera(camera))
        elif not has_distortion(camera):
            verification[group] = (None, poselib_camera(pinhole_of(camera)))
        else:
            verification[group] = (camera, poselib_camera(pinhole_of(camera)))
    points = [points if verification[groups[index]][0] is None else undistort(verification[groups[index]][0], points)
              for index, points in enumerate(matches.keypoints)]

    pairs = list(matches.pairs)

    def verify(job):
        seed, (i, j) = job
        pair_cameras = (verification[groups[i]][1], verification[groups[j]][1]) if relative_pose else None
        return verify_pair(points[i], points[j], matches.pairs[i, j], pair_cameras, seed, options)

    num_verified = 0
    with ThreadPoolExecutor(options.num_threads or default_num_threads()) as executor:  # PoseLib releases the GIL.
        for (i, j), inliers in zip(pairs, executor.map(verify, enumerate(pairs))):
            if inliers is None:
                continue
            geometry = pycolmap.TwoViewGeometry()
            geometry.config = pycolmap.TwoViewGeometryConfiguration.UNCALIBRATED
            geometry.inlier_matches = inliers.astype(np.uint32)
            graph.add_two_view_geometry(i + 1, j + 1, geometry)
            num_verified += 1
    graph.finalize()
    report = dict(num_pairs=len(pairs), num_verified_pairs=num_verified, num_cameras=len(group_cameras),
                  fixed_intrinsics=cameras.fixed, verification="relative_pose" if relative_pose else "fundamental")
    return reconstruction, graph, report


def connected_components(graph):
    """Sets of image ids connected by verified pairs."""
    neighbors = {}
    for pair_id in graph.image_pairs():
        i, j = pycolmap.pair_id_to_image_pair(pair_id)
        neighbors.setdefault(i, set()).add(j)
        neighbors.setdefault(j, set()).add(i)
    components, unseen = [], set(neighbors)
    while unseen:
        component, stack = set(), [min(unseen)]
        while stack:
            image_id = stack.pop()
            if image_id not in component:
                component.add(image_id)
                stack.extend(neighbors[image_id] - component)
        unseen -= component
        components.append(component)
    return components


def component_model(reconstruction, graph, image_ids):
    """The model of one component (the reconstruction itself if it is the only one) and its mapper cache.

    Components are refined separately, since each has its own gauge.
    """
    model = reconstruction
    if image_ids != set(reconstruction.images):
        model = pycolmap.Reconstruction()
        registered = set(reconstruction.reg_image_ids())
        for image_id in sorted(image_ids):
            image = reconstruction.images[image_id]
            if image.camera_id not in model.cameras:
                model.add_camera_with_trivial_rig(deepcopy(reconstruction.cameras[image.camera_id]))
            keypoints = np.asarray([point.xy for point in image.points2D]).reshape(-1, 2)
            copy = pycolmap.Image(name=image.name, image_id=image_id, camera_id=image.camera_id, keypoints=keypoints)
            model.add_image_with_trivial_frame(copy, *([image.cam_from_world()] if image_id in registered else []))
        for point in reconstruction.points3D.values():
            if all(element.image_id in image_ids for element in point.track.elements):
                model.add_point3D(point.xyz, point.track, point.color)
    cache = pycolmap.DatabaseCache()
    for camera in model.cameras.values():
        cache.add_camera(camera)
    for rig in model.rigs.values():
        cache.add_rig(rig)
    for frame in model.frames.values():
        cache.add_frame(frame)
    for image in model.images.values():
        cache.add_image(image)
    for pair_id in graph.image_pairs():
        i, j = pycolmap.pair_id_to_image_pair(pair_id)
        if i in image_ids and j in image_ids:
            cache.correspondence_graph.add_two_view_geometry(i, j, graph.extract_two_view_geometry(i, j, True))
    cache.correspondence_graph.finalize()
    return model, cache


def copy_component(reconstruction, model, image_ids):
    """Write the refined cameras and points of a component model back into the reconstruction."""
    for point_id, point in list(reconstruction.points3D.items()):
        if any(element.image_id in image_ids for element in point.track.elements):
            reconstruction.delete_point3D(point_id)
    registered = set(reconstruction.reg_image_ids())
    for image_id in model.reg_image_ids():
        image = model.images[image_id]
        reconstruction.cameras[image.camera_id].params = model.cameras[image.camera_id].params.copy()
        reconstruction.frames[image.frame_id].set_cam_from_world(image.camera_id, image.cam_from_world())
        if image_id not in registered:
            reconstruction.register_frame(image.frame_id)
    for point in model.points3D.values():
        reconstruction.add_point3D(point.xyz, point.track, point.color)


def refine_shared_intrinsics(reconstruction, graph, components, ba_options, options):
    """One bundle adjustment over all components, for cameras that several components share.

    Two poses per component stay fixed to keep its frame and scale.
    """
    ba_config = pycolmap.BundleAdjustmentConfig()
    for image_ids in components:
        observed = sorted(image_id for image_id in image_ids if reconstruction.images[image_id].num_points3D > 0)
        for image_id in observed:
            ba_config.add_image(image_id)
        for image_id in observed[:2]:
            ba_config.set_constant_rig_from_world_pose(reconstruction.images[image_id].frame_id)
    pycolmap.create_default_bundle_adjuster(ba_options, ba_config, reconstruction).solve()
    pycolmap.ObservationManager(reconstruction, graph).filter_all_points3D(
        options.max_reprojection_error, options.min_triangulation_angle)


def register_images(mapper, mapper_options, tri_options):
    """Register the images without a camera against the 3D points, as COLMAP's incremental mapper does.

    One image at a time, the one that sees the most points first (pose from 2D-3D matches with RANSAC);
    its matches are triangulated right away, so that the next images can register against them.
    Returns the number of registered images.
    """
    count = 0
    while True:
        for image_id in mapper.find_next_images(mapper_options, False):
            if mapper.register_next_image(mapper_options, image_id):
                mapper.triangulate_image(tri_options, image_id)
                count += 1
                break
        else:
            return count


def run_rounds(reconstruction, graph, options, fixed=False):
    """Refine all cameras in place over options.num_rounds rounds. Returns whether any 3D points remain.

    Images without a camera are registered at the end of the first round. fixed: keep all intrinsics.
    """
    focal = options.refine_focal_length and not fixed
    principal = options.refine_principal_point and not fixed
    extra = options.refine_extra_params and not fixed

    tri_options = pycolmap.IncrementalTriangulatorOptions()
    tri_options.create_max_angle_error = tri_options.continue_max_angle_error = options.max_angle_error
    tri_options.merge_max_reproj_error = tri_options.complete_max_reproj_error = options.max_reprojection_error
    tri_options.min_angle = options.min_triangulation_angle
    tri_options.ignore_two_view_tracks = False  # Points seen in only two images are kept.
    tri_options.random_seed = 0
    mapper_options = pycolmap.IncrementalMapperOptions()
    mapper_options.filter_max_reproj_error = options.max_reprojection_error
    mapper_options.filter_min_tri_angle = options.min_triangulation_angle
    mapper_options.abs_pose_refine_focal_length = focal
    mapper_options.abs_pose_refine_extra_params = extra
    mapper_options.random_seed = 0
    ba_options = pycolmap.BundleAdjustmentOptions()
    ba_options.refine_focal_length = focal
    ba_options.refine_extra_params = extra  # The distortion parameters of the camera model.
    ba_options.refine_principal_point = principal
    ba_options.refine_sensor_from_rig = False
    ba_options.print_summary = False
    ba_options.ceres.loss_function_type = pycolmap.LossFunctionType.SOFT_L1
    ba_options.ceres.solver_options.max_num_iterations = options.ba_max_iterations
    ba_options.ceres.solver_options.function_tolerance = options.ba_function_tolerance

    components = connected_components(graph)
    component_cameras = [{reconstruction.images[image_id].camera_id for image_id in ids} for ids in components]
    shared = (focal or principal or extra) and any(a & b for index, a in enumerate(component_cameras)
                                                   for b in component_cameras[index + 1:])
    component_ba_options = deepcopy(ba_options)
    if shared:  # A camera shared by several components is refined once per round, over all of them.
        component_ba_options.refine_focal_length = component_ba_options.refine_extra_params = False
        component_ba_options.refine_principal_point = False

    num_missing = len(reconstruction.images) - reconstruction.num_reg_images()
    num_added = 0
    for round_index in range(options.num_rounds):
        for image_ids in components:
            if not image_ids & set(reconstruction.reg_image_ids()):
                continue  # No camera to start from.
            model, cache = component_model(reconstruction, graph, image_ids)
            mapper = pycolmap.IncrementalMapper(cache)
            mapper.begin_reconstruction(model)
            for image_id in sorted(model.reg_image_ids()):
                mapper.triangulate_image(tri_options, image_id)
            if model.num_points3D():
                mapper.iterative_global_refinement(
                    max_num_refinements=options.num_inner_iterations,
                    max_refinement_change=options.min_observation_change,
                    options=mapper_options, ba_options=component_ba_options, tri_options=tri_options,
                    normalize_reconstruction=False)
                if round_index == 0 and num_missing:
                    num_added += register_images(mapper, mapper_options, tri_options)
            mapper.end_reconstruction(discard=False)
            if model is not reconstruction:
                copy_component(reconstruction, model, image_ids)
        if shared:
            refine_shared_intrinsics(reconstruction, graph, components, ba_options, options)
        if round_index == 0 and num_missing:
            LOGGER.info("Registered %d of %d images without an initial camera", num_added, num_missing)
        LOGGER.info("Round %d/%d: %d points, %d observations", round_index + 1, options.num_rounds,
                    reconstruction.num_points3D(), reconstruction.compute_num_observations())
    return reconstruction.num_points3D() > 0


def run_rounds_on_backend(reconstruction, graph, options, fixed=False):
    """run_rounds on options.backend: the GPU (keystone_sfm.gpu.refinement) when asked or, for "auto", when CUDA
    is available, falling back to the CPU for scenes it does not support and when the GPU runs out of memory
    (the GPU backend changes the reconstruction only at its end). Returns the backend used ("cpu" or "gpu") and
    whether any 3D points remain."""
    if options.backend != "cpu":
        import torch
        if torch.cuda.is_available():
            from keystone_sfm.gpu import refinement as rounds, release_cached_memory
            explicit = LOGGER.warning if options.backend == "gpu" else LOGGER.info
            try:
                return "gpu", rounds.run_rounds(reconstruction, graph, options, fixed)
            except rounds.Unsupported as error:
                explicit("The GPU backend does not support %s: refining on the CPU", error)
            except torch.cuda.OutOfMemoryError:
                LOGGER.warning("The GPU ran out of memory: refining on the CPU")
                release_cached_memory()
        elif options.backend == "gpu":
            LOGGER.warning("backend 'gpu' but no CUDA device is available: refining on the CPU")
    return "cpu", run_rounds(reconstruction, graph, options, fixed)


class Result:
    """The refined scene: a pycolmap.Reconstruction (cameras, images, 3D points) and a short report."""

    def __init__(self, reconstruction, report, image_names):
        self.reconstruction = reconstruction
        self.report = report
        self.image_names = tuple(image_names)

    def __repr__(self):
        r = self.report
        return (f"Result({self.reconstruction.num_reg_images()} of {len(self.image_names)} images, "
                f"{r['num_points']} points, {r['mean_reprojection_error']:.2f} px"
                f"{'' if r['refined'] else ', not refined'})")

    @property
    def refined(self):
        """False if no 3D points remained and the reconstruction holds the initial cameras."""
        return self.report["refined"]

    @property
    def cameras(self):
        """The refined Cameras, in the order of image_names (no pose where an image has none)."""
        count = len(self.image_names)
        poses, cameras = np.full((count, 3, 4), np.nan), [None] * count
        for index, name in enumerate(self.image_names):
            image = self.reconstruction.find_image_with_name(name)
            if image is None:
                continue
            cameras[index] = deepcopy(self.reconstruction.cameras[image.camera_id])
            if image.has_pose:
                poses[index] = image.cam_from_world().matrix()
        return Cameras(self.image_names, cam_from_world=poses, cameras=cameras)

    def write(self, path, text=False):
        """Write the COLMAP model to a folder (binary, or text files)."""
        Path(path).mkdir(parents=True, exist_ok=True)
        (self.reconstruction.write_text if text else self.reconstruction.write_binary)(str(path))


def refine(cameras, matches, options=None, images=None, **overrides):
    """Refine the cameras of a scene with Keystone.

    cameras: the initial Cameras (any source; images without a pose are registered).
    matches: the Matches of the images (any matcher; verified here).
    options: RefinementOptions, a dict of them, or None for the defaults; keyword arguments override them,
        e.g. refine(cameras, matches, camera_model="OPENCV", camera_sharing="size").
    images: the image files (a folder, or paths in the order of matches.image_names), for camera_sharing
        "exif" when the matches do not know them.
    Returns a Result. If no 3D points remain (too few verified matches, or initial cameras too far off to
    triangulate), it holds the initial cameras and result.refined is False.
    """
    options = make_options(RefinementOptions, options, **overrides)
    if not isinstance(cameras, Cameras):
        raise TypeError("cameras must be keystone_sfm.Cameras")
    image_paths = None
    if images is not None:
        image_paths = [Path(images) / name for name in matches.image_names] if isinstance(images, (str, Path)) \
            else [Path(path) for path in images]
    if options.refine_principal_point is None:
        options.refine_principal_point = options.camera_sharing != "image"

    if not cameras.select(matches.image_names).registered.any():
        raise ValueError("None of the images has an initial pose")
    start = perf_counter()
    reconstruction, graph, report = build_reconstruction(cameras, matches, options, image_paths)
    report["verification_seconds"] = perf_counter() - start
    start = perf_counter()
    initial = deepcopy(reconstruction)
    report["backend"], report["refined"] = run_rounds_on_backend(reconstruction, graph, options, cameras.fixed)
    if not report["refined"]:
        LOGGER.warning("No 3D points left after the refinement: keeping the initial cameras")
        reconstruction = initial
    reconstruction.update_point_3d_errors()
    bogus = [camera_id for camera_id, camera in reconstruction.cameras.items()
             if camera.has_bogus_params(0.1, 10.0, 1.0)]
    if bogus:
        LOGGER.warning("Implausible intrinsics after the refinement (cameras %s)", bogus)
    report.update(refinement_seconds=perf_counter() - start, num_points=reconstruction.num_points3D(),
                  num_registered_images=reconstruction.num_reg_images(),
                  num_observations=reconstruction.compute_num_observations(),
                  mean_reprojection_error=reconstruction.compute_mean_reprojection_error(),
                  implausible_cameras=bogus, options=asdict(options))
    return Result(reconstruction, report, matches.image_names)
