"""Keystone refinement: rounds of triangulation and bundle adjustment at the current cameras.

The initial cameras come from any source; matches are verified once and linked into tracks by COLMAP's
correspondence graph. Every round triangulates, at the current cameras, all matches that have no 3D point
yet, and then runs COLMAP's iterative global refinement: bundle adjustment, track completion, track merging
and outlier filtering. Points of earlier rounds are kept: each has passed the filter at the cameras of the
round before. Images that come without an initial camera are registered against the 3D points after the
first round.
Requires pycolmap >= 4.2.
"""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import logging
import os
from time import perf_counter

import numpy as np
import poselib
import pycolmap

from keystone.cameras import group_cameras, read_initial_cameras


LOGGER = logging.getLogger(__name__)

NUM_ROUNDS = 5  # Rounds of triangulation and refinement.
NUM_INNER_ITERATIONS = 5  # Iterations of the inner loop of a round.
MIN_OBSERVATION_CHANGE = 0.001  # The inner loop stops below this fraction of changed observations.
BA_MAX_ITERATIONS = 100
VERIFICATION_MAX_ERROR = 4.0  # Pixels, two-view RANSAC.
MIN_NUM_INLIERS = 15  # Verified matches of a pair.
PLANAR_INLIER_RATIO = 0.9  # Homography inliers over epipolar inliers, from which a pair counts as planar.
MAX_ANGLE_ERROR = 2.0  # Degrees, between a viewing ray and its triangulated point.
MAX_REPROJECTION_ERROR = 4.0  # Pixels, for track completion, merging and filtering.
MIN_TRIANGULATION_ANGLE = 1.5  # Degrees.


def verify_pair(points1, points2, matches, cameras, seed):
    """Inlier matches of an image pair from PoseLib RANSAC.

    The epipolar model is a fundamental matrix, or a relative pose when the intrinsics are known
    (cameras: the two PoseLib cameras, else None). When a homography explains nearly all of its inliers,
    the pair is planar or a pure rotation and the epipolar model is not reliable: the homography's
    inliers are kept instead.
    """
    matches = matches[np.sort(np.unique(matches, axis=0, return_index=True)[1])]
    if len(matches) < MIN_NUM_INLIERS:
        return None
    a, b = points1[matches[:, 0]], points2[matches[:, 1]]
    options = dict(max_epipolar_error=VERIFICATION_MAX_ERROR, max_reproj_error=VERIFICATION_MAX_ERROR,
                   max_iterations=10000, success_prob=0.999, seed=seed)
    if cameras is None:
        _, info = poselib.estimate_fundamental(a, b, options, {})
    else:
        _, info = poselib.estimate_relative_pose(a, b, *cameras, options, {})
    inliers = np.asarray(info["inliers"], dtype=bool)
    _, info = poselib.estimate_homography(a, b, dict(options, max_iterations=256), {})
    planar = np.asarray(info["inliers"], dtype=bool)
    if len(planar) and planar.sum() >= PLANAR_INLIER_RATIO * inliers.sum():
        inliers = planar
    if len(inliers) == 0 or inliers.sum() < MIN_NUM_INLIERS:
        return None
    return matches[inliers]


def verify_matches(predictions, matches, camera_model, shared_camera):
    """Initial cameras of a scene and its verified matches; shared by the CPU and GPU backends.

    Returns a dict: names, sizes (N, 2) as (height, width), calibrated, poses (N, 4, 4) camera-to-world
    (NaN without an initial pose), groups (camera index per image), params (cameras, model parameters),
    keypoints (list of (n_i, 2) arrays), verified (list of (i, j, inlier matches)), num_pairs.
    Images without an initial pose take the median initial intrinsics.
    """
    names = tuple(matches["image_names"].asstr()[:])
    sizes = np.asarray(matches["original_image_sizes"])
    calibrated = "input_intrinsics" in predictions
    poses, intrinsics = read_initial_cameras(predictions, names)
    groups, params = group_cameras(intrinsics, sizes, shared_camera and not calibrated)
    if camera_model != "PINHOLE":  # One focal length: f, cx, cy.
        params = np.column_stack((params[:, :2].mean(axis=1), params[:, 2:]))
    if camera_model == "RADIAL":  # f, cx, cy, k1, k2; predicted cameras start without distortion.
        distortion = np.zeros((len(params), 2))
        if calibrated:
            rows = {name: row for row, name in enumerate(predictions["image_names"].asstr()[:])}
            known = np.asarray(predictions["input_distortion"])[[rows[name] for name in names]]
            distortion[groups] = known
        params = np.column_stack((params, distortion))
    params = params.astype(np.float64)
    keypoints = [np.asarray(matches[f"features/{index}/feats"], dtype=np.float64) for index in range(len(names))]

    def poselib_camera(index):
        height, width = map(int, sizes[index])
        return dict(model=camera_model, width=width, height=height, params=list(params[groups[index]]))

    pairs = sorted(tuple(map(int, pair.attrs["image_indices"])) for pair in matches["matches"].values())

    def verify(job):
        seed, (i, j) = job
        pair_matches = matches[f"matches/{i}_{j}/matches"][:].astype(np.int64)
        cameras = (poselib_camera(i), poselib_camera(j)) if calibrated else None
        return verify_pair(keypoints[i], keypoints[j], pair_matches, cameras, seed)

    verified = []
    with ThreadPoolExecutor(len(os.sched_getaffinity(0))) as executor:  # PoseLib releases the GIL.
        for (i, j), inliers in zip(pairs, executor.map(verify, enumerate(pairs))):
            if inliers is not None:
                verified.append((i, j, inliers))
    return dict(names=names, sizes=sizes, calibrated=calibrated, poses=poses, groups=groups, params=params,
                keypoints=keypoints, verified=verified, num_pairs=len(pairs))


def build_reconstruction(predictions, matches, camera_model, shared_camera):
    """Cameras at their initial poses, and the correspondence graph of the verified matches.

    Images without an initial pose are added unregistered, with the median initial intrinsics.
    """
    scene = verify_matches(predictions, matches, camera_model, shared_camera)
    groups, params, sizes, poses = scene["groups"], scene["params"], scene["sizes"], scene["poses"]
    reconstruction = pycolmap.Reconstruction()
    graph = pycolmap.CorrespondenceGraph()
    for index, name in enumerate(scene["names"]):
        image_id, camera_id = index + 1, int(groups[index]) + 1
        if camera_id not in reconstruction.cameras:
            height, width = map(int, sizes[index])
            reconstruction.add_camera_with_trivial_rig(pycolmap.Camera(
                camera_id=camera_id, model=camera_model, width=width, height=height,
                params=params[groups[index]], has_prior_focal_length=True))
        keypoints = scene["keypoints"][index]
        image = pycolmap.Image(name=name, image_id=image_id, camera_id=camera_id, keypoints=keypoints)
        if np.isfinite(poses[index]).all():
            reconstruction.add_image_with_trivial_frame(image, pycolmap.Rigid3d(poses[index, :3]).inverse())
        else:
            reconstruction.add_image_with_trivial_frame(image)
        graph.add_image(image_id, len(keypoints))
    for i, j, inliers in scene["verified"]:
        geometry = pycolmap.TwoViewGeometry()
        geometry.config = pycolmap.TwoViewGeometryConfiguration.UNCALIBRATED
        geometry.inlier_matches = inliers.astype(np.uint32)
        graph.add_two_view_geometry(i + 1, j + 1, geometry)
    graph.finalize()
    return reconstruction, graph, dict(num_pairs=scene["num_pairs"], num_verified_pairs=len(scene["verified"]))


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


def refine_shared_intrinsics(reconstruction, graph, components, ba_options):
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
        MAX_REPROJECTION_ERROR, MIN_TRIANGULATION_ANGLE)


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


def refine(reconstruction, graph, refine_intrinsics, refine_principal_point):
    """Refine all cameras in place over NUM_ROUNDS rounds. Returns whether any 3D points remain.

    Images without a camera are registered at the end of the first round.
    """
    tri_options = pycolmap.IncrementalTriangulatorOptions()
    tri_options.create_max_angle_error = tri_options.continue_max_angle_error = MAX_ANGLE_ERROR
    tri_options.merge_max_reproj_error = tri_options.complete_max_reproj_error = MAX_REPROJECTION_ERROR
    tri_options.min_angle = MIN_TRIANGULATION_ANGLE
    tri_options.ignore_two_view_tracks = False  # Points seen in only two images are kept.
    tri_options.random_seed = 0
    mapper_options = pycolmap.IncrementalMapperOptions()
    mapper_options.filter_max_reproj_error = MAX_REPROJECTION_ERROR
    mapper_options.filter_min_tri_angle = MIN_TRIANGULATION_ANGLE
    mapper_options.abs_pose_refine_focal_length = mapper_options.abs_pose_refine_extra_params = refine_intrinsics
    mapper_options.random_seed = 0
    ba_options = pycolmap.BundleAdjustmentOptions()
    ba_options.refine_focal_length = ba_options.refine_extra_params = refine_intrinsics  # Focal length, k1, k2.
    ba_options.refine_principal_point = refine_principal_point
    ba_options.refine_sensor_from_rig = False
    ba_options.print_summary = False
    ba_options.ceres.loss_function_type = pycolmap.LossFunctionType.SOFT_L1
    ba_options.ceres.solver_options.max_num_iterations = BA_MAX_ITERATIONS
    ba_options.ceres.solver_options.function_tolerance = 1e-6

    components = connected_components(graph)
    component_cameras = [{reconstruction.images[image_id].camera_id for image_id in ids} for ids in components]
    shared = refine_intrinsics and any(a & b for index, a in enumerate(component_cameras)
                                       for b in component_cameras[index + 1:])
    component_ba_options = deepcopy(ba_options)
    if shared:  # A camera shared by several components is refined once per round, over all of them.
        component_ba_options.refine_focal_length = component_ba_options.refine_extra_params = False
        component_ba_options.refine_principal_point = False

    num_missing = len(reconstruction.images) - reconstruction.num_reg_images()
    num_added = 0
    for round_index in range(NUM_ROUNDS):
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
                    max_num_refinements=NUM_INNER_ITERATIONS, max_refinement_change=MIN_OBSERVATION_CHANGE,
                    options=mapper_options, ba_options=component_ba_options, tri_options=tri_options,
                    normalize_reconstruction=False)
                if round_index == 0 and num_missing:
                    num_added += register_images(mapper, mapper_options, tri_options)
            mapper.end_reconstruction(discard=False)
            if model is not reconstruction:
                copy_component(reconstruction, model, image_ids)
        if shared:
            refine_shared_intrinsics(reconstruction, graph, components, ba_options)
        if round_index == 0 and num_missing:
            LOGGER.info("Registered %d of %d images without an initial camera", num_added, num_missing)
        LOGGER.info("Round %d/%d: %d points, %d observations", round_index + 1, NUM_ROUNDS,
                    reconstruction.num_points3D(), reconstruction.compute_num_observations())
    return reconstruction.num_points3D() > 0


def refine_scene(predictions, matches, camera_model="PINHOLE", shared_camera=False, refine_principal_point=None):
    """Refine the cameras of a scene.

    predictions, matches: the scene's groups of the feed-forward and matching result files.
    shared_camera: one camera per image size instead of one per image.
    refine_principal_point: by default, refined for a shared camera and fixed for separate cameras.
    Known intrinsics stay fixed.
    Returns the pycolmap reconstruction and a short report. If no 3D points remain (too few verified
    matches, or initial cameras too far off to triangulate), the initial cameras are returned and the
    report says refined: false.
    """
    start = perf_counter()
    calibrated = "input_intrinsics" in predictions
    if refine_principal_point is None:
        refine_principal_point = shared_camera
    reconstruction, graph, report = build_reconstruction(predictions, matches, camera_model, shared_camera)
    report["verification_seconds"] = perf_counter() - start
    start = perf_counter()
    initial = deepcopy(reconstruction)
    report["refined"] = refine(reconstruction, graph, refine_intrinsics=not calibrated,
                               refine_principal_point=refine_principal_point and not calibrated)
    if not report["refined"]:
        LOGGER.warning("No 3D points left after the refinement: keeping the initial cameras")
        reconstruction = initial
    reconstruction.update_point_3d_errors()
    report.update(refinement_seconds=perf_counter() - start, num_points=reconstruction.num_points3D(),
                  num_observations=reconstruction.compute_num_observations(),
                  mean_reprojection_error=reconstruction.compute_mean_reprojection_error())
    return reconstruction, report
