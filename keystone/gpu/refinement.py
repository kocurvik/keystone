"""Keystone refinement on the GPU; same rounds as keystone.refinement.refine (see there).

Per round: triangulate all registered images, then COLMAP's IterativeGlobalRefinement (track completion and
merging, re-triangulation, then up to 5 times: bundle adjustment, completion and merging, filtering, until
fewer than 0.1% of the observations change). Points are kept between rounds. Images without an initial camera
are registered after the first round. Connected components are refined together, each with its own gauge;
cameras shared by several components are refined once per round over all of them, as on the CPU.
"""

import logging
from time import perf_counter

import torch

from keystone.gpu.bundle import bundle_adjust
from keystone.gpu.registration import register_images
from keystone.gpu.state import SceneState
from keystone.gpu.tracks import (complete_tracks, filter_negative_depth, filter_points, merge_tracks,
                                 retriangulate, triangulate_images)
from keystone.refinement import (BA_MAX_ITERATIONS, MIN_OBSERVATION_CHANGE, NUM_INNER_ITERATIONS, NUM_ROUNDS,
                                 verify_matches)

LOGGER = logging.getLogger(__name__)


def observed_images(state):
    """Images with at least one observation, in id order."""
    observed = torch.zeros(state.num_images, dtype=torch.bool, device=state.device)
    observed[state.image_of[state.point_of >= 0]] = True
    return observed


def global_gauge(state):
    """COLMAP's TWO_CAMS_FROM_WORLD gauge per component: the first parameterized image is constant, and the
    largest baseline coordinate of the next image with a baseline is fixed."""
    constant = torch.zeros(state.num_images, dtype=torch.bool, device=state.device)
    fixed = []
    observed = observed_images(state).cpu()
    component = state.component.cpu()
    rotation, translation = state.rotation.cpu(), state.translation.cpu()
    for label in torch.unique(component[observed]).tolist():
        images = torch.nonzero(observed & (component == label))[:, 0].tolist()
        if len(images) < 2:
            continue
        first = images[0]
        constant[first] = True
        for image in images[1:]:
            baseline = translation[first] - rotation[first] @ rotation[image].T @ translation[image]
            if float(baseline.abs().max()) > 1e-9:
                fixed.append((image, int(baseline.abs().argmax())))
                break
    return constant, fixed


def adjust_global_bundle(state, free_params, constant_camera):
    """COLMAP's AdjustGlobalBundle: remove observations behind their camera, then bundle adjustment."""
    filter_negative_depth(state)
    state.remove_dead()
    if int(observed_images(state).sum()) < 2:
        return None
    constant, fixed = global_gauge(state)
    return bundle_adjust(state, free_params, constant, fixed, constant_camera, max_iterations=BA_MAX_ITERATIONS)


def iterative_global_refinement(state, free_params, constant_camera, generator):
    """COLMAP's IterativeGlobalRefinement."""
    complete_tracks(state)
    merge_tracks(state)
    retriangulate(state, generator)
    for _ in range(NUM_INNER_ITERATIONS):
        num_observations = state.num_observations()
        adjust_global_bundle(state, free_params, constant_camera)
        changed = complete_tracks(state)
        changed += merge_tracks(state)
        changed += filter_points(state)
        state.compact()
        if num_observations == 0 or changed / num_observations < MIN_OBSERVATION_CHANGE:
            break


def refine_shared_intrinsics(state, free_params):
    """One bundle adjustment over all components for cameras that several components share; the first two
    images with points of each component stay fixed."""
    observed = observed_images(state).cpu()
    constant = torch.zeros(state.num_images, dtype=torch.bool, device=state.device)
    for label in torch.unique(state.component.cpu()[observed]).tolist():
        images = torch.nonzero(observed & (state.component.cpu() == label))[:, 0][:2]
        constant[images.to(state.device)] = True
    bundle_adjust(state, free_params, constant, max_iterations=BA_MAX_ITERATIONS)
    filter_points(state)
    state.compact()


def refine(state, refine_intrinsics, refine_principal_point, generator):
    """Refine all cameras in place over NUM_ROUNDS rounds. Returns whether any 3D points remain."""
    free = state.model.free_indices(refine_intrinsics, refine_principal_point, refine_intrinsics)
    labels = state.component
    shared = False
    if refine_intrinsics:
        cameras_per_component = {}
        for camera, label in zip(state.camera.tolist(), labels.tolist()):
            if label >= 0:
                cameras_per_component.setdefault(camera, set()).add(label)
        shared = any(len(components) > 1 for components in cameras_per_component.values())
    inner_free = [] if shared else free
    constant_camera = torch.zeros(len(state.params), dtype=torch.bool, device=state.device)
    num_missing = int((~state.registered).sum())
    for round_index in range(NUM_ROUNDS):
        with_camera = torch.zeros(int(labels.max()) + 2, dtype=torch.bool, device=state.device)
        with_camera[labels[state.registered] + 1] = True
        active = with_camera[labels + 1] & (labels >= 0)
        start = perf_counter()
        triangulate_images(state, active & state.registered, generator)
        LOGGER.debug("Triangulated %d points in %.1f s", state.num_points, perf_counter() - start)
        if state.num_points:
            iterative_global_refinement(state, inner_free, constant_camera, generator)
            if round_index == 0 and num_missing:
                added = register_images(state, refine_intrinsics, generator)
                LOGGER.info("Registered %d of %d images without an initial camera", added, num_missing)
        if shared:
            refine_shared_intrinsics(state, free)
        LOGGER.info("Round %d/%d: %d points, %d observations", round_index + 1, NUM_ROUNDS,
                    state.num_points, state.num_observations())
    return state.num_points > 0


def refine_scene(predictions, matches, camera_model="PINHOLE", shared_camera=False, refine_principal_point=None,
                 device="cuda"):
    """GPU version of keystone.refinement.refine_scene: same arguments, same return values."""
    start = perf_counter()
    calibrated = "input_intrinsics" in predictions
    if refine_principal_point is None:
        refine_principal_point = shared_camera
    scene = verify_matches(predictions, matches, camera_model, shared_camera)
    report = dict(num_pairs=scene["num_pairs"], num_verified_pairs=len(scene["verified"]),
                  verification_seconds=perf_counter() - start)
    start = perf_counter()
    state = SceneState(scene, camera_model, torch.device(device))
    initial = state.to_reconstruction(with_points=False)
    generator = torch.Generator(device=state.device).manual_seed(0)
    report["refined"] = refine(state, refine_intrinsics=not calibrated,
                               refine_principal_point=refine_principal_point and not calibrated, generator=generator)
    if report["refined"]:
        reconstruction = state.to_reconstruction()
    else:
        LOGGER.warning("No 3D points left after the refinement: keeping the initial cameras")
        reconstruction = initial
    reconstruction.update_point_3d_errors()
    report.update(refinement_seconds=perf_counter() - start, num_points=reconstruction.num_points3D(),
                  num_observations=reconstruction.compute_num_observations(),
                  mean_reprojection_error=reconstruction.compute_mean_reprojection_error(), device=str(device))
    return reconstruction, report
