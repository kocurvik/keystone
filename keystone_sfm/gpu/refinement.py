"""Keystone refinement on the GPU: run_rounds of keystone_sfm.refinement (COLMAP and Ceres) as batched torch.

Per round: triangulate all registered images, then COLMAP's IterativeGlobalRefinement (track completion and
merging, re-triangulation, then up to num_inner_iterations times: bundle adjustment, completion and merging,
filtering, until fewer than min_observation_change of the observations change). Points are kept between
rounds. Images without an initial camera are registered after the first round. Connected components are
refined together, each with its own gauge; cameras shared by several components are refined once per round
over all of them, as on the CPU.
"""

import logging
import math

import torch

from keystone_sfm.camera_models import POSELIB_MODELS
from keystone_sfm.gpu.bundle import bundle_adjust
from keystone_sfm.gpu.cameras import CameraModel
from keystone_sfm.gpu.registration import register_images
from keystone_sfm.gpu.state import SceneState
from keystone_sfm.gpu.tracks import (complete_tracks, filter_negative_depth, filter_points, merge_tracks,
                                     retriangulate, triangulate_images)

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


class Unsupported(Exception):
    """A scene the GPU backend does not handle (the CPU backend refines it instead)."""


def adjust_global_bundle(state, free_params, constant_camera, options):
    """COLMAP's AdjustGlobalBundle: remove observations behind their camera, then bundle adjustment."""
    filter_negative_depth(state)
    state.remove_dead()
    if int(observed_images(state).sum()) < 2:
        return None
    constant, fixed = global_gauge(state)
    return bundle_adjust(state, free_params, constant, fixed, constant_camera, max_iterations=options.ba_max_iterations,
                         function_tolerance=options.ba_function_tolerance)


def iterative_global_refinement(state, free_params, constant_camera, generator, options):
    """COLMAP's IterativeGlobalRefinement."""
    complete_tracks(state)
    merge_tracks(state)
    retriangulate(state, generator)
    for _ in range(options.num_inner_iterations):
        num_observations = state.num_observations()
        adjust_global_bundle(state, free_params, constant_camera, options)
        changed = complete_tracks(state)
        changed += merge_tracks(state)
        changed += filter_points(state)
        state.compact()
        if num_observations == 0 or changed / num_observations < options.min_observation_change:
            break


def refine_shared_intrinsics(state, free_params, options):
    """One bundle adjustment over all components for cameras that several components share; the first two
    images with points of each component stay fixed."""
    observed = observed_images(state).cpu()
    constant = torch.zeros(state.num_images, dtype=torch.bool, device=state.device)
    for label in torch.unique(state.component.cpu()[observed]).tolist():
        images = torch.nonzero(observed & (state.component.cpu() == label))[:, 0][:2]
        constant[images.to(state.device)] = True
    bundle_adjust(state, free_params, constant, max_iterations=options.ba_max_iterations,
                  function_tolerance=options.ba_function_tolerance)
    filter_points(state)
    state.compact()


def refine(state, focal, principal, extra, generator, options):
    """Refine all cameras in place over options.num_rounds rounds. focal, principal, extra: which intrinsics
    are refined. Returns whether any 3D points remain."""
    free = state.model.free_indices(focal, principal, extra)
    labels = state.component
    shared = False
    if free:
        cameras_per_component = {}
        for camera, label in zip(state.camera.tolist(), labels.tolist()):
            if label >= 0:
                cameras_per_component.setdefault(camera, set()).add(label)
        shared = any(len(components) > 1 for components in cameras_per_component.values())
    inner_free = [] if shared else free
    constant_camera = torch.zeros(len(state.params), dtype=torch.bool, device=state.device)
    num_missing = int((~state.registered).sum())
    for round_index in range(options.num_rounds):
        with_camera = torch.zeros(int(labels.max()) + 2, dtype=torch.bool, device=state.device)
        with_camera[labels[state.registered] + 1] = True
        active = with_camera[labels + 1] & (labels >= 0)
        triangulate_images(state, active & state.registered, generator)
        if state.num_points:
            iterative_global_refinement(state, inner_free, constant_camera, generator, options)
            if round_index == 0 and num_missing:
                added = register_images(state, focal, extra, generator)
                LOGGER.info("Registered %d of %d images without an initial camera", added, num_missing)
        if shared:
            refine_shared_intrinsics(state, free, options)
        LOGGER.info("Round %d/%d: %d points, %d observations", round_index + 1, options.num_rounds,
                    state.num_points, state.num_observations())
    return state.num_points > 0


def run_rounds(reconstruction, graph, options, fixed=False, device=None):
    """keystone_sfm.refinement.run_rounds on the GPU: refine the cameras of the reconstruction in place, with
    the verified matches of the correspondence graph and the thresholds of options (RefinementOptions).
    fixed: keep all intrinsics. The reconstruction changes only at the end. Raises Unsupported for cameras of
    several models, and for images without a pose whose camera model PoseLib does not take (registration).
    Returns whether any 3D points remain."""
    models = {camera.model.name for camera in reconstruction.cameras.values()}
    if len(models) != 1:
        raise Unsupported(f"cameras of different models ({', '.join(sorted(models))})")
    model = models.pop()
    if not CameraModel.supported(model):
        raise Unsupported(f"the camera model {model}")
    if reconstruction.num_reg_images() < len(reconstruction.images) and model not in POSELIB_MODELS:
        raise Unsupported(f"registering images without a pose with the camera model {model}")
    device = torch.device(device or "cuda")
    state = SceneState.from_reconstruction(reconstruction, graph, device)
    state.max_angle_error = math.radians(options.max_angle_error)
    state.min_triangulation_angle = math.radians(options.min_triangulation_angle)
    state.max_reprojection_error = options.max_reprojection_error
    generator = torch.Generator(device=device).manual_seed(0)
    refined = refine(state, options.refine_focal_length and not fixed, bool(options.refine_principal_point) and not fixed,
                     options.refine_extra_params and not fixed, generator, options)
    if refined:
        state.write_to(reconstruction)
    return refined
