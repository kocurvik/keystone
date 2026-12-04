from copy import deepcopy

import numpy as np
import pytest
import torch

import keystone_sfm

from synthetic import make_scene, perturbed, relative_rotation_errors


MODELS = [model for model in keystone_sfm.CAMERA_MODELS]
# Their tangential and thin-prism terms trade off with the principal point and the rotations on this small
# scene (8 images on one arc): refined with the principal point fixed at its true value.
FIXED_PRINCIPAL_POINT = {"THIN_PRISM_FISHEYE", "RAD_TAN_THIN_PRISM_FISHEYE"}
BACKENDS = ["cpu", pytest.param("gpu", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA"))]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("model", MODELS)
def test_refinement_from_pinhole(model, backend):
    """Start from perturbed poses and a pinhole K (5 % focal error, no distortion); refine as the model."""
    fix_principal_point = model in FIXED_PRINCIPAL_POINT
    matches, poses, camera = make_scene(model, principal_offset=(0, 0) if fix_principal_point else (7, -5))
    initial = perturbed(poses)
    focal = np.asarray(camera.params)[list(camera.focal_length_idxs())].mean() * 1.05
    K = np.array([[focal, 0, camera.width / 2], [0, focal, camera.height / 2], [0, 0, 1]])
    cameras = keystone_sfm.Cameras(matches.image_names, cam_from_world=initial, K=K)
    before = relative_rotation_errors(poses, initial)
    result = keystone_sfm.refine(cameras, matches, camera_model=model, camera_sharing="single",
                                 refine_principal_point=not fix_principal_point, backend=backend)
    assert result.report["backend"] == backend
    refined = result.cameras
    after = relative_rotation_errors(poses, refined.cam_from_world)
    assert result.refined and result.reconstruction.num_reg_images() == len(poses)
    assert np.median(after) < 0.1 < np.median(before), (np.median(before), np.median(after))
    assert result.report["mean_reprojection_error"] < 1.0
    refined_camera = refined.cameras[0]
    true_focal = np.asarray(camera.params)[list(camera.focal_length_idxs())].mean()
    refined_focal = np.asarray(refined_camera.params)[list(refined_camera.focal_length_idxs())].mean()
    assert abs(refined_focal / true_focal - 1) < 0.01, (true_focal, refined_focal)


@pytest.mark.parametrize("backend", BACKENDS)
def test_fixed_cameras_stay_fixed(backend):
    matches, poses, camera = make_scene("RADIAL")
    cameras = keystone_sfm.Cameras(matches.image_names, cam_from_world=perturbed(poses), cameras=camera, fixed=True)
    result = keystone_sfm.refine(cameras, matches, backend=backend)
    assert result.refined and result.report["backend"] == backend
    assert all(np.allclose(c.params, camera.params) for c in result.reconstruction.cameras.values())
    assert np.median(relative_rotation_errors(poses, result.cameras.cam_from_world)) < 0.1


@pytest.mark.parametrize("model", ["RADIAL", "SIMPLE_RADIAL", "OPENCV_FISHEYE"])
def test_relative_pose_verification_with_free_cameras(model):
    """Calibrated initial cameras (as from LiteCalib): verified with relative poses, then refined."""
    matches, poses, camera = make_scene(model)
    initial = deepcopy(camera)
    params = np.asarray(initial.params, dtype=np.float64)
    params[list(initial.focal_length_idxs())] *= 1.03
    params[list(initial.extra_params_idxs())] *= 0.5
    initial.params = params
    cameras = keystone_sfm.Cameras(matches.image_names, cam_from_world=perturbed(poses), cameras=initial)
    result = keystone_sfm.refine(cameras, matches, verification="relative_pose", camera_sharing="single")
    assert result.report["verification"] == "relative_pose" and not result.report["fixed_intrinsics"]
    assert result.report["num_verified_pairs"] == result.report["num_pairs"]
    refined = result.reconstruction.cameras[1]
    focal = list(camera.focal_length_idxs())
    assert np.allclose(np.asarray(refined.params)[focal], np.asarray(camera.params)[focal], rtol=0.01)
    assert np.median(relative_rotation_errors(poses, result.cameras.cam_from_world)) < 0.1


def test_fixed_is_all_or_nothing():
    matches, poses, camera = make_scene("RADIAL", num_images=3)
    with pytest.raises(TypeError):
        keystone_sfm.Cameras(matches.image_names, cam_from_world=poses, cameras=camera, fixed=[True, False, True])


def test_images_without_pose_are_registered():
    matches, poses, camera = make_scene("PINHOLE")
    initial = perturbed(poses)
    initial[[2, 5]] = np.nan
    cameras = keystone_sfm.Cameras(matches.image_names, cam_from_world=initial, cameras=camera)
    result = keystone_sfm.refine(cameras, matches, camera_sharing="single")
    assert result.report["backend"] == "cpu"  # The GPU backend needs an initial pose for every image.
    assert result.reconstruction.num_reg_images() == len(poses)
    assert np.median(relative_rotation_errors(poses, result.cameras.cam_from_world)) < 0.1


@pytest.mark.parametrize("sharing,expected", [("image", 8), ("size", 1), ("single", 1),
                                              ([0, 0, 0, 0, 1, 1, 1, 1], 2),
                                              ([["image_00.jpg", "image_01.jpg"], [2, 3]], 6)])
def test_camera_sharing(sharing, expected):
    matches, poses, camera = make_scene("SIMPLE_RADIAL")
    cameras = keystone_sfm.Cameras(matches.image_names, cam_from_world=perturbed(poses), cameras=camera)
    result = keystone_sfm.refine(cameras, matches, camera_sharing=sharing, num_rounds=1)
    assert len(result.reconstruction.cameras) == expected
