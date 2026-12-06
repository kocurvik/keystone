import numpy as np
import pytest
import torch

import keystone_sfm
from keystone_sfm.gpu.cameras import CameraModel

from synthetic import make_scene, perturbed, relative_rotation_errors

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")


def refine(model="SIMPLE_RADIAL", **options):
    matches, poses, camera = make_scene(model)
    focal = np.asarray(camera.params)[list(camera.focal_length_idxs())].mean() * 1.05
    K = np.array([[focal, 0, camera.width / 2], [0, focal, camera.height / 2], [0, 0, 1]])
    cameras = keystone_sfm.Cameras(matches.image_names, cam_from_world=perturbed(poses), K=K)
    result = keystone_sfm.refine(cameras, matches, camera_model=model, camera_sharing="single", **options)
    return result, np.median(relative_rotation_errors(poses, result.cameras.cam_from_world))


@pytest.mark.parametrize("model", ["SIMPLE_PINHOLE", "SIMPLE_RADIAL", "OPENCV"])
def test_gpu_rounds_match_the_cpu(model):
    cpu, cpu_error = refine(model, backend="cpu")
    gpu, gpu_error = refine(model, backend="gpu")
    assert gpu.report["backend"] == "gpu" and cpu.report["backend"] == "cpu"
    assert gpu.refined and gpu_error < 0.1, gpu_error
    assert gpu_error < 1.5 * cpu_error + 0.01, (cpu_error, gpu_error)
    for key in ("num_points", "num_observations"):
        assert abs(gpu.report[key] / cpu.report[key] - 1) < 0.05, (key, cpu.report[key], gpu.report[key])
    assert gpu.report["mean_reprojection_error"] < 1.0
    # Every point: at least two observations, each image at most once.
    for point in gpu.reconstruction.points3D.values():
        images = [e.image_id for e in point.track.elements]
        assert len(images) >= 2 and len(set(images)) == len(images)


def test_auto_uses_the_gpu():
    result, _ = refine(num_rounds=1)
    assert result.report["backend"] == "gpu"


def test_camera_models_project_as_pycolmap():
    """The native models (SIMPLE_PINHOLE, PINHOLE, RADIAL) and the others (keystone_sfm.gpu.camera_models)
    project and undistort as pycolmap."""
    import pycolmap
    from test_gpu_camera_models import PARAMS, points
    p = points()
    for name, params in PARAMS.items():
        camera = pycolmap.Camera(model=name, width=1600, height=1200, params=params)
        model = CameraModel(name)
        tensor = torch.tensor([params] * len(p), dtype=torch.float64, device="cuda")
        pixels, valid = model.project(tensor, torch.tensor(p, dtype=torch.float64, device="cuda"))
        expected = np.asarray(camera.img_from_cam(p))
        assert valid.all() and np.allclose(pixels.cpu().numpy(), expected, atol=1e-6), name
        rays, ok = model.rays(tensor, torch.tensor(expected, dtype=torch.float64, device="cuda"))
        direction = p / np.linalg.norm(p, axis=1, keepdims=True)
        assert ok.all() and np.allclose(rays.cpu().numpy(), direction, atol=1e-6), name


def test_images_without_pose_on_the_gpu():
    matches, poses, camera = make_scene("PINHOLE")
    initial = perturbed(poses)
    initial[[2, 5]] = np.nan
    cameras = keystone_sfm.Cameras(matches.image_names, cam_from_world=initial, cameras=camera)
    result = keystone_sfm.refine(cameras, matches, camera_sharing="single", backend="gpu")
    assert result.report["backend"] == "gpu"
    assert result.reconstruction.num_reg_images() == len(poses)
    assert np.median(relative_rotation_errors(poses, result.cameras.cam_from_world)) < 0.1


def test_unknown_backend():
    with pytest.raises(ValueError, match="backend"):
        keystone_sfm.RefinementOptions(backend="tpu")
