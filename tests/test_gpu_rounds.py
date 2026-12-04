import numpy as np
import pytest
import torch

import keystone_sfm
from keystone_sfm.gpu import rounds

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


def test_batched_triangulation_gives_nearly_the_same_points():
    """Triangulating all images in one step reproduces COLMAP's image-by-image order (see rounds.py)."""
    batched, _ = refine(backend="gpu", num_rounds=1)
    by_image, error = refine(backend="gpu", num_rounds=1, batched_triangulation=False)
    assert batched.report["options"]["batched_triangulation"]
    assert not by_image.report["options"]["batched_triangulation"]
    assert error < 0.1
    for key in ("num_points", "num_observations"):
        assert abs(by_image.report[key] / batched.report[key] - 1) < 0.01, key


def test_the_seed_changes_little(monkeypatch):
    errors = []
    for seed in (0, 1):
        monkeypatch.setattr(rounds, "SEED", seed)
        errors.append(refine(backend="gpu")[1])
    assert abs(errors[0] - errors[1]) < 0.02, errors


def test_float32_bundle_adjustment():
    reference, reference_error = refine(backend="gpu")
    result, error = refine(backend="gpu", ba_precision="float32")
    assert result.report["options"]["ba_precision"] == "float32"
    assert error < 0.1 and abs(error - reference_error) < 0.02, (reference_error, error)
    assert abs(result.report["num_points"] / reference.report["num_points"] - 1) < 0.02


def test_unknown_precision():
    with pytest.raises(ValueError, match="ba_precision"):
        keystone_sfm.RefinementOptions(ba_precision="float16")


def test_unknown_backend():
    with pytest.raises(ValueError, match="backend"):
        keystone_sfm.RefinementOptions(backend="tpu")
