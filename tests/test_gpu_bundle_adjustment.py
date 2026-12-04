import math

import pytest
import torch

from keystone_sfm.gpu import bundle_adjustment
from keystone_sfm.gpu.bundle_adjustment import Problem, bundle_adjust, cost, gauge, skew, so3_exp
from keystone_sfm.gpu.camera_models import model_info, project

from test_gpu_camera_models import PARAMS

DT = torch.float64


def synthetic(model, num_images=10, num_points=600, shared=True, noise=0.0, seed=0, distance=6.0, visibility=0.6):
    """Cameras at distance from a point cloud (of standard deviation 1), looking at it from a quarter circle
    of directions at varying heights; every point is seen by a random subset of three or more images. Returns
    the true Problem. (Cameras that all rotate about one axis would be a critical motion for self-calibration:
    the principal point would trade off against their tilt.)"""
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(num_points, 3, generator=g, dtype=DT)
    angle = torch.linspace(0, math.pi / 2, num_images, dtype=DT)
    elevation = 0.3 * torch.sin(3 * angle)
    C = distance * torch.stack([torch.sin(angle) * torch.cos(elevation), torch.sin(elevation),
                                -torch.cos(angle) * torch.cos(elevation)], 1)
    z = torch.nn.functional.normalize(-C, dim=-1)
    x = torch.nn.functional.normalize(torch.cross(torch.tensor([0.0, 1, 0], dtype=DT).expand_as(z), z, dim=-1), dim=-1)
    R = torch.stack([x, torch.cross(z, x, dim=-1), z], 1)
    t = -(R @ C[..., None])[..., 0]
    params = torch.tensor(PARAMS[model], dtype=DT)[None].repeat(1 if shared else num_images, 1)
    camera = torch.zeros(num_images, dtype=torch.long) if shared else torch.arange(num_images)
    seen = torch.rand(num_points, num_images, generator=g) < visibility
    seen[torch.arange(num_points)[:, None], torch.randperm(num_images, generator=g)[:3]] = True
    point, image = seen.nonzero(as_tuple=True)
    p = (R[image] @ X[point][..., None])[..., 0] + t[image]
    xy, valid = project(model, params[camera[image]], p)
    assert valid.all()
    xy = xy + noise * torch.randn(xy.shape, generator=g, dtype=DT)
    return Problem(model, R, t, params, camera, X, point, image, xy)


def perturbed(problem, seed=1):
    """Rotations off by 1 degree, translations by 0.1, focal lengths by 3 %, extra parameters by 20 %, points by
    0.05; the first image is kept (the gauge)."""
    g = torch.Generator().manual_seed(seed)
    N = len(problem.R)
    w = torch.nn.functional.normalize(torch.randn(N, 3, generator=g, dtype=DT), dim=-1) * math.radians(1)
    w[0] = 0
    t = problem.t + 0.1 * torch.randn(N, 3, generator=g, dtype=DT)
    t[0] = problem.t[0]
    info = model_info(problem.model)
    params = problem.params.clone()
    params[:, :info.num_focal] *= 1.03
    params[:, info.num_focal + 2:] *= 0.8
    X = problem.X + 0.05 * torch.randn(problem.X.shape, generator=g, dtype=DT)
    return problem.replace(R=so3_exp(w) @ problem.R, t=t, params=params, X=X)


def rotation_errors(a, b):
    cos = ((a.R.mT @ b.R).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    return torch.rad2deg(torch.arccos(cos.clamp(-1, 1)))


MODELS = ["SIMPLE_PINHOLE", "PINHOLE", "RADIAL", "OPENCV", "OPENCV_FISHEYE", "SIMPLE_DIVISION", "FULL_OPENCV", "EUCM"]


def scene(model, shared, noise=0.0):
    """A well-posed scene: the parameters of FULL_OPENCV (eight rational coefficients) and EUCM (alpha and beta)
    are told apart only over a wide field of view."""
    return synthetic(model, shared=shared, noise=noise, distance=3.5 if model in ("FULL_OPENCV", "EUCM") else 6.0)


def refined(model, shared):
    """All parameters, but the principal point of one camera per image fixed, as in Keystone."""
    info = model_info(model)
    refine = torch.ones(info.num_params, dtype=torch.bool)
    if not shared:
        refine[info.num_focal:info.num_focal + 2] = False
    return refine


# FULL_OPENCV only shared: per image, its eight rational coefficients (numerator against denominator) are
# barely constrained by one image's points, and the problem converges only slowly.
CASES = [(model, shared) for model in MODELS for shared in (True, False) if shared or model != "FULL_OPENCV"]


@pytest.mark.parametrize("model, shared", CASES)
def test_recovers_ground_truth(model, shared):
    truth = scene(model, shared)
    adjusted, summary = bundle_adjust(perturbed(truth), refine_params=refined(model, shared), tolerance=1e-12)
    assert summary.final_cost < 1e-6 * summary.initial_cost, summary
    assert rotation_errors(adjusted, truth).max() < 1e-4
    torch.testing.assert_close(adjusted.params, truth.params, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("model, shared", [case for case in CASES if case[0] in ("RADIAL", "OPENCV_FISHEYE", "FULL_OPENCV")])
def test_stationary_point_of_the_cost(model, shared):
    """With noisy observations the result is a minimum of the soft-L1 cost: its gradient (by autograd, not
    through the Schur complement of the solver) vanishes in all refined variables."""
    start = perturbed(scene(model, shared, noise=1.0))
    refine = refined(model, shared)
    adjusted, summary = bundle_adjust(start, refine_params=refine, tolerance=1e-14, max_iterations=200)
    w = torch.zeros(len(adjusted.R), 3, dtype=DT, requires_grad=True)
    t = adjusted.t.clone().requires_grad_()
    params = adjusted.params.clone().requires_grad_()
    X = adjusted.X.clone().requires_grad_()

    held = gauge(adjusted)

    def gradient(problem):
        w.grad = t.grad = params.grad = X.grad = None
        # (I + [w]x) R has the derivative of exp(w) R at w = 0 (autograd through so3_exp gives 0 there).
        rotation = torch.eye(3, dtype=DT) + skew(w)
        cost(problem.replace(R=rotation @ problem.R, t=t, params=params, X=X), 1.0).backward()
        poses = torch.cat([w.grad, t.grad], 1)[~held]  # All but the gauge.
        return torch.cat([poses, params.grad[:, refine].flatten(), X.grad.flatten()])

    final = gradient(adjusted)
    w.data.zero_()
    t.data, params.data, X.data = start.t.clone(), start.params.clone(), start.X.clone()
    initial = gradient(start)
    assert final.abs().max() < 1e-6 * initial.abs().max(), (final.abs().max(), initial.abs().max())


def test_analytic_and_autodiff_jacobians_agree():
    start = perturbed(synthetic("OPENCV_FISHEYE", noise=0.5))
    a, _ = bundle_adjust(start, analytic=True)
    b, _ = bundle_adjust(start, analytic=False)
    torch.testing.assert_close(a.params, b.params)
    torch.testing.assert_close(a.X, b.X)


def test_fixed_parameters_and_poses_stay():
    start = perturbed(synthetic("RADIAL", shared=False, noise=0.5))
    refine = torch.tensor([True, False, False, True, False])  # Focal length and k1 only.
    fixed = torch.zeros(len(start.R), dtype=torch.bool)
    fixed[[0, 3]] = True
    adjusted, _ = bundle_adjust(start, refine_params=refine, fixed_poses=fixed)
    torch.testing.assert_close(adjusted.params[:, ~refine], start.params[:, ~refine], rtol=0, atol=0)
    assert (adjusted.params[:, refine] != start.params[:, refine]).all()
    torch.testing.assert_close(adjusted.R[fixed], start.R[fixed], rtol=0, atol=1e-15)
    torch.testing.assert_close(adjusted.t[fixed], start.t[fixed], rtol=0, atol=1e-15)
    # Fixed intrinsics.
    adjusted, _ = bundle_adjust(start, refine_params=torch.zeros(5, dtype=torch.bool))
    torch.testing.assert_close(adjusted.params, start.params, rtol=0, atol=0)


def test_camera_order_and_unused_cameras():
    """Per-image cameras whose order differs from the images', and a camera no image uses: the same result."""
    start = perturbed(synthetic("RADIAL", shared=False, noise=0.5))
    refine = refined("RADIAL", False)
    expected, _ = bundle_adjust(start, refine_params=refine)
    order = torch.randperm(len(start.R), generator=torch.Generator().manual_seed(0))
    params = torch.cat([start.params[order], torch.ones(1, start.params.shape[1], dtype=DT)])  # The last unused.
    adjusted, _ = bundle_adjust(start.replace(params=params, camera=torch.argsort(order)), refine_params=refine)
    torch.testing.assert_close(adjusted.params[:-1], expected.params[order])
    torch.testing.assert_close(adjusted.params[-1], params[-1], rtol=0, atol=0)
    torch.testing.assert_close(adjusted.X, expected.X)


@pytest.mark.parametrize("shared", [True, False])
def test_chunks_give_the_same_result(monkeypatch, shared):
    start = perturbed(synthetic("RADIAL", shared=shared, noise=0.5))
    expected, _ = bundle_adjust(start, max_iterations=5, tolerance=0)
    monkeypatch.setattr(bundle_adjustment, "CHUNK_ELEMENTS", 5000)  # Dozens of chunks.
    adjusted, _ = bundle_adjust(start, max_iterations=5, tolerance=0)
    torch.testing.assert_close(adjusted.X, expected.X)
    torch.testing.assert_close(adjusted.params, expected.params)


@pytest.mark.parametrize("shared", [True, False])
def test_float32_is_close_to_float64(shared):
    """float32 linearization and solve: the variables stay float64 and the result is next to float64's."""
    start = perturbed(synthetic("RADIAL", shared=shared, noise=0.5))
    refine = refined("RADIAL", shared)
    expected, summary64 = bundle_adjust(start, refine_params=refine, tolerance=1e-4)
    adjusted, summary32 = bundle_adjust(start, refine_params=refine, tolerance=1e-4, dtype=torch.float32)
    assert adjusted.X.dtype == adjusted.R.dtype == adjusted.params.dtype == DT
    assert abs(summary32.final_cost - summary64.final_cost) < 1e-4 * summary64.final_cost
    assert rotation_errors(adjusted, expected).max() < 1e-2
    torch.testing.assert_close(adjusted.params, expected.params, rtol=1e-4, atol=1e-6)


def test_ordered_pairs():
    length = torch.tensor([0, 1, 2, 5, 300, 3])
    start = torch.cumsum(length, 0) - length
    a, b = bundle_adjustment.ordered_pairs(start, length, int((length * (length - 1) // 2).sum()))
    expected = [(s + i, s + j) for s, n in zip(start.tolist(), length.tolist()) for j in range(n) for i in range(j)]
    assert list(zip(a.tolist(), b.tolist())) == expected


def test_observation_order_is_kept():
    start = perturbed(synthetic("SIMPLE_PINHOLE"))
    shuffle = torch.randperm(len(start.point), generator=torch.Generator().manual_seed(0))
    start = start.replace(point=start.point[shuffle], image=start.image[shuffle], xy=start.xy[shuffle])
    adjusted, _ = bundle_adjust(start)
    assert torch.equal(adjusted.point, start.point) and torch.equal(adjusted.image, start.image)
