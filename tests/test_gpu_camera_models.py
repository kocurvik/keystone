import numpy as np
import pycolmap
import pytest
import torch

from keystone_sfm.gpu.camera_models import MODELS, model_info, project, project_with_jacobians

# Plausible parameters of a 1600 x 1200 image for every model (COLMAP order).
PARAMS = {
    "SIMPLE_PINHOLE": [1000, 800, 600],
    "PINHOLE": [1000, 1010, 800, 600],
    "SIMPLE_RADIAL": [1000, 800, 600, -0.08],
    "RADIAL": [1000, 800, 600, -0.08, 0.02],
    "OPENCV": [1000, 1010, 800, 600, -0.08, 0.02, 0.001, -0.002],
    "SIMPLE_FISHEYE": [500, 800, 600],
    "FISHEYE": [500, 505, 800, 600],
    "SIMPLE_RADIAL_FISHEYE": [500, 800, 600, 0.03],
    "RADIAL_FISHEYE": [500, 800, 600, 0.03, -0.01],
    "OPENCV_FISHEYE": [500, 505, 800, 600, 0.03, -0.01, 0.004, -0.001],
    "SIMPLE_DIVISION": [500, 800, 600, -0.3],
    "DIVISION": [500, 505, 800, 600, -0.3],
    "FULL_OPENCV": [1000, 1010, 800, 600, -0.08, 0.02, 0.001, -0.002, 0.003, 0.01, -0.004, 0.001],
    "FOV": [1000, 1010, 800, 600, 0.9],
    "THIN_PRISM_FISHEYE": [500, 505, 800, 600, 0.03, -0.01, 0.001, -0.002, 0.004, -0.001, 0.0005, -0.0003],
    "RAD_TAN_THIN_PRISM_FISHEYE": [500, 505, 800, 600, 0.03, -0.01, 0.004, -0.001, 0.0005, -0.0001,
                                   0.001, -0.002, 0.0005, -0.0003, 0.0002, 0.0001],
    "EUCM": [500, 505, 800, 600, 0.6, 1.1],
}


def points(count=500, seed=0, max_radius=0.9):
    """Camera-frame points in front of the camera, up to max_radius in normalized coordinates, plus one on the
    optical axis and one very close to it."""
    rng = np.random.default_rng(seed)
    radius = max_radius * np.sqrt(rng.uniform(0, 1, count))
    angle = rng.uniform(0, 2 * np.pi, count)
    depth = rng.uniform(1, 10, count)
    p = np.column_stack([radius * np.cos(angle), radius * np.sin(angle), np.ones(count)]) * depth[:, None]
    return np.vstack([p, [[0, 0, 2.0], [1e-7, -2e-7, 3.0]]])


def test_all_keystone_models_covered():
    names = {name for name in pycolmap.CameraModelId.__members__ if name not in {"INVALID", "EQUIRECTANGULAR"}}
    assert names == set(MODELS) == set(PARAMS)


@pytest.mark.parametrize("name", sorted(MODELS))
@pytest.mark.parametrize("analytic", [True, False])
def test_projection_matches_pycolmap(name, analytic):
    camera = pycolmap.Camera(model=name, width=1600, height=1200, params=PARAMS[name])
    p = points()
    expected = camera.img_from_cam(p)
    params = torch.tensor(PARAMS[name], dtype=torch.float64).expand(len(p), -1)
    xy, valid, _, _ = project_with_jacobians(name, params, torch.from_numpy(p), jacobians=False, analytic=analytic)
    assert valid.all()
    np.testing.assert_allclose(xy.numpy(), expected, rtol=0, atol=1e-8)


@pytest.mark.parametrize("name", sorted(MODELS))
def test_jacobians(name):
    """Analytic Jacobians against torch.func, and torch.func against central differences."""
    p = torch.from_numpy(points(100))
    params = torch.tensor(PARAMS[name], dtype=torch.float64).expand(len(p), -1).contiguous()
    xy, valid, J_p, J_params = project_with_jacobians(name, params, p)
    if model_info(name).family is not None:
        _, _, J_p_auto, J_params_auto = project_with_jacobians(name, params, p, analytic=False)
        torch.testing.assert_close(J_p, J_p_auto, rtol=1e-9, atol=1e-9)
        torch.testing.assert_close(J_params, J_params_auto, rtol=1e-9, atol=1e-9)
    for J, variable in ((J_p, p), (J_params, params)):
        numeric = torch.zeros_like(J)
        for column in range(variable.shape[1]):
            delta = torch.zeros_like(variable)
            delta[:, column] = 1e-6 * variable[:, column].abs().clamp_min(1)
            plus = project(name, params + delta if variable is params else params, p + delta if variable is p else p)[0]
            minus = project(name, params - delta if variable is params else params, p - delta if variable is p else p)[0]
            numeric[:, :, column] = (plus - minus) / (2 * delta[:, column:column + 1])
        torch.testing.assert_close(J, numeric, rtol=1e-5, atol=1e-5)


def test_invalid_projections_are_flagged():
    p = torch.tensor([[0.1, 0.2, -1.0], [0.0, 0.0, 0.0], [0.1, 0.1, 1.0]], dtype=torch.float64)
    for name in MODELS:
        params = torch.tensor(PARAMS[name], dtype=torch.float64).expand(len(p), -1)
        xy, valid, J_p, J_params = project_with_jacobians(name, params, p)
        assert valid.tolist() == [False, False, True], name
        assert torch.isfinite(xy).all() and torch.isfinite(J_p).all() and torch.isfinite(J_params).all(), name
    # Beyond the domain of the division model: z^2 < 4 k (x^2 + y^2) for k > 0.
    params = torch.tensor([[500.0, 800, 600, 1.0]], dtype=torch.float64)
    assert not project("SIMPLE_DIVISION", params, torch.tensor([[1.0, 0.0, 1.0]], dtype=torch.float64))[1].item()
