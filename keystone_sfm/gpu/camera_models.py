"""COLMAP camera models in torch: projection of camera-frame points and its Jacobians, for the GPU backend.

The formulas are COLMAP's (src/colmap/sensor/models); the tests check them against pycolmap. Parameters are in
COLMAP's order: one or two focal lengths, the principal point, then the extra (distortion) parameters.

The common models have analytic Jacobians, in three families:
- radial-tangential: SIMPLE_PINHOLE, PINHOLE, SIMPLE_RADIAL, RADIAL, OPENCV;
- fisheye (equidistant with a polynomial in the angle): SIMPLE_FISHEYE, FISHEYE, SIMPLE_RADIAL_FISHEYE,
  RADIAL_FISHEYE, OPENCV_FISHEYE;
- division: SIMPLE_DIVISION, DIVISION.
The others (FULL_OPENCV, FOV, THIN_PRISM_FISHEYE, RAD_TAN_THIN_PRISM_FISHEYE, EUCM) are differentiated by
torch.func.

A projection is valid for points in front of the camera (and, for the division and EUCM models, within their
domain); invalid projections are computed at a safe point and flagged.
"""

from dataclasses import dataclass

import torch
from torch.func import jacfwd, vmap


@dataclass(frozen=True)
class Model:
    num_focal: int  # Focal lengths: 1 (f) or 2 (fx, fy), the first parameters; then cx, cy.
    num_extra: int  # Extra parameters, after the principal point.
    family: str | None  # Analytic family: "radtan", "fisheye", "division"; None: torch.func.

    @property
    def num_params(self):
        return self.num_focal + 2 + self.num_extra


MODELS = {
    "SIMPLE_PINHOLE": Model(1, 0, "radtan"),
    "PINHOLE": Model(2, 0, "radtan"),
    "SIMPLE_RADIAL": Model(1, 1, "radtan"),
    "RADIAL": Model(1, 2, "radtan"),
    "OPENCV": Model(2, 4, "radtan"),
    "SIMPLE_FISHEYE": Model(1, 0, "fisheye"),
    "FISHEYE": Model(2, 0, "fisheye"),
    "SIMPLE_RADIAL_FISHEYE": Model(1, 1, "fisheye"),
    "RADIAL_FISHEYE": Model(1, 2, "fisheye"),
    "OPENCV_FISHEYE": Model(2, 4, "fisheye"),
    "SIMPLE_DIVISION": Model(1, 1, "division"),
    "DIVISION": Model(2, 1, "division"),
    "FULL_OPENCV": Model(2, 8, None),
    "FOV": Model(2, 1, None),
    "THIN_PRISM_FISHEYE": Model(2, 8, None),
    "RAD_TAN_THIN_PRISM_FISHEYE": Model(2, 12, None),
    "EUCM": Model(2, 2, None),
}
SERIES_RADIUS = 1e-3  # Below this normalized radius, the fisheye functions of the radius use their series.


def model_info(name):
    if name not in MODELS:
        raise ValueError(f"Unsupported camera model {name!r}; choose from {', '.join(MODELS)}")
    return MODELS[name]


def in_front(p):
    return p[:, 2] > torch.finfo(p.dtype).eps


def safe_points(p, valid):
    """Invalid points replaced by one on the optical axis, so that nothing below divides by zero."""
    return torch.where(valid[:, None], p, p.new_tensor([0.0, 0.0, 1.0]))


# --- analytic families -----------------------------------------------------------------------------------------
# radtan and fisheye distort the normalized coordinates a = x / z, b = y / z: they return m (M, 2) and, with
# jacobians, dm/d(a, b) (M, 2, 2) and dm/dk (M, 2, n). They use only the model's n coefficients (so the simple
# models skip the terms of the others), and every product is written out: batches of tiny matrix products are
# slow on the GPU, and each operation is a kernel launch, which dominates on small problems.


def radtan(a, b, k, jacobians):
    """COLMAP's OPENCV distortion with the first n of k1, k2, p1, p2: k (M, n), n = 0, 1, 2 or 4."""
    n = k.shape[1]
    if n == 0:
        m = torch.stack([a, b], -1)
        return (m, None, None) if not jacobians else (m, torch.eye(2, dtype=a.dtype, device=a.device).expand(len(a), 2, 2),
                                                       a.new_zeros(len(a), 2, 0))
    r2 = a * a + b * b
    k1 = k[:, 0]
    radial = k1 * r2 if n == 1 else (k1 + k[:, 1] * r2) * r2
    ab2 = 2 * a * b
    mx, my = a + a * radial, b + b * radial
    if n == 4:
        p1, p2 = k[:, 2], k[:, 3]
        mx = mx + p1 * ab2 + p2 * (r2 + 2 * a * a)
        my = my + p2 * ab2 + p1 * (r2 + 2 * b * b)
    m = torch.stack([mx, my], -1)
    if not jacobians:
        return m, None, None
    d_radial = 2 * k1 if n == 1 else 2 * (k1 + 2 * k[:, 1] * r2)  # d radial / da = d_radial * a
    J00, J11, J01 = 1 + radial + d_radial * a * a, 1 + radial + d_radial * b * b, d_radial * a * b
    J10 = J01
    if n == 4:
        J00, J11 = J00 + 2 * p1 * b + 6 * p2 * a, J11 + 2 * p2 * a + 6 * p1 * b
        J01 = J01 + 2 * p1 * a + 2 * p2 * b
        J10 = J01
    J = torch.stack([J00, J01, J10, J11], -1).view(-1, 2, 2)
    columns = [a * r2, b * r2, a * r2 * r2, b * r2 * r2, ab2, r2 + 2 * b * b, r2 + 2 * a * a, ab2][:2 * n]
    return m, J, torch.stack(columns, -1).view(-1, n, 2).mT


def fisheye(a, b, k, jacobians):
    """COLMAP's OPENCV_FISHEYE: the angle theta = atan(r) of the normalized radius r, then the polynomial
    theta (1 + k1 theta^2 + ... + kn theta^2n) along the normalized direction. k (M, n), n = 0, 1, 2 or 4."""
    n = k.shape[1]
    r2 = a * a + b * b
    small = r2 < SERIES_RADIUS ** 2  # Series near the center, where the direct formulas cancel (or divide by 0).
    r_safe = torch.sqrt(torch.where(small, torch.ones_like(r2), r2))
    theta_safe = torch.atan(r_safe)
    s = torch.where(small, 1 - r2 / 3 + r2 * r2 / 5, theta_safe / r_safe)  # theta / r
    t2 = s * s * r2  # theta^2
    powers = [t2]
    for _ in range(n - 1):
        powers.append(powers[-1] * t2)
    P = sum(k[:, i] * powers[i] for i in range(n))  # 0 for n = 0.
    g = s * (1 + P)  # m = g (a, b)
    m = torch.stack([g * a, g * b], -1)
    if not jacobians:
        return m, None, None
    A = torch.where(small, -2 / 3 + 4 * r2 / 5 - 6 * r2 * r2 / 7,
                    (r_safe / (1 + r2) - theta_safe) / r_safe ** 3)  # (ds / dr) / r
    dP = sum((i + 1) * k[:, i] * powers[i - 1] if i else k[:, 0] for i in range(n))  # dP / d(theta^2)
    h = A * (1 + P) + s * s * 2 * dP / (1 + r2)  # (dg / dr) / r
    hab = h * a * b
    J = torch.stack([g + h * a * a, hab, hab, g + h * b * b], -1).view(-1, 2, 2)
    dk = torch.stack([s * w for w in powers], -1)[:, None, :] * torch.stack([a, b], -1)[:, :, None] if n else \
        a.new_zeros(len(a), 2, 0)
    return m, J, dk


def division(p, k, valid, jacobians):
    """COLMAP's division model: m = 2 (x, y) / (z + sqrt(z^2 - 4 k (x^2 + y^2))). k (M, 1). Returns m,
    dm/dp (M, 2, 3), dm/dk (M, 2, 1) and the validity."""
    x, y, z = p.unbind(1)
    k = k[:, 0]
    rho2 = x * x + y * y
    disc2 = z * z - 4 * k * rho2
    valid = valid & (disc2 > 0)
    D = torch.sqrt(torch.where(valid, disc2, torch.ones_like(disc2)))
    r = 2 / (z + D)
    xy = torch.stack([x, y], -1)
    if not jacobians:
        return r[:, None] * xy, None, None, valid
    dD = torch.stack([-4 * k * x / D, -4 * k * y / D, z / D], -1)
    dr = -r[:, None] ** 2 / 2 * (dD + p.new_tensor([0.0, 0.0, 1.0]))
    J = r[:, None, None] * torch.eye(2, 3, dtype=p.dtype, device=p.device) + xy[:, :, None] * dr[:, None, :]
    dk = (xy * (r * r * rho2 / D)[:, None])[:, :, None]
    return r[:, None] * xy, J, dk, valid


# --- models differentiated by torch.func: one observation, params (P,) and p (3,) -> (2,) ------------------


def fisheye_coordinates(a, b):
    """COLMAP's FisheyeFromNormal: (a, b) scaled by atan(r) / r."""
    r2 = a * a + b * b
    small = r2 < SERIES_RADIUS ** 2
    r_safe = torch.sqrt(torch.where(small, torch.ones_like(r2), r2))
    s = torch.where(small, 1 - r2 / 3 + r2 * r2 / 5, torch.atan(r_safe) / r_safe)
    return a * s, b * s


def full_opencv(params, p):
    k1, k2, p1, p2, k3, k4, k5, k6 = params[4:]
    a, b = p[0] / p[2], p[1] / p[2]
    r2 = a * a + b * b
    radial = (1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3) / (1 + k4 * r2 + k5 * r2 ** 2 + k6 * r2 ** 3)
    return torch.stack([a * radial + 2 * p1 * a * b + p2 * (r2 + 2 * a * a),
                        b * radial + 2 * p2 * a * b + p1 * (r2 + 2 * b * b)])


def fov(params, p):
    omega = params[4]
    a, b = p[0] / p[2], p[1] / p[2]
    radius2 = a * a + b * b
    omega2 = omega * omega
    eps = 1e-4
    omega_safe = torch.where(omega2 < eps, torch.ones_like(omega), omega)
    tan_half = torch.tan(omega_safe / 2)
    radius = torch.sqrt(torch.where(radius2 < eps, torch.ones_like(radius2), radius2))
    factor = torch.where(
        omega2 < eps, omega2 / 12 - omega2 * radius2 / 3 + 1,
        torch.where(radius2 < eps, -2 * tan_half * (4 * radius2 * tan_half * tan_half - 3) / (3 * omega_safe),
                    torch.atan(radius * 2 * tan_half) / (radius * omega_safe)))
    return torch.stack([a * factor, b * factor])


def thin_prism_fisheye(params, p):
    k1, k2, p1, p2, k3, k4, sx1, sy1 = params[4:]
    u, v = fisheye_coordinates(p[0] / p[2], p[1] / p[2])
    r2 = u * u + v * v
    radial = k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3 + k4 * r2 ** 4
    return torch.stack([u + u * radial + 2 * p1 * u * v + p2 * (r2 + 2 * u * u) + sx1 * r2,
                        v + v * radial + 2 * p2 * u * v + p1 * (r2 + 2 * v * v) + sy1 * r2])


def rad_tan_thin_prism_fisheye(params, p):
    k = params[4:10]
    p0, p1, s0, s1, s2, s3 = params[10:]
    u, v = fisheye_coordinates(p[0] / p[2], p[1] / p[2])
    theta2 = u * u + v * v
    th_radial = 1 + (k * theta2 ** torch.arange(1, 7, dtype=p.dtype, device=p.device)).sum()
    x, y = th_radial * u, th_radial * v
    r2 = x * x + y * y
    return torch.stack([x + 2 * p1 * x * y + p0 * (r2 + 2 * x * x) + s0 * r2 + s1 * r2 * r2,
                        y + 2 * p0 * x * y + p1 * (r2 + 2 * y * y) + s2 * r2 + s3 * r2 * r2])


def eucm(params, p):
    alpha, beta = params[4:6]
    rho = torch.sqrt(torch.clamp(beta * (p[0] ** 2 + p[1] ** 2) + p[2] ** 2, min=0))
    den = alpha * rho + (1 - alpha) * p[2]
    return torch.stack([p[0] / den, p[1] / den])


GENERIC = {"FULL_OPENCV": full_opencv, "FOV": fov, "THIN_PRISM_FISHEYE": thin_prism_fisheye,
           "RAD_TAN_THIN_PRISM_FISHEYE": rad_tan_thin_prism_fisheye, "EUCM": eucm}


def eucm_valid(params, p, valid):
    alpha, beta = params[:, 4], params[:, 5]
    rho2 = beta * (p[:, 0] ** 2 + p[:, 1] ** 2) + p[:, 2] ** 2
    den = alpha * torch.sqrt(rho2.clamp_min(0)) + (1 - alpha) * p[:, 2]
    return valid & (rho2 >= 0) & (den > torch.finfo(p.dtype).eps)


def image_from_normalized(info, params, m):
    """Pixels from distorted normalized coordinates: focal lengths and principal point."""
    focal = params[:, :info.num_focal].expand(-1, 2) if info.num_focal == 1 else params[:, :2]
    return focal * m + params[:, info.num_focal:info.num_focal + 2]


def generic_function(name, info):
    distort = GENERIC[name]

    def project_one(params, p):
        m = distort(params, p)
        focal = params[:1].expand(2) if info.num_focal == 1 else params[:2]
        return focal * m + params[info.num_focal:info.num_focal + 2]
    return project_one


# --- projection and Jacobians ---------------------------------------------------------------------------------


def project(name, params, p):
    """Pixels (M, 2) of camera-frame points p (M, 3) with camera parameters params (M, P), and whether each
    projection is valid (M,)."""
    xy, valid, _, _ = project_with_jacobians(name, params, p, jacobians=False)
    return xy, valid


def project_with_jacobians(name, params, p, jacobians=True, analytic=True):
    """Pixels (M, 2), validity (M,), and the Jacobians with respect to p (M, 2, 3) and params (M, 2, P).
    analytic: use the analytic Jacobians where the model has them (False: torch.func for every model)."""
    info = model_info(name)
    valid = in_front(p)
    if info.family is None or not analytic:
        if name == "EUCM":
            valid = eucm_valid(params, p, valid)
        elif info.family is not None:
            valid = project_with_jacobians(name, params, p, jacobians=False)[1]
        p = safe_points(p, valid)
        project_one = generic_function(name, info) if info.family is None else analytic_function(name, info)
        xy = vmap(project_one)(params, p)
        if not jacobians:
            return xy, valid, None, None
        J_params, J_p = vmap(jacfwd(project_one, argnums=(0, 1)))(params, p)
        return xy, valid, J_p, J_params

    p = safe_points(p, valid)
    k = params[:, info.num_focal + 2:]
    if info.family == "division":
        m, J_m, dk, valid = division(p, k, valid, jacobians)
    else:
        inv_z = 1 / p[:, 2]
        a, b = p[:, 0] * inv_z, p[:, 1] * inv_z
        m, J_ab, dk = (radtan if info.family == "radtan" else fisheye)(a, b, k, jacobians)
        if jacobians:  # dm/dp = dm/d(a, b) d(a, b)/dp, with d(a, b)/dp = [I, -(a, b)] / z.
            J_m = torch.cat([J_ab, -(J_ab[:, :, 0] * a[:, None] + J_ab[:, :, 1] * b[:, None])[:, :, None]], 2)
            J_m = J_m * inv_z[:, None, None]
    xy = image_from_normalized(info, params, m)
    if not jacobians:
        return xy, valid, None, None
    focal = params[:, :1].expand(-1, 2) if info.num_focal == 1 else params[:, :2]
    J_p = focal[:, :, None] * J_m
    eye = torch.eye(2, dtype=params.dtype, device=params.device).expand(len(params), 2, 2)
    J_focal = m[:, :, None] if info.num_focal == 1 else torch.diag_embed(m)
    J_params = torch.cat([J_focal, eye, focal[:, :, None] * dk], 2)
    return xy, valid, J_p, J_params


def analytic_function(name, info):
    """One-observation projection through the analytic family code (for torch.func, to check the Jacobians)."""
    def project_one(params, p):
        xy, _, _, _ = project_with_jacobians(name, params[None], p[None], jacobians=False)
        return xy[0]
    return project_one
