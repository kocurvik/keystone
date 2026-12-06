"""COLMAP's camera models (same parameter order), batched.

SIMPLE_PINHOLE, PINHOLE and RADIAL are implemented here (projection, its Jacobians, and the undistortion of
keypoints on the GPU). The other models of COLMAP project through keystone_sfm.gpu.camera_models, and their
keypoints are undistorted by pycolmap on the CPU (once per change of the intrinsics).
"""

import numpy as np
import pycolmap
import torch

from keystone_sfm.gpu import camera_models

EPSILON = torch.finfo(torch.float64).eps  # COLMAP's HasProjectableDepth: depth >= epsilon.


class CameraModel:
    INDICES = {  # Parameter indices of the focal length(s), principal point and distortion.
        "SIMPLE_PINHOLE": ((0,), (1, 2), ()),
        "PINHOLE": ((0, 1), (2, 3), ()),
        "RADIAL": ((0,), (1, 2), (3, 4)),
    }

    def __init__(self, name):
        if not self.supported(name):
            raise ValueError(f"Camera model {name} is not supported on the GPU backend")
        self.name = name
        self.native = name in self.INDICES
        if self.native:
            self.focal, self.principal, self.extra = self.INDICES[name]
        else:
            info = camera_models.model_info(name)
            self.focal = tuple(range(info.num_focal))
            self.principal = (info.num_focal, info.num_focal + 1)
            self.extra = tuple(range(info.num_focal + 2, info.num_params))
        self.num_params = len(self.focal) + len(self.principal) + len(self.extra)

    @classmethod
    def supported(cls, name):
        return name in cls.INDICES or name in camera_models.MODELS

    def free_indices(self, focal, principal, extra):
        """Parameter indices refined by a bundle adjustment with these options."""
        return sorted((self.focal if focal else ()) + (self.principal if principal else ())
                      + (self.extra if extra else ()))

    def _distort(self, params, u, v):
        if not self.extra:
            return u, v, None
        k1, k2 = params[:, self.extra[0]], params[:, self.extra[1]]
        r2 = u * u + v * v
        radial = k1 * r2 + k2 * r2 * r2
        return u * (1 + radial), v * (1 + radial), (k1, k2, r2, radial)

    def project(self, params, points, jacobians=False):
        """Pixels of camera-frame points (n, 3), with params (n, P) per point.

        Returns pixels (n, 2) and valid (n,): depth >= epsilon (COLMAP's cheirality check). With jacobians,
        also d pixels / d point (n, 2, 3) and d pixels / d params (n, 2, P); both are zero where not valid.
        """
        if not self.native:
            pixels, valid, d_point, d_params = camera_models.project_with_jacobians(self.name, params, points,
                                                                                     jacobians)
            if not jacobians:
                return pixels, valid
            mask = valid[:, None, None]
            return pixels, valid, d_point * mask, d_params * mask
        x, y, z = points.unbind(-1)
        valid = z >= EPSILON
        w = torch.where(valid, z, torch.ones_like(z))
        u, v = x / w, y / w
        ud, vd, distortion = self._distort(params, u, v)
        fx, fy = params[:, self.focal[0]], params[:, self.focal[-1]]
        cx, cy = params[:, self.principal[0]], params[:, self.principal[1]]
        pixels = torch.stack((fx * ud + cx, fy * vd + cy), -1)
        if not jacobians:
            return pixels, valid
        n = len(points)
        if distortion is None:
            duu = dvv = torch.ones_like(u)
            duv = dvu = torch.zeros_like(u)
        else:
            k1, k2, r2, radial = distortion
            g = 2 * (k1 + 2 * k2 * r2)  # d radial / du = g u, d radial / dv = g v
            duu, duv = 1 + radial + g * u * u, g * u * v
            dvu, dvv = duv, 1 + radial + g * v * v
        inv = 1 / w
        zero = torch.zeros_like(u)
        d_uv = torch.stack((torch.stack((inv, zero, -u * inv), -1), torch.stack((zero, inv, -v * inv), -1)), 1)
        d_dist = torch.stack((torch.stack((fx * duu, fx * duv), -1), torch.stack((fy * dvu, fy * dvv), -1)), 1)
        d_point = d_dist[:, :, :1] * d_uv[:, :1, :] + d_dist[:, :, 1:] * d_uv[:, 1:, :]  # d_dist @ d_uv
        d_params = points.new_zeros(n, 2, self.num_params)
        if len(self.focal) == 1:
            d_params[:, 0, self.focal[0]], d_params[:, 1, self.focal[0]] = ud, vd
        else:
            d_params[:, 0, self.focal[0]], d_params[:, 1, self.focal[1]] = ud, vd
        d_params[:, 0, self.principal[0]] = 1
        d_params[:, 1, self.principal[1]] = 1
        if distortion is not None:
            d_params[:, 0, self.extra[0]], d_params[:, 0, self.extra[1]] = fx * u * r2, fx * u * r2 * r2
            d_params[:, 1, self.extra[0]], d_params[:, 1, self.extra[1]] = fy * v * r2, fy * v * r2 * r2
        mask = valid[:, None, None]
        return pixels, valid, d_point * mask, d_params * mask

    def cam_from_img(self, params, pixels):
        """Normalized camera coordinates (n, 2) of pixels, and valid (n,) (RADIAL: undistortion converged).

        RADIAL is undistorted with COLMAP's Newton iteration (IterativeUndistortion): 100 iterations, step
        radius max(0.1 |x|, 0.1), converged when the squared step is below 1e-10.
        """
        if not self.native:
            return self._cam_from_img_colmap(params, pixels)
        fx, fy = params[:, self.focal[0]], params[:, self.focal[-1]]
        cx, cy = params[:, self.principal[0]], params[:, self.principal[1]]
        x0 = torch.stack(((pixels[:, 0] - cx) / fx, (pixels[:, 1] - cy) / fy), -1)
        if not self.extra:
            return x0, torch.ones(len(pixels), dtype=torch.bool, device=pixels.device)
        k1, k2 = params[:, self.extra[0]], params[:, self.extra[1]]
        x = x0.clone()
        done = torch.zeros(len(x), dtype=torch.bool, device=x.device)
        for _ in range(100):
            u, v = x[:, 0], x[:, 1]
            r2 = u * u + v * v
            radial = k1 * r2 + k2 * r2 * r2
            g = 2 * (k1 + 2 * k2 * r2)
            a, b, d = 1 + radial + g * u * u, g * u * v, 1 + radial + g * v * v
            fu, fv = u * (1 + radial) - x0[:, 0], v * (1 + radial) - x0[:, 1]
            det = a * d - b * b
            step = torch.stack(((d * fu - b * fv) / det, (a * fv - b * fu) / det), -1)
            radius_sqr = torch.clamp(r2 * 0.01, min=0.01)
            norm_sqr = (step * step).sum(-1)
            step = step * torch.where(norm_sqr > radius_sqr, torch.sqrt(radius_sqr / norm_sqr),
                                      torch.ones_like(norm_sqr))[:, None]
            step = torch.where(done[:, None] | ~torch.isfinite(step), torch.zeros_like(step), step)
            x = x - step
            done |= (step * step).sum(-1) < 1e-10
            if bool(done.all()):
                break
        return x, done & torch.isfinite(x).all(-1)

    def _cam_from_img_colmap(self, params, pixels):
        """cam_from_img by pycolmap on the CPU, once per distinct camera."""
        unique, inverse = torch.unique(params, dim=0, return_inverse=True)
        inverse, pixels_host = inverse.cpu().numpy(), pixels.cpu().numpy()
        normalized = np.full((len(pixels_host), 2), np.nan)
        order = np.argsort(inverse, kind="stable")
        bounds = np.searchsorted(inverse[order], np.arange(len(unique) + 1))
        for index, values in enumerate(unique.cpu().numpy()):
            rows = order[bounds[index]:bounds[index + 1]]
            camera = pycolmap.Camera(model=self.name, width=1, height=1, params=values)
            normalized[rows] = np.asarray(camera.cam_from_img(pixels_host[rows]), dtype=np.float64).reshape(-1, 2)
        normalized = torch.as_tensor(normalized, dtype=pixels.dtype, device=pixels.device)
        valid = torch.isfinite(normalized).all(-1)
        return torch.where(valid[:, None], normalized, torch.zeros_like(normalized)), valid

    def rays(self, params, pixels):
        """Unit viewing rays (n, 3) of pixels (COLMAP's CamRayFromImg), and valid (n,)."""
        normalized, valid = self.cam_from_img(params, pixels)
        rays = torch.cat((normalized, torch.ones_like(normalized[:, :1])), -1)
        rays = rays / rays.norm(dim=-1, keepdim=True)
        rays[~valid] = torch.tensor([0.0, 0.0, 1.0], dtype=rays.dtype, device=rays.device)
        return rays, valid

    def bogus(self, params, widths, heights, min_focal_ratio=0.1, max_focal_ratio=10.0, max_extra=1.0):
        """COLMAP's Camera::HasBogusParams per camera (C,), with the triangulator's default limits."""
        size = torch.maximum(widths, heights).to(params.dtype)
        bogus = torch.zeros(len(params), dtype=torch.bool, device=params.device)
        for index in self.focal:
            ratio = params[:, index] / size
            bogus |= (ratio < min_focal_ratio) | (ratio > max_focal_ratio)
        cx, cy = params[:, self.principal[0]], params[:, self.principal[1]]
        bogus |= (cx < 0) | (cx > widths) | (cy < 0) | (cy > heights)
        for index in self.extra:
            bogus |= params[:, index].abs() > max_extra
        return bogus
