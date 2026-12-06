"""Bundle adjustment as COLMAP runs it with Ceres (estimators/bundle_adjustment_ceres.cc), batched.

Residual: projected minus observed pixels (zero for a point behind the camera, as COLMAP's cost functor);
loss: soft-L1 with scale 1, applied as Ceres' corrector (residual and Jacobian scaled by sqrt(rho')).
Parameters: per image a rotation (left update exp(w) R) and translation of cam_from_world, the refined
intrinsics per camera, and the 3D points. Levenberg-Marquardt as Ceres' trust-region minimizer: damping
diag(J^T J) with Jacobi scaling and the [1e-6, 1e32] clamp, radius 1e4, step accepted above a relative
decrease of 1e-3, radius update by the step quality, function tolerance and gradient tolerance (1e-4)
checks, at most max_iterations iterations. The points are eliminated by the Schur complement; the camera
system is solved by dense Cholesky up to a size set by the GPU memory (direct_max_size) and by preconditioned conjugate gradients
beyond (Ceres' ITERATIVE_SCHUR with SCHUR_JACOBI, eta 0.1, 200 steps). COLMAP switches to the iterative solver
above 1000 images, for CPU memory; on the GPU the dense solve is much faster at those sizes and exact.
"""

import logging
import math

import torch

from keystone_sfm.gpu.state import so3_exp

LOGGER = logging.getLogger(__name__)

DIRECT_MEMORY_FRACTION = 1 / 64  # Dense solve up to size^2 = this * GPU memory / 1 byte (8 bytes per entry, ~4 copies).
PAIR_BUDGET = 2 ** 27  # Entries of observation-pair blocks of the Schur complement formed at once.
CG_MAX_ITERATIONS = 200
CG_ETA = 0.1


def inverse3(m):
    """Inverses of (n, 3, 3) matrices by the adjugate (no batch limits)."""
    a, b, c = m[:, 0, 0], m[:, 0, 1], m[:, 0, 2]
    d, e, f = m[:, 1, 0], m[:, 1, 1], m[:, 1, 2]
    g, h, i = m[:, 2, 0], m[:, 2, 1], m[:, 2, 2]
    co = torch.stack((e * i - f * h, c * h - b * i, b * f - c * e,
                      f * g - d * i, a * i - c * g, c * d - a * f,
                      d * h - e * g, b * g - a * h, a * e - b * d), -1).reshape(-1, 3, 3)
    det = a * co[:, 0, 0] + b * co[:, 1, 0] + c * co[:, 2, 0]
    return co / det[:, None, None]


def mm(a, b):
    """a @ b for batches of tiny matrices (n, m, k) x (n, k, p), summed term by term over k: batched cuBLAS
    calls of such sizes are several times slower than a broadcast multiply-add."""
    out = a[:, :, :1] * b[:, :1, :]
    for i in range(1, a.shape[2]):
        out = out.addcmul_(a[:, :, i:i + 1], b[:, i:i + 1, :])
    return out


def mv(a, v):
    """a @ v for batches of tiny matrices (n, m, k) and vectors (n, k)."""
    return (a * v[:, None, :]).sum(-1)


def direct_max_size(device):
    """Largest reduced camera system solved densely: 25k parameters on 40 GB, 47k on 141 GB."""
    if device.type != "cuda":
        return 40000
    return int(math.sqrt(torch.cuda.get_device_properties(device).total_memory * DIRECT_MEMORY_FRACTION))


def skew(v):
    zero = torch.zeros_like(v[:, 0])
    return torch.stack((zero, -v[:, 2], v[:, 1], v[:, 2], zero, -v[:, 0], -v[:, 1], v[:, 0], zero),
                       -1).reshape(-1, 3, 3)


class Problem:
    def __init__(self, state, free_params, constant_pose, fixed_translation, constant_camera):
        """free_params: refined intrinsics indices; constant_pose (N,) bool; fixed_translation: list of
        (image, dimension) kept constant; constant_camera (C,) bool."""
        self.state = state
        device = state.device
        keypoints, points, _ = state.observations()
        self.keypoints = keypoints
        self.images = state.image_of[keypoints]
        self.cameras = state.camera[self.images]
        self.point_ids, self.point_index = torch.unique_consecutive(points, return_inverse=True)
        self.num_points = len(self.point_ids)
        self.free_params = torch.as_tensor(free_params, dtype=torch.long, device=device)

        parameterized = torch.zeros(state.num_images, dtype=torch.bool, device=device)
        parameterized[self.images] = True
        pose_free = (parameterized & ~constant_pose)[:, None].expand(-1, 6).clone()
        for image, dimension in fixed_translation:
            pose_free[image, 3 + dimension] = False
        used_cameras = torch.zeros(len(state.params), dtype=torch.bool, device=device)
        used_cameras[self.cameras] = True
        camera_free = (used_cameras & ~constant_camera)[:, None].expand(-1, len(free_params)).clone()
        flags = torch.cat((pose_free.reshape(-1), camera_free.reshape(-1)))
        index = torch.cumsum(flags.long(), 0) - 1
        self.size = int(flags.sum())
        index[~flags] = self.size  # Constant parameters go to a dump row.
        self.pose_index = index[:pose_free.numel()].reshape(-1, 6)
        self.camera_index = index[pose_free.numel():].reshape(camera_free.shape)
        self.obs_index = torch.cat((self.pose_index[self.images], self.camera_index[self.cameras]), -1)
        self.direct = self.size <= direct_max_size(device)
        # Observations sorted by point already; CSR over points.
        self.point_ptr = torch.searchsorted(self.point_index,
                                            torch.arange(self.num_points + 1, device=device))

    # Parameters -------------------------------------------------------------------------------------------

    def get(self):
        s = self.state
        return (s.rotation.clone(), s.translation.clone(), s.params.clone(), s.xyz[self.point_ids].clone())

    def set(self, values):
        s = self.state
        s.rotation, s.translation, s.params = values[0], values[1], values[2]
        s.xyz[self.point_ids] = values[3]

    def plus(self, values, delta_y, delta_x):
        rotation, translation, params, xyz = values
        padded = torch.cat((delta_y, delta_y.new_zeros(1)))
        pose = padded[self.pose_index]
        rotation = so3_exp(pose[:, :3]) @ rotation
        translation = translation + pose[:, 3:]
        params = params.clone()
        params[:, self.free_params] += padded[self.camera_index]
        return rotation, translation, params, xyz + delta_x

    # Residuals --------------------------------------------------------------------------------------------

    def evaluate(self, values, jacobians=False):
        rotation, translation, params, xyz = values
        s = self.state
        r = rotation[self.images]
        point = xyz[self.point_index]
        rotated = mv(r, point)
        in_camera = rotated + translation[self.images]
        result = s.model.project(params[self.cameras], in_camera, jacobians)
        pixels, valid = result[0], result[1]
        residuals = torch.where(valid[:, None], pixels - s.xy[self.keypoints], torch.zeros_like(pixels))
        squared = (residuals * residuals).sum(-1)
        cost = (torch.sqrt(1 + squared) - 1).sum()  # 1/2 sum rho(s), rho(s) = 2 (sqrt(1 + s) - 1)
        if not jacobians:
            return cost
        d_point, d_params = result[2], result[3]
        weight = (1 + squared) ** -0.25  # sqrt(rho'(s))
        residuals = residuals * weight[:, None]
        j_point = mm(d_point, r) * weight[:, None, None]
        j_pose = torch.cat((mm(d_point, -skew(rotated)), d_point), -1)
        j_camera = torch.cat((j_pose, d_params[:, :, self.free_params]), -1) * weight[:, None, None]
        return cost, residuals, j_camera, j_point

    # Linear algebra ---------------------------------------------------------------------------------------

    def normal_equations(self, residuals, j_camera, j_point):
        n = self.size + 1
        index = self.obs_index
        j_camera_t, j_point_t = j_camera.transpose(1, 2), j_point.transpose(1, 2)
        g_y = residuals.new_zeros(n).index_add_(0, index.reshape(-1), mv(j_camera_t, residuals).reshape(-1))
        g_x = residuals.new_zeros(self.num_points, 3).index_add_(0, self.point_index, mv(j_point_t, residuals))
        v = residuals.new_zeros(self.num_points, 3, 3).index_add_(0, self.point_index, mm(j_point_t, j_point))
        w = mm(j_camera_t, j_point)  # (O, D, 3)
        u_blocks = mm(j_camera_t, j_camera)  # (O, D, D)
        diag_y = residuals.new_zeros(n).index_add_(0, index.reshape(-1),
                                                   torch.diagonal(u_blocks, dim1=1, dim2=2).reshape(-1))
        return dict(g_y=g_y[:-1], g_x=g_x, v=v, w=w, u_blocks=u_blocks, diag_y=diag_y[:-1],
                    diag_x=torch.diagonal(v, dim1=1, dim2=2).clone())

    @staticmethod
    def lm_diagonal(diag):
        """Ceres' LM diagonal with Jacobi scaling, in unscaled parameters."""
        scale = 1 + torch.sqrt(diag)
        return torch.clamp(diag / scale ** 2, 1e-6, 1e32) * scale ** 2

    def solve(self, system, radius):
        damp_y = self.lm_diagonal(system["diag_y"]) / radius
        damp_x = self.lm_diagonal(system["diag_x"]) / radius
        v = system["v"] + torch.diag_embed(damp_x)
        v_inv = inverse3(v)
        if not bool(torch.isfinite(v_inv).all()):
            return None
        g_y, g_x, w = system["g_y"], system["g_x"], system["w"]
        v_inv_g = mv(v_inv, g_x)  # (P, 3)
        rhs = -g_y + self._scatter_y(mv(w, v_inv_g[self.point_index]))
        delta_y = None
        if self.direct:
            try:
                delta_y = self._solve_direct(system, damp_y, v_inv, rhs)
            except torch.OutOfMemoryError:
                LOGGER.warning("Out of GPU memory for the dense solve of %d parameters: iterative from now on",
                               self.size)
                self.direct = False
                torch.cuda.empty_cache()
        if not self.direct:
            delta_y = self._solve_iterative(system, damp_y, v_inv, rhs)
        if delta_y is None or not bool(torch.isfinite(delta_y).all()):
            return None
        padded = torch.cat((delta_y, delta_y.new_zeros(1)))
        wt_dy = mv(w.transpose(1, 2), padded[self.obs_index])
        sum_wt_dy = torch.zeros_like(g_x).index_add_(0, self.point_index, wt_dy)
        delta_x = mv(v_inv, -g_x - sum_wt_dy)
        return delta_y, delta_x

    def _scatter_y(self, values):
        out = values.new_zeros(self.size + 1).index_add_(0, self.obs_index.reshape(-1), values.reshape(-1))
        return out[:-1]

    def _pairs(self):
        """Observation pairs (a, b), a < b, of each point and their image-pair slot; fixed during a solve."""
        if not hasattr(self, "pair_a"):
            device = self.obs_index.device
            count = len(self.obs_index)
            position = torch.arange(count, device=device) - self.point_ptr[self.point_index]
            partners = (self.point_ptr[1:] - self.point_ptr[:-1])[self.point_index] - position - 1
            a = torch.repeat_interleave(torch.arange(count, device=device), partners)
            b = a + 1 + torch.arange(len(a), device=device) - torch.repeat_interleave(
                torch.cumsum(partners, 0) - partners, partners)
            num_images = self.state.num_images
            self.slot_keys, self.pair_slot = torch.unique(self.images[a] * num_images + self.images[b],
                                                          return_inverse=True)
            self.pair_a, self.pair_b = a, b
            # Rows of the reduced system per image (all observations of an image share them).
            self.image_rows = torch.full((num_images, self.obs_index.shape[1]), self.size, dtype=torch.long,
                                         device=device)
            self.image_rows[self.images] = self.obs_index
        return self.pair_a, self.pair_b, self.pair_slot

    def _solve_direct(self, system, damp_y, v_inv, rhs):
        """Dense Schur complement S = U - W V^-1 W^T, accumulated in D x D blocks per image pair, then
        Cholesky."""
        n = self.size + 1
        w = system["w"]
        size = w.shape[1]
        num_images = self.state.num_images
        pair_a, pair_b, pair_slot = self._pairs()
        w_t = w.transpose(1, 2)
        w_v = mm(w, v_inv[self.point_index])  # (O, D, 3)
        diagonal = w.new_zeros(num_images, size, size).index_add_(
            0, self.images, system["u_blocks"] - mm(w_v, w_t))
        slots = w.new_zeros(len(self.slot_keys), size, size)
        step = max(1, PAIR_BUDGET // size ** 2)
        for start in range(0, len(pair_a), step):
            a, b = pair_a[start:start + step], pair_b[start:start + step]
            slots.index_add_(0, pair_slot[start:start + step], mm(w_v[a], w_t[b]), alpha=-1.0)
        s = torch.zeros(n * n, dtype=w.dtype, device=w.device)
        if not hasattr(self, "dense_index"):  # Fixed during a bundle adjustment.
            rows = self.image_rows
            first, second = self.slot_keys // num_images, self.slot_keys % num_images
            self.dense_index = [(rows_a[:, :, None] * n + rows_b[:, None, :]).reshape(-1) for rows_a, rows_b in
                                ((rows, rows), (rows[first], rows[second]), (rows[second], rows[first]))]
        for index, blocks in zip(self.dense_index, (diagonal, slots, slots.transpose(1, 2))):
            s.index_add_(0, index, blocks.reshape(-1))
        s = s.reshape(n, n)[:-1, :-1]
        s.diagonal().add_(damp_y)
        factor, info = torch.linalg.cholesky_ex(s)
        if int(info) != 0:
            return None
        return torch.cholesky_solve(rhs[:, None], factor)[:, 0]

    def _solve_iterative(self, system, damp_y, v_inv, rhs):
        """Conjugate gradients on the implicit Schur complement with a block-diagonal preconditioner."""
        index, w, u_blocks = self.obs_index, system["w"], system["u_blocks"]
        w_t = w.transpose(1, 2)

        def apply(x):
            padded = torch.cat((x, x.new_zeros(1)))
            local = padded[index]
            out = self._scatter_y(mv(u_blocks, local)) + damp_y * x
            wt = torch.zeros(self.num_points, 3, dtype=x.dtype, device=x.device).index_add_(
                0, self.point_index, mv(w_t, local))
            y = mv(v_inv, wt)
            return out - self._scatter_y(mv(w, y[self.point_index]))

        precond = self._block_jacobi(u_blocks, w, v_inv, damp_y)
        x = torch.zeros_like(rhs)
        r = rhs.clone()
        z = precond(r)
        p = z.clone()
        rz = r @ z
        q_previous = 0.0
        for iteration in range(1, CG_MAX_ITERATIONS + 1):
            ap = apply(p)
            alpha = rz / (p @ ap)
            x = x + alpha * p
            r = r - alpha * ap
            q = float(-(x @ (rhs + r)))  # Ceres' Q-ratio test (Nash and Sofer).
            if q != 0 and iteration * (q - q_previous) / q < CG_ETA:
                break
            q_previous = q
            z = precond(r)
            rz_new = r @ z
            p = z + (rz_new / rz) * p
            rz = rz_new
        return x

    def _block_jacobi(self, u_blocks, w, v_inv, damp_y):
        """Ceres' SCHUR_JACOBI: the inverted diagonal blocks of S, one per pose and one per camera."""
        n = self.size
        groups = ((self.images, self.pose_index, slice(0, 6)),
                  (self.cameras, self.camera_index, slice(6, u_blocks.shape[1])))
        inverses = []
        for block_ids, rows_of_block, part in groups:
            width = rows_of_block.shape[1]
            if width == 0:
                continue
            num_blocks = len(rows_of_block)
            full = w.new_zeros(num_blocks, width, width).index_add_(0, block_ids, u_blocks[:, part, part])
            # Pairs of observations of one point in one block: aggregate their W rows first.
            key = self.point_index * num_blocks + block_ids
            unique, inverse = torch.unique(key, return_inverse=True)
            aggregated = w.new_zeros(len(unique), width, 3).index_add_(0, inverse, w[:, part])
            point, block = unique // num_blocks, unique % num_blocks
            full.index_add_(0, block, mm(mm(aggregated, v_inv[point]), aggregated.transpose(1, 2)), alpha=-1.0)
            valid = rows_of_block < n
            full.diagonal(dim1=1, dim2=2).add_(torch.where(valid, damp_y[rows_of_block.clamp_max(n - 1)],
                                                           torch.zeros_like(full[:, 0])))
            mask = valid[:, :, None] & valid[:, None, :]
            full = torch.where(mask, full, torch.zeros_like(full)) + torch.diag_embed((~valid).to(full.dtype))
            inverses.append((torch.linalg.inv(full), rows_of_block, valid))

        def apply(r):
            padded = torch.cat((r, r.new_zeros(1)))
            out = torch.zeros_like(padded)
            for inverse, rows, valid in inverses:
                values = mv(inverse, padded[rows] * valid) * valid
                out.index_add_(0, rows.reshape(-1), values.reshape(-1))
            return out[:-1]

        return apply


def bundle_adjust(state, free_params, constant_pose, fixed_translation=(), constant_camera=None,
                  max_iterations=100, function_tolerance=1e-6, gradient_tolerance=1e-4):
    """Run the bundle adjustment in place. Returns a short summary dict."""
    device = state.device
    if constant_camera is None:
        constant_camera = torch.zeros(len(state.params), dtype=torch.bool, device=device)
    problem = Problem(state, free_params, constant_pose, fixed_translation, constant_camera)
    if problem.num_points == 0:
        return dict(iterations=0, initial_cost=0.0, final_cost=0.0)
    values = problem.get()
    cost, residuals, j_camera, j_point = problem.evaluate(values, jacobians=True)
    initial_cost = float(cost)
    system = problem.normal_equations(residuals, j_camera, j_point)
    radius, decrease_factor = 1e4, 2.0
    invalid_steps = 0
    iteration = 0
    if max(float(system["g_y"].abs().max()) if problem.size else 0.0,
           float(system["g_x"].abs().max())) <= gradient_tolerance:
        return dict(iterations=0, initial_cost=initial_cost, final_cost=initial_cost)
    while iteration < max_iterations:
        iteration += 1
        step = problem.solve(system, radius)
        if step is None:
            invalid_steps += 1
            radius /= decrease_factor
            decrease_factor *= 2
            if invalid_steps >= 10 or radius < 1e-32:
                break
            continue
        invalid_steps = 0
        delta_y, delta_x = step
        padded = torch.cat((delta_y, delta_y.new_zeros(1)))
        j_delta = mv(j_camera, padded[problem.obs_index]) + mv(j_point, delta_x[problem.point_index])
        model_change = -float(((residuals * j_delta).sum() + 0.5 * (j_delta * j_delta).sum()))
        candidate = problem.plus(values, delta_y, delta_x)
        # Evaluated with its Jacobians: steps are almost always accepted, and the next iteration needs them.
        evaluated = problem.evaluate(candidate, jacobians=True)
        new_cost = float(evaluated[0])
        if not math.isfinite(new_cost):
            radius /= decrease_factor
            decrease_factor *= 2
            continue
        if abs(float(cost) - new_cost) <= function_tolerance * float(cost):
            break  # Ceres: function tolerance reached, the candidate is not taken.
        quality = (float(cost) - new_cost) / model_change if model_change > 0 else -1.0
        if quality > 1e-3:
            values = candidate
            radius = min(radius / max(1 / 3, 1 - (2 * quality - 1) ** 3), 1e16)
            decrease_factor = 2.0
            cost, residuals, j_camera, j_point = evaluated
            system = problem.normal_equations(residuals, j_camera, j_point)
            if max(float(system["g_y"].abs().max()) if problem.size else 0.0,
                   float(system["g_x"].abs().max())) <= gradient_tolerance:
                break
        else:
            radius /= decrease_factor
            decrease_factor *= 2
            if radius < 1e-32:
                break
    problem.set(values)
    if len(free_params):
        state.intrinsics_changed()
    return dict(iterations=iteration, initial_cost=initial_cost, final_cost=float(cost))
