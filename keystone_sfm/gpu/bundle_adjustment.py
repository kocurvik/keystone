"""Bundle adjustment on the GPU: Levenberg-Marquardt over the poses, the camera parameters and the points.

Adapted from VGGT-mu's refinement (vggtmu.reconstruction.refinement, MIT) to all COLMAP camera models, cameras
shared by any images, a choice of camera parameters to refine and any images with fixed poses.

The cost is the soft-L1 reprojection error in pixels, as in Keystone's CPU backend (COLMAP with Ceres). The
points are eliminated by the Schur complement; the reduced camera system is dense and solved by Cholesky, so
the memory grows with the square of the number of camera variables. The variables and the cost are float64;
the linearization and the reduced system are float64 by default, optionally float32. The damping is
Levenberg-Marquardt's, as in Ceres: lambda times the diagonal of J^T J for all variables, so the reduced system
is formed again after a rejected step. The gauge is COLMAP's: per group of connected images, the pose of one
image and one translation coordinate of another.
"""

from dataclasses import dataclass, field

import torch

from keystone_sfm.gpu.camera_models import model_info, project, project_with_jacobians

CHUNK_ELEMENTS = 2 ** 26  # Doubles of pair products (and their factors) per chunk of the Schur complement.
INVALID_ERROR = 100.0  # Pixels: the cost of an observation behind its camera (or outside the model's domain).


@dataclass
class Problem:
    """The variables and observations of a bundle adjustment.

    R (N, 3, 3), t (N, 3): camera-from-world poses of the images; params (C, P): the parameters of the cameras
    in COLMAP's order; camera (N,): the camera of every image; X (Q, 3): the points; point, image (M,) and xy
    (M, 2): the observations, in pixels.
    """

    model: str
    R: torch.Tensor
    t: torch.Tensor
    params: torch.Tensor
    camera: torch.Tensor
    X: torch.Tensor
    point: torch.Tensor
    image: torch.Tensor
    xy: torch.Tensor

    def replace(self, **values):
        return Problem(**{**self.__dict__, **values})


@dataclass
class Summary:
    iterations: int = 0  # Accepted steps (and a last iteration in which none decreased the cost).
    rejected: int = 0  # Steps tried and rejected (Cholesky failed, or the cost or validity got worse).
    initial_cost: float = 0.0
    final_cost: float = 0.0
    converged: bool = False
    history: list = field(default_factory=list)


def scatter(index, values, size):
    return values.new_zeros(size, *values.shape[1:]).index_add_(0, index, values)


def skew(v):
    z = torch.zeros_like(v[..., 0])
    return torch.stack([z, -v[..., 2], v[..., 1], v[..., 2], z, -v[..., 0], -v[..., 1], v[..., 0], z],
                       -1).reshape(*v.shape, 3)


def so3_exp(w):
    theta = w.norm(dim=-1, keepdim=True)[..., None]
    K = skew(w / theta[..., 0].clamp_min(1e-12))
    I = torch.eye(3, dtype=w.dtype, device=w.device)
    return I + torch.sin(theta) * K + (1 - torch.cos(theta)) * K @ K


def segment_index(n, total):
    """For segments of lengths n (sum total, given so that nothing waits for the GPU): the segment of every
    element and its index within the segment."""
    segment = torch.repeat_interleave(torch.arange(len(n), device=n.device), n, output_size=total)
    return segment, torch.arange(total, device=n.device) - (torch.cumsum(n, 0) - n)[segment]


def pairs(start_a, length_a, start_b, length_b, total):
    """All pairs (a, b) of entries of the same point, for points with entries a at start_a .. start_a +
    length_a and b at start_b .. start_b + length_b; total: the number of pairs."""
    point, k = segment_index(length_a * length_b, total)
    return start_a[point] + k // length_b[point], start_b[point] + k % length_b[point]


def ordered_pairs(start, length, total):
    """The pairs a < b of entries of the same point, for points with entries at start .. start + length;
    total: the number of pairs."""
    point, k = segment_index(length * (length - 1) // 2, total)
    # k = b (b - 1) / 2 + a with a < b: b from the square root, corrected for rounding.
    b = ((1 + torch.sqrt(1 + 8 * k.double())) / 2).long()
    b = b - (b * (b - 1) // 2 > k).long()
    b = b + ((b + 1) * b // 2 <= k).long()
    return start[point] + k - b * (b - 1) // 2, start[point] + b


def outer(A, B):
    """A B^T per row, for a short inner dimension: summed term by term (batches of tiny GEMMs are slow in
    cuBLAS, 6-12x; a broadcast product and a sum, up to 1.6x)."""
    out = A[:, :, None, 0] * B[:, None, :, 0]
    for i in range(1, A.shape[-1]):
        out.addcmul_(A[:, :, None, i], B[:, None, :, i])
    return out


def mv(A, v):
    return (A * v[..., None, :]).sum(-1)


def camera_points(R, t, X, point, image):
    RX = (R[image] * X[point][:, None, :]).sum(-1)
    return RX, RX + t[image]


def residuals(problem):
    """Reprojection residuals (M, 2) in pixels and whether each projection is valid (M,)."""
    _, p = camera_points(problem.R, problem.t, problem.X, problem.point, problem.image)
    xy, valid = project(problem.model, problem.params[problem.camera[problem.image]], p)
    return xy - problem.xy, valid


def soft_l1(r, valid, loss_scale):
    """The soft-L1 cost of residuals r (M, 2) (an invalid projection costs as a residual of INVALID_ERROR
    pixels), and s = |r / loss_scale|^2 (M,)."""
    s = (r / loss_scale).square().sum(-1)
    invalid = 2 * ((1 + (INVALID_ERROR / loss_scale) ** 2) ** 0.5 - 1)
    return loss_scale ** 2 * torch.where(valid, 2 * (torch.sqrt(1 + s) - 1), invalid).sum(dtype=torch.float64), s


def cost(problem, loss_scale, count_invalid=False):
    """Soft-L1 cost, as Ceres's SoftLOneLoss times loss_scale^2 summed over the observations; with
    count_invalid, also the number of invalid projections."""
    r, valid = residuals(problem)
    value = soft_l1(r, valid, loss_scale)[0]
    return (value, int((~valid).sum())) if count_invalid else value


def normal_equations(model, R, t, params, X, point, image, camera, xy, free, loss_scale, analytic, num_points):
    """The cost and the number of invalid projections (as in cost), and the blocks of the Gauss-Newton
    system of the IRLS-weighted soft-L1 problem: per observation, the camera-camera block Hc (M, k, k), the
    camera-point block W (M, k, 3) and the camera gradient gc (M, k), with k = 6 + len(free); per point, the
    point block V (Q, 3, 3) and gradient gx (Q, 3). Cost and system come from one projection: every LM step is
    evaluated with its Jacobians, which the next iteration uses (steps are almost never rejected)."""
    RX, p = camera_points(R, t, X, point, image)
    projected, valid, J_p, J_params = project_with_jacobians(model, params[camera], p, analytic=analytic)
    r = projected - xy
    total, s = soft_l1(r, valid, loss_scale)
    # Left perturbation: R <- exp(w) R, t <- t + dt. Row by row, -J [RX]x = RX x J (no tiny matrix products:
    # they are slow on the GPU).
    J_rotation = torch.linalg.cross(RX[:, None, :].expand(-1, 2, -1), J_p, dim=-1)
    Jc = torch.cat([J_rotation, J_p, J_params[:, :, free]], -1)
    Jx = outer(J_p, R[image].mT)  # J_p R
    w = valid / torch.sqrt(1 + s)  # Soft-L1 IRLS weights.
    wJc, wJx = w[:, None, None] * Jc, w[:, None, None] * Jx
    Hc = outer(wJc.mT, Jc.mT)
    W = outer(wJc.mT, Jx.mT)
    V = scatter(point, outer(wJx.mT, Jx.mT), num_points)
    gx = scatter(point, mv(Jx.mT, w[:, None] * r), num_points)
    gc = mv(wJc.mT, r)
    return total, (~valid).sum(), (Hc, W, V, gx, gc)


def add_products(blocks, key, A, B, a, b, alpha, inplace=False):
    """blocks (K, m, n) plus alpha A[a] B[b]^T at the blocks key (one function, so that compiled, the products
    are not written to memory before they are added). inplace: add to blocks itself (eager only; the compiled
    function must not mutate its input)."""
    return (blocks.index_add_ if inplace else blocks.index_add)(0, key, outer(A[a], B[b]), alpha=alpha)


COMPILED = {}


def compiled(function):
    """function compiled by torch.compile (once per process; shapes are dynamic)."""
    if function not in COMPILED:
        COMPILED[function] = torch.compile(function, dynamic=True)
    return COMPILED[function]


def connected_images(point, image, num_images):
    """A component label (N,) per image: images are connected when they observe a common point."""
    label = torch.arange(num_images, device=image.device)
    num_points = int(point.max()) + 1 if len(point) else 0
    while True:
        point_label = torch.full((num_points,), num_images, device=image.device).scatter_reduce(
            0, point, label[image], "amin")
        new = label.scatter_reduce(0, image, point_label[point], "amin")
        if torch.equal(new, label):
            return label
        label = new


def gauge(problem):
    """The pose variables (N, 6) held by default, as in COLMAP: per group of connected images, the pose of the
    first image, and the translation coordinate of the image farthest from it that fixes the scale; and the
    poses of images without observations. Pose variables are a rotation (3) and a translation (3)."""
    N, device = len(problem.R), problem.R.device
    label = connected_images(problem.point, problem.image, N)  # The first image of each image's group.
    held = torch.zeros(N, 6, dtype=torch.bool, device=device)
    observed = torch.zeros(N, dtype=torch.bool, device=device)
    observed[problem.image] = True
    held[~observed] = True
    centers = -(problem.R.mT @ problem.t[..., None])[..., 0]
    for first in torch.unique(label[observed]).tolist():
        held[first] = True
        members = (label == first).nonzero().flatten()
        baseline = centers[members] - centers[first]
        farthest = int(baseline.norm(dim=-1).argmax())
        if members[farthest] != first:
            # Scaling about the first image moves t = -R c along R (c - c_first): fix its largest coordinate.
            along = (problem.R[members[farthest]] @ baseline[farthest]).abs()
            held[members[farthest], 3 + int(along.argmax())] = True
    return held


def bundle_adjust(problem, refine_params=None, fixed_poses=None, loss_scale=1.0, max_iterations=100,
                  tolerance=1e-6, analytic=True, compile=False, dtype=torch.float64):
    """Levenberg-Marquardt on the soft-L1 reprojection error. Returns the adjusted Problem and a Summary.

    refine_params (P,) bool: the camera parameters to refine (default all; none: fixed intrinsics).
    fixed_poses (N,) bool: images whose poses stay (they then set the gauge); default the gauge of COLMAP
    (see gauge). loss_scale: of the soft-L1 loss, in pixels. tolerance: the relative cost decrease below which
    it stops. analytic: the analytic Jacobians of the camera models where they exist (False: torch.func).
    compile: the linearization and the cost compiled by torch.compile.
    dtype: of the linearization, the reduced camera system and its solve. torch.float32 is 1.7-1.9x faster per
    iteration on problems of 100 images (none on small ones, where kernel launches dominate), with results
    within ~1e-5 of float64's cost; its rounding of the cost (~5e-7 relative) can reject steps near a
    tolerance of 1e-6. The variables stay in float64, and the cost is summed in float64. (A float64 solve of a
    float32 system was no better: the precision is lost in the assembly.)
    """
    dt, device = torch.float64, problem.X.device
    order = torch.argsort(problem.point, stable=True)  # Observations sorted by point.
    problem = problem.replace(R=problem.R.to(dt), t=problem.t.to(dt), params=problem.params.to(dt), X=problem.X.to(dt),
                              point=problem.point[order], image=problem.image[order], xy=problem.xy[order].to(dt))
    info = model_info(problem.model)
    N, C, Q = len(problem.R), len(problem.params), len(problem.X)
    if refine_params is None:
        refine_params = torch.ones(info.num_params, dtype=torch.bool)
    free = torch.as_tensor(refine_params, dtype=torch.bool).nonzero().flatten().to(device)
    q = len(free)
    if fixed_poses is None:
        held_poses = gauge(problem)
    else:
        held_poses = torch.as_tensor(fixed_poses, dtype=torch.bool, device=device)[:, None].expand(N, 6)
    observed = torch.zeros(C, dtype=torch.bool, device=device)
    observed[problem.camera[problem.image]] = True

    image, point = problem.image, problem.point
    camera = problem.camera[image]
    # The reduced camera system is accumulated in blocks: of k x k per pair of images, and with shared cameras
    # 6 x q per image and camera and q x q per pair of cameras. The observations of a point by one camera share
    # its parameters: their blocks are summed per point and camera first, so that shared cameras take
    # O(track length) instead of O(track length^2) work. Without shared cameras the parameters are part of each
    # image's block, and the variables are ordered per image: its pose, then its camera's parameters.
    shared = bool(q) and len(torch.unique(problem.camera)) < N
    k = 6 if shared else 6 + q
    if shared:
        nc = 6 * N + q * C
        var = torch.cat([6 * image[:, None] + torch.arange(6, device=device),
                         6 * N + q * camera[:, None] + torch.arange(q, device=device)], 1)  # (M, 6 + q)
        held = torch.cat([held_poses.flatten(), (~observed).repeat_interleave(q)])  # Variables kept as they are.
    else:  # Each image its own camera.
        nc = k * N
        var = k * image[:, None] + torch.arange(k, device=device)
        held = torch.cat([held_poses, (~observed[problem.camera])[:, None].expand(N, q)], 1).flatten()
    held = held.nonzero().flatten()  # Variables kept as they are, by index.
    pc, pc_of = torch.unique(point * C + camera, return_inverse=True)
    pc_camera = pc % C

    def segments(index):
        n = torch.bincount(index, minlength=Q)
        return torch.cumsum(n, 0) - n, n

    obs_start, obs_len = segments(point)
    pc_start, pc_len = segments(pc // C)
    # Pairs per point: image-image (a < b), and with shared cameras image-camera and camera-camera.
    num_pairs = torch.stack([obs_len * (obs_len - 1) // 2, shared * obs_len * pc_len, shared * pc_len.square()], 1)
    work = (num_pairs.sum(1) * (k * k + 6 * k)).cumsum(0) // CHUNK_ELEMENTS  # Doubles per pair: products, factors.
    sizes = torch.unique_consecutive(work, return_counts=True)[1].tolist()
    totals = torch.stack([c.sum(0) for c in torch.split(num_pairs, sizes)]).tolist() if Q else []
    # Points of each chunk and its pair counts (on the host, so that the pairs are formed without waiting).
    chunks = [(chunk, *n) for chunk, n in zip(torch.split(torch.arange(Q, device=device), sizes), totals)]
    equations = compiled(normal_equations) if compile else normal_equations
    if compile:
        products = compiled(add_products)
    else:
        def products(*args):
            return add_products(*args, inplace=True)

    def linearize(problem):
        """The cost, the number of invalid projections and the blocks of the normal equations."""
        value, invalid, system = equations(problem.model, problem.R.to(dtype), problem.t.to(dtype),
                                           problem.params.to(dtype), problem.X.to(dtype), point, image, camera,
                                           problem.xy.to(dtype), free, loss_scale, analytic, Q)
        return value, int(invalid), system

    def step(problem, dc, dx):
        params = problem.params.clone()
        if shared:
            pose = dc[:6 * N].reshape(N, 6)
            params[:, free] += dc[6 * N:].reshape(C, q)
        else:
            pose = dc.reshape(N, k)
            params[problem.camera[:, None], free] += pose[:, 6:]
        return problem.replace(R=so3_exp(pose[:, :3]) @ problem.R, t=problem.t + pose[:, 3:6], params=params,
                               X=problem.X + dx)

    def dense(blocks, rows, cols):
        """The matrix of blocks (rows * cols, m, n): (rows * m, cols * n)."""
        m, n = blocks.shape[1:]
        return blocks.view(rows, cols, m, n).permute(0, 2, 1, 3).reshape(rows * m, cols * n)

    def reduced_system(Hc, W, Y, gx, gc):
        """The reduced camera system S = H_cc - W V^-1 W^T and its right-hand side -(g_c - W V^-1 g_x).
        S is accumulated as U + U^T: image-image blocks of the pairs a <= b of observations of a point (a == b
        halved, with H_cc), image-camera blocks, and halved camera-camera blocks."""
        II = scatter(N * image + image, 0.5 * (Hc[:, :k, :k] - outer(Y[:, :k], W[:, :k])), N * N)
        if shared:
            YI, WI = scatter(pc_of, Y[:, 6:], len(pc)), scatter(pc_of, W[:, 6:], len(pc))
            IC = scatter(C * image + camera, Hc[:, :6, 6:], N * C)
            CC = scatter((C + 1) * camera, 0.5 * Hc[:, 6:, 6:], C * C)
        for chunk, num_ii, num_ic, num_cc in chunks:
            a, b = ordered_pairs(obs_start[chunk], obs_len[chunk], num_ii)
            II = products(II, N * image[a] + image[b], Y[:, :k], W[:, :k], a, b, -1.0)
            if shared:
                a, b = pairs(obs_start[chunk], obs_len[chunk], pc_start[chunk], pc_len[chunk], num_ic)
                IC = products(IC, C * image[a] + pc_camera[b], Y[:, :6], WI, a, b, -1.0)
                a, b = pairs(pc_start[chunk], pc_len[chunk], pc_start[chunk], pc_len[chunk], num_cc)
                CC = products(CC, C * pc_camera[a] + pc_camera[b], YI, WI, a, b, -0.5)
        U = dense(II, N, N)
        if shared:
            U = torch.cat([torch.cat([U, dense(IC, N, C)], 1),
                           torch.cat([U.new_zeros(q * C, 6 * N), dense(CC, C, C)], 1)])
        grad = mv(Y, gx[point]) - gc  # (M, 6 + q)
        return U + U.T, scatter(var.flatten(), grad.flatten(), nc)

    lam = 1e-4
    current, invalid, system = linearize(problem)
    summary = Summary(initial_cost=current.item())
    converged = False
    for iteration in range(max_iterations):
        Hc, W, V, gx, gc = system
        # Levenberg-Marquardt damping: lambda times the diagonal of J^T J, clamped as in Ceres.
        camera_diagonal = scatter(var.flatten(), Hc.diagonal(dim1=-2, dim2=-1).flatten(), nc).clamp(1e-6, 1e32)
        point_diagonal = V.diagonal(dim1=-2, dim2=-1).clamp(1e-6, 1e32)
        while True:
            Vinv = torch.linalg.inv(V + lam * torch.diag_embed(point_diagonal))
            Y = outer(W, Vinv[point].mT)  # W V^-1
            S, rhs = reduced_system(Hc, W, Y, gx, gc)
            S.diagonal().add_(lam * camera_diagonal)
            # Held variables: an identity block, no step (by index: a boolean mask would wait for the GPU).
            S.index_fill_(0, held, 0).index_fill_(1, held, 0)
            rhs.index_fill_(0, held, 0)
            S[held, held] = 1
            L, failed = torch.linalg.cholesky_ex(S)
            if not failed:
                dc = torch.cholesky_solve(rhs[:, None], L)[:, 0]
                dx = -mv(Vinv, gx + scatter(point, mv(W.mT, dc[var]), Q))
                candidate = step(problem, dc.to(dt), dx.to(dt))
                new, new_invalid, new_system = linearize(candidate)
                # A step that makes projections invalid is rejected, as Ceres rejects a failed evaluation: the
                # cost is not continuous there.
                if new < current and new_invalid <= invalid:
                    converged = (current - new) < tolerance * current
                    problem, current, invalid, system = candidate, new, new_invalid, new_system
                    lam = max(lam / 10, 1e-10)
                    break
            summary.rejected += 1
            lam *= 10
            if lam > 1e8:
                converged = True  # No step decreases the cost.
                break
        summary.history.append(current.item())
        summary.iterations = iteration + 1
        if converged:
            break
    summary.final_cost, summary.converged = current.item(), converged
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(len(order), device=device)
    return problem.replace(point=problem.point[inverse], image=problem.image[inverse], xy=problem.xy[inverse]), summary
