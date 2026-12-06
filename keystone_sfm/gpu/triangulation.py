"""COLMAP's point triangulation (geometry/triangulation.cc, estimators/triangulation.cc), batched.

A set is a group of observations (viewing rays with their cameras) that may belong to one 3D point.
estimate_points runs COLMAP's LO-RANSAC on many sets of any sizes at once (ragged, members sorted by set):
two-view hypotheses (DLT), the angular error of every member, inlier count then error sum as the support, a
local optimization with the multi-view triangulation of the inliers, and the cheirality and
triangulation-angle checks of TriangulationEstimator. As COLMAP, all pairs are tried for sets of up to
MAX_EXHAUSTIVE members; larger sets get SAMPLED_PAIRS random pairs (COLMAP stops sampling adaptively, after
a few dozen pairs for sets with mostly inliers).
"""

import math

import torch

from keystone_sfm.gpu.cameras import EPSILON

MAX_EXHAUSTIVE = 15  # COLMAP's kExhaustiveSamplingThreshold.
SAMPLED_PAIRS = 256
LOCAL_ITERATIONS = 10  # COLMAP's kMaxNumLocalTrials.
ELEMENT_BUDGET = 2 ** 24  # Hypothesis-member pairs evaluated at once.
JACOBI_SWEEPS = 12
EIGH_BATCH = 2 ** 14
JACOBI_ROUNDS = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))  # Disjoint pairs rotate together.


def _pair_table(count, device):
    """All pairs (i < j) of count members, ordered by j, so that the first n(n-1)/2 are the pairs of n."""
    pairs = [(i, j) for j in range(count) for i in range(j)]
    return torch.tensor(pairs, dtype=torch.long, device=device).reshape(-1, 2)


def _mm(a, b):
    """a @ b for batches of 4x4 matrices, as a broadcast product (faster than batched cuBLAS at this size)."""
    return (a[:, :, :, None] * b[:, None, :, :]).sum(2)


def jacobi_eigen(matrices):
    """Eigenvalues (..., 4) and eigenvectors (..., 4, 4) of symmetric 4x4 matrices by Jacobi rotations;
    batched element-wise, without the batch limits of cuSOLVER."""
    shape = matrices.shape
    a = matrices.reshape(-1, 4, 4).clone()
    n = len(a)
    v = torch.eye(4, dtype=a.dtype, device=a.device).repeat(n, 1, 1)
    off_diagonal = 1 - torch.eye(4, dtype=a.dtype, device=a.device)
    for sweep in range(JACOBI_SWEEPS):
        if sweep >= 3:  # Converged when the off-diagonal part is negligible.
            square = a * a
            if not bool(((square * off_diagonal).sum((1, 2)) > 1e-30 * square.sum((1, 2))).any()):
                break
        for pairs in JACOBI_ROUNDS:
            rotation = torch.zeros(n, 16, dtype=a.dtype, device=a.device)
            for p, q in pairs:
                apq, app, aqq = a[:, p, q], a[:, p, p], a[:, q, q]
                nonzero = apq != 0
                theta = (aqq - app) / (2 * torch.where(nonzero, apq, torch.ones_like(apq)))
                t = torch.where(theta == 0, torch.ones_like(theta),
                                torch.sign(theta) / (theta.abs() + torch.sqrt(theta * theta + 1)))
                t = torch.where(nonzero, t, torch.zeros_like(t))
                c = 1 / torch.sqrt(t * t + 1)
                s = t * c
                rotation[:, 4 * p + p] = c
                rotation[:, 4 * q + q] = c
                rotation[:, 4 * p + q] = s
                rotation[:, 4 * q + p] = -s
            rotation = rotation.reshape(n, 4, 4)
            a = _mm(_mm(rotation.transpose(1, 2), a), rotation)
            v = _mm(v, rotation)
    return torch.diagonal(a, dim1=1, dim2=2).reshape(shape[:-1]), v.reshape(shape)


def _smallest(matrices):
    """Homogeneous eigenvectors of the smallest eigenvalues of (n, 4, 4) symmetric matrices."""
    try:
        return torch.linalg.eigh(matrices)[1][..., 0]
    except torch.linalg.LinAlgError:  # cuSOLVER did not converge: Jacobi rotations for this batch.
        values, vectors = jacobi_eigen(matrices)
        smallest = values.argmin(-1)
        return torch.gather(vectors, -1, smallest[:, None, None].expand(-1, 4, 1))[..., 0]


def smallest_eigenvector(matrices):
    """Eigenvector of the smallest eigenvalue of symmetric (..., 4, 4) matrices, dehomogenized; and ok.

    torch.linalg.eigh in batches of EIGH_BATCH (cuSOLVER's batched solver rejects 32k matrices and more); much
    faster than jacobi_eigen, which takes thousands of small kernels, and equal to ~1e-10. Matrices that are not
    finite give not ok."""
    shape = matrices.shape[:-2]
    flat = matrices.reshape(-1, 4, 4)
    finite = torch.isfinite(flat).all(-1).all(-1)
    flat = torch.where(finite[:, None, None], flat, torch.eye(4, dtype=flat.dtype, device=flat.device))
    homogeneous = torch.cat([_smallest(flat[start:start + EIGH_BATCH])
                             for start in range(0, len(flat), EIGH_BATCH)]) if len(flat) else flat[:, 0]
    homogeneous = torch.where(finite[:, None], homogeneous, torch.zeros_like(homogeneous)).reshape(*shape, 4)
    ok = homogeneous[..., 3] != 0
    w = torch.where(ok, homogeneous[..., 3], torch.ones_like(homogeneous[..., 3]))
    return homogeneous[..., :3] / w[..., None], ok


def triangulate_two(projections1, projections2, rays1, rays2):
    """COLMAP's TriangulatePoint (DLT on normalized points); projections (..., 3, 4), rays (..., 3)."""
    p1 = rays1[..., :2] / rays1[..., 2:]
    p2 = rays2[..., :2] / rays2[..., 2:]
    rows = torch.stack((p1[..., :1] * projections1[..., 2, :] - projections1[..., 0, :],
                        p1[..., 1:] * projections1[..., 2, :] - projections1[..., 1, :],
                        p2[..., :1] * projections2[..., 2, :] - projections2[..., 0, :],
                        p2[..., 1:] * projections2[..., 2, :] - projections2[..., 1, :]), -2)
    return smallest_eigenvector((rows[..., :, :, None] * rows[..., :, None, :]).sum(-3))  # rows^T rows


def positive_depth(projections, points):
    """COLMAP's HasPointPositiveDepth; projections (..., 3, 4), points (..., 3)."""
    return (projections[..., 2, :3] * points).sum(-1) + projections[..., 2, 3] >= EPSILON


def angle_between(a, b):
    return torch.atan2(torch.linalg.cross(a, b).norm(dim=-1), (a * b).sum(-1))


def triangulation_angle(center1, center2, points):
    """COLMAP's CalculateTriangulationAngle: min(angle, pi - angle) between the two rays to the point."""
    angle = angle_between(points - center1, points - center2)
    return torch.minimum(angle, math.pi - angle)


def angular_errors(projections, rays, points):
    """COLMAP's CalculateAngularReprojectionError: angle between a ray and its camera-frame point."""
    in_camera = (projections[..., :3] * points[..., None, :]).sum(-1) + projections[..., 3]
    cosine = (rays * in_camera).sum(-1) / in_camera.norm(dim=-1)
    return torch.arccos(torch.clamp(cosine, -1.0, 1.0))


def _segments(counts):
    """Segment index and position within the segment of each element, for segment sizes counts."""
    index = torch.repeat_interleave(torch.arange(len(counts), device=counts.device), counts)
    position = torch.arange(len(index), device=counts.device) - (torch.cumsum(counts, 0) - counts)[index]
    return index, position


class _Sets:
    """Members (M,) sorted by set, with their cameras and rays."""

    def __init__(self, projections, rays, centers, set_of, num_sets):
        self.projections, self.rays, self.centers, self.set_of = projections, rays, centers, set_of
        self.num_sets = num_sets
        self.counts = torch.bincount(set_of, minlength=num_sets)
        self.offsets = torch.cumsum(self.counts, 0) - self.counts

    def support(self, points, element_set, element_member, mask, max_sq, scale, num_groups, group_of_element):
        """Inliers per element and score per group (hypothesis or set): count, then smaller error sum."""
        errors = angular_errors(self.projections[element_member], self.rays[element_member], points[element_set])
        errors = errors * errors
        inliers = (errors <= max_sq) & mask
        count = torch.zeros(num_groups, dtype=errors.dtype, device=errors.device).index_add_(
            0, group_of_element, inliers.to(errors.dtype))
        error_sum = torch.zeros_like(count).index_add_(0, group_of_element, torch.where(inliers, errors, 0.0))
        return inliers, count - error_sum / scale

    def pair_angle_ok(self, points, inliers, active, min_angle):
        """Whether some pair of inlier members has a triangulation angle of at least min_angle."""
        counts = torch.where(active, self.counts, torch.zeros_like(self.counts))
        pair_set, position = _segments(counts * counts)
        n = counts[pair_set]
        first = self.offsets[pair_set] + position // n
        second = self.offsets[pair_set] + position % n
        use = inliers[first] & inliers[second] & (first < second)
        angle = triangulation_angle(self.centers[first[use]], self.centers[second[use]], points[pair_set[use]])
        best = torch.zeros(self.num_sets, dtype=angle.dtype, device=angle.device)
        best.scatter_reduce_(0, pair_set[use], angle, reduce="amax")
        return best >= min_angle


def _estimate(sets, max_error, min_angle, generator):
    device = sets.set_of.device
    counts, offsets, num_sets = sets.counts, sets.offsets, sets.num_sets
    max_sq = max_error * max_error
    scale = float(counts.max()) * max_sq + 1
    # Hypotheses: member pairs, all of them for small sets.
    exhaustive = counts <= MAX_EXHAUSTIVE
    num_hypotheses = torch.where(exhaustive, counts * (counts - 1) // 2, torch.full_like(counts, SAMPLED_PAIRS))
    num_hypotheses = torch.where(counts >= 2, num_hypotheses, torch.zeros_like(num_hypotheses))
    hypothesis_set, k = _segments(num_hypotheses)
    table = _pair_table(MAX_EXHAUSTIVE, device)
    n = counts[hypothesis_set]
    random_first = (torch.rand(len(k), generator=generator, device=device, dtype=torch.float64) * n).long()
    random_second = (torch.rand(len(k), generator=generator, device=device, dtype=torch.float64) * (n - 1)).long()
    random_second = random_second + (random_second >= random_first).long()
    use_table = exhaustive[hypothesis_set]
    pair = table[k.clamp(max=len(table) - 1)]
    first = offsets[hypothesis_set] + torch.where(use_table, pair[:, 0], random_first)
    second = offsets[hypothesis_set] + torch.where(use_table, pair[:, 1], random_second)
    p, r, c = sets.projections, sets.rays, sets.centers
    points, ok = triangulate_two(p[first], p[second], r[first], r[second])
    ok &= positive_depth(p[first], points) & positive_depth(p[second], points)
    ok &= triangulation_angle(c[first], c[second], points) >= min_angle
    # Support of every hypothesis over all members of its set.
    element_hypothesis, element_position = _segments(n)
    element_member = offsets[hypothesis_set][element_hypothesis] + element_position
    _, score = sets.support(points, element_hypothesis, element_member, torch.ones_like(element_member, dtype=bool),
                            max_sq, scale, len(k), element_hypothesis)
    score = torch.where(ok, score, torch.full_like(score, -1.0))
    best_score = torch.full((num_sets,), -2.0, dtype=score.dtype, device=device)
    best_score.scatter_reduce_(0, hypothesis_set, score, reduce="amax")
    is_best = score == best_score[hypothesis_set]
    best = torch.full((num_sets,), len(k), dtype=torch.long, device=device)
    best.scatter_reduce_(0, hypothesis_set[is_best], torch.nonzero(is_best)[:, 0], reduce="amin")
    found = best_score >= 0
    point = torch.zeros(num_sets, 3, dtype=points.dtype, device=device)
    point[found] = points[best[found]]
    members = torch.arange(len(sets.set_of), device=device)
    inliers, score = sets.support(point, sets.set_of, members, found[sets.set_of], max_sq, scale, num_sets,
                                  sets.set_of)
    score = torch.where(found, score, torch.full_like(score, -1.0))
    # Local optimization: multi-view triangulation of the inliers, kept while the support improves.
    num_inliers = torch.bincount(sets.set_of[inliers], minlength=num_sets)
    active = found & (num_inliers > 2)
    for _ in range(LOCAL_ITERATIONS):
        if not bool(active.any()):
            break
        use = inliers & active[sets.set_of]
        p_use, r_use = p[use], r[use]
        terms = p_use - r_use[:, :, None] * (r_use[:, :, None] * p_use).sum(1, keepdim=True)
        matrices = torch.zeros(num_sets, 4, 4, dtype=p.dtype, device=device).index_add_(
            0, sets.set_of[use], (terms[:, :, :, None] * terms[:, :, None, :]).sum(1))
        local, local_ok = smallest_eigenvector(matrices)
        bad_depth = use & ~positive_depth(p, local[sets.set_of])
        local_ok &= torch.bincount(sets.set_of[bad_depth], minlength=num_sets) == 0
        local_ok &= sets.pair_angle_ok(local, use, active, min_angle)
        local_inliers, local_score = sets.support(local, sets.set_of, members, active[sets.set_of], max_sq, scale,
                                                  num_sets, sets.set_of)
        better = active & local_ok & (local_score > score)
        point = torch.where(better[:, None], local, point)
        inliers = torch.where(better[sets.set_of], local_inliers, inliers)
        score = torch.where(better, local_score, score)
        num_inliers = torch.bincount(sets.set_of[inliers], minlength=num_sets)
        active = better & (num_inliers >= 2)
    success = found & (num_inliers >= 2)
    return point, success, inliers & success[sets.set_of]


def estimate_points(projections, rays, centers, set_of, num_sets, max_error, min_angle, generator=None):
    """LO-RANSAC triangulation of num_sets sets; members (M,) sorted by set (set_of, non-decreasing).

    projections (M, 3, 4) cam_from_world, rays (M, 3) unit camera-frame rays, centers (M, 3) projection
    centers. max_error and min_angle in radians. Returns points (S, 3), success (S,), inliers (M,).
    """
    device = set_of.device
    points = projections.new_zeros(num_sets, 3)
    success = torch.zeros(num_sets, dtype=torch.bool, device=device)
    inliers = torch.zeros(len(set_of), dtype=torch.bool, device=device)
    if num_sets == 0:
        return points, success, inliers
    counts = torch.bincount(set_of, minlength=num_sets)
    hypotheses = torch.where(counts <= MAX_EXHAUSTIVE, counts * (counts - 1) // 2,
                             torch.full_like(counts, SAMPLED_PAIRS))
    work = torch.cumsum(hypotheses * counts + counts, 0)
    set_offsets = torch.cumsum(counts, 0) - counts
    start = 0
    while start < num_sets:  # Chunks of sets with at most ELEMENT_BUDGET hypothesis-member pairs.
        before = int(work[start - 1]) if start else 0
        end = max(start + 1, int(torch.searchsorted(work, before + ELEMENT_BUDGET, right=True)))
        end = min(end, num_sets)
        lo = int(set_offsets[start])
        hi = int(set_offsets[end - 1] + counts[end - 1])
        part = slice(lo, hi)
        sets = _Sets(projections[part], rays[part], centers[part], set_of[part] - start, end - start)
        points[start:end], success[start:end], inliers[part] = _estimate(sets, max_error, min_angle, generator)
        start = end
    return points, success, inliers
