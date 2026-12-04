"""Placing the feed-forward predictions of overlapping chunks in one frame.

Two chunks that share images are linked by the similarity between their predictions of the shared
cameras. One similarity per chunk is then estimated from all links together, so that no chain or tree
of links accumulates drift, and links that disagree with the rest are dropped.
"""

from itertools import combinations
import logging
import math

import numpy as np
import pycolmap
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation


LOGGER = logging.getLogger(__name__)

MIN_SHARED_CAMERAS = 3  # Shared cameras, and inliers among them, needed to link two chunks.
MAX_ROTATION_ERROR = 10.0  # Degrees, for a shared camera to be an inlier of a link.
MAX_CENTER_ERROR = 0.1  # Same, as a fraction of the spread of the shared camera centers.
NUM_TRIALS = 256  # RANSAC samples of three shared cameras.
# Scales of the Cauchy loss on a link's residual: rotation (degrees), log-scale, and translation as a
# fraction of the chunk's camera spread.
ROTATION_SIGMA, SCALE_SIGMA, TRANSLATION_SIGMA = 2.0, 0.1, 0.1
MAX_RESIDUAL = 3.0  # Links above this many sigmas (or robust spreads of all residuals) are dropped.
NUM_REWEIGHTINGS = 20  # Per rotation, scale and translation solve.
NUM_JOINT_REWEIGHTINGS = 5


def fit_similarity(target, source):
    """Sim(3) (scale, rotation, translation) from source to target camera-to-world poses of the same images,
    or None if degenerate.

    The rotation fits the camera centers and the orientations together; scale and translation follow
    from the centers.
    """
    source_centers, target_centers = source[:, :3, 3], target[:, :3, 3]
    source_mean, target_mean = source_centers.mean(axis=0), target_centers.mean(axis=0)
    source_centers, target_centers = source_centers - source_mean, target_centers - target_mean
    if (len(source_centers) < 3 or np.linalg.matrix_rank(source_centers) < 2
            or np.linalg.matrix_rank(target_centers) < 2):
        return None
    orientations = sum(pycolmap.Rigid3d(a[:3]).rotation.matrix() @ pycolmap.Rigid3d(b[:3]).rotation.matrix().T
                       for a, b in zip(target, source)) / len(source_centers)
    spread = np.sqrt(np.mean(np.sum(source_centers**2, axis=1)) * np.mean(np.sum(target_centers**2, axis=1)))
    u, _, vt = np.linalg.svd(target_centers.T @ source_centers / len(source_centers) / spread + orientations)
    signs = np.ones(3)
    signs[-1] = np.linalg.det(u @ vt)
    rotation = (u * signs) @ vt
    scale = float(np.sum(target_centers * (source_centers @ rotation.T)) / np.sum(source_centers**2))
    if not np.isfinite(scale) or scale <= 0:
        return None
    return scale, rotation, target_mean - scale * rotation @ source_mean


def aligned_errors(target, source, similarity):
    """Position (target units) and rotation (degrees) errors of the source poses after the similarity."""
    scale, rotation, translation = similarity
    position = np.linalg.norm(scale * (source[:, :3, 3] @ rotation.T) + translation - target[:, :3, 3], axis=1)
    relative = np.einsum("nji,jk,nkl->nil", target[:, :3, :3], rotation, source[:, :3, :3])
    cosine = np.clip((np.trace(relative, axis1=1, axis2=2) - 1) / 2, -1, 1)
    return position, np.rad2deg(np.arccos(cosine))


def align_cameras(source, target):
    """Similarity (scale, rotation, translation) from source to target camera poses of the same images,
    by RANSAC over samples of three cameras, and its inlier fraction; None with fewer than three inliers."""
    centers = target[:, :3, 3]
    spread = float(np.median(np.linalg.norm(centers - np.median(centers, axis=0), axis=1)))
    if len(source) < MIN_SHARED_CAMERAS or spread <= 1e-12:
        return None

    def inliers_of(similarity):
        position, rotation = aligned_errors(target, source, similarity)
        return (position <= MAX_CENTER_ERROR * spread) & (rotation <= MAX_ROTATION_ERROR)

    if math.comb(len(source), 3) <= NUM_TRIALS:
        samples = [list(sample) for sample in combinations(range(len(source)), 3)]
    else:
        rng = np.random.default_rng(0)
        samples = [rng.choice(len(source), 3, replace=False) for _ in range(NUM_TRIALS)]
    best = np.zeros(len(source), dtype=bool)
    for sample in [np.arange(len(source)), *samples]:
        similarity = fit_similarity(target[sample], source[sample])
        if similarity is not None and (inliers := inliers_of(similarity)).sum() > best.sum():
            best = inliers
    for _ in range(3):  # Refit on the inliers while their number grows.
        similarity = fit_similarity(target[best], source[best]) if best.sum() >= MIN_SHARED_CAMERAS else None
        if similarity is None or (inliers := inliers_of(similarity)).sum() <= best.sum():
            break
        best = inliers
    similarity = fit_similarity(target[best], source[best]) if best.sum() >= MIN_SHARED_CAMERAS else None
    return None if similarity is None else (similarity, float(best.mean()))


def linked_to(count, child, parent, reference):
    """Mask of the chunks that the links connect to the reference chunk."""
    graph = coo_matrix((np.ones(len(child)), (child, parent)), shape=(count, count))
    labels = connected_components(graph, directed=False)[1]
    return labels == labels[reference]


def solve_links(child, parent, weights, coefficients, targets, placed, reference, reference_value):
    """Least-squares values X_k (width x columns) per chunk from weighted link equations
    X_child - M X_parent = B, with the reference chunk fixed. Only the placed chunks are solved."""
    width, columns = reference_value.shape
    count, rows = len(placed), np.arange(len(child))
    row = width * rows[:, None, None] + np.arange(width)[None, :, None] + np.zeros((1, 1, width), dtype=int)
    column = np.arange(width)[None, None, :] + np.zeros((1, width, 1), dtype=int)
    entries = np.concatenate([weights[:, None, None] * np.eye(width)[None], -weights[:, None, None] * coefficients])
    indices = np.concatenate([width * child[:, None, None] + column, width * parent[:, None, None] + column])
    system = csr_matrix((entries.ravel(), (np.concatenate([row, row]).ravel(), indices.ravel())),
                        shape=(width * len(child), width * count))
    free = np.flatnonzero(placed & (np.arange(count) != reference))
    free_columns = (width * free[:, None] + np.arange(width)).ravel()
    reference_columns = width * reference + np.arange(width)
    values = np.broadcast_to(reference_value, (count, width, columns)).copy()
    if len(free):
        right = (weights[:, None, None] * targets).reshape(-1, columns) - system[:, reference_columns] @ reference_value
        unknowns = system[:, free_columns]
        solution = spsolve((unknowns.T @ unknowns).tocsc(), unknowns.T @ right)
        values[free] = np.asarray(solution).reshape(len(free), width, columns)
    return values


def average_similarities(links, weights, spreads, reference):
    """One similarity per chunk from the links (child, parent, similarity from child to parent frame).

    Rotations, then scales, then translations are solved by reweighted least squares with the Cauchy
    loss. After each solve, links with a large residual are dropped, unless a chunk would lose its
    connection to the reference. Returns {chunk: similarity} for the connected chunks and the kept links.
    """
    count = len(spreads)
    child, parent = (np.array([link[k] for link in links], dtype=int) for k in range(2))
    link_scales = np.array([link[2][0] for link in links])
    link_rotations = np.stack([link[2][1] for link in links])
    link_translations = np.stack([link[2][2] for link in links])
    prior = np.sqrt(np.clip(weights, 1e-6, None))
    keep = np.ones(len(links), dtype=bool)

    def drop_outliers(residual):
        """Keep the links within the limit, and the best dropped link of every chunk that would be cut off."""
        connected = linked_to(count, child[keep], parent[keep], reference)
        spread = 1.4826 * np.median(np.abs(residual[keep] - np.median(residual[keep])))
        kept = keep & (residual <= MAX_RESIDUAL * max(1.0, spread))
        while True:
            still = linked_to(count, child[kept], parent[kept], reference)
            candidates = np.flatnonzero(keep & ~kept & (still[child] != still[parent]))
            if not (connected & ~still).any() or not len(candidates):
                return kept
            kept[candidates[np.argmin(residual[candidates])]] = True

    def solve(coefficients, targets, reference_value, residual_of, scale=None):
        """Reweighted solve over the kept links between placed chunks; returns values and link residuals."""
        placed = linked_to(count, child[keep], parent[keep], reference)
        use = np.flatnonzero(keep & placed[child] & placed[parent])
        scale = np.ones(len(links)) if scale is None else scale
        robust = np.ones(len(links))
        for _ in range(NUM_REWEIGHTINGS):
            values = solve_links(child[use], parent[use], (prior * robust / scale)[use], coefficients[use],
                                 targets[use], placed, reference, reference_value)
            residual = residual_of(values)
            robust = 1 / np.sqrt(1 + residual**2)
        return values, residual

    def rotation_residual(values):
        nonlocal rotations
        u, _, vt = np.linalg.svd(values.transpose(0, 2, 1))
        u[:, :, 2] *= np.sign(np.linalg.det(u @ vt))[:, None]
        rotations = u @ vt
        relative = (rotations[parent] @ link_rotations).transpose(0, 2, 1) @ rotations[child]
        cosine = np.clip((np.trace(relative, axis1=1, axis2=2) - 1) / 2, -1, 1)
        return np.rad2deg(np.arccos(cosine)) / ROTATION_SIGMA

    def scale_residual(values):
        nonlocal scales
        scales = np.exp(values[:, 0, 0])
        return np.abs(values[child, 0, 0] - values[parent, 0, 0] - np.log(link_scales)) / SCALE_SIGMA

    def translation_residual(values):
        nonlocal translations
        translations = values[:, :, 0]
        return np.linalg.norm(translations[child] - translations[parent] - offsets, axis=1) / units

    rotations = scales = translations = None
    for _ in range(2):  # X_k = R_k^T, with X_child = R_link^T X_parent.
        _, residual = solve(link_rotations.transpose(0, 2, 1), np.zeros((len(links), 3, 3)), np.eye(3),
                            rotation_residual)
        keep = drop_outliers(residual)
    for _ in range(2):  # log s_child - log s_parent = log s_link.
        _, residual = solve(np.ones((len(links), 1, 1)), np.log(link_scales).reshape(-1, 1, 1), np.zeros((1, 1)),
                            scale_residual)
        keep = drop_outliers(residual)
    for _ in range(2):  # t_child - t_parent = s_parent R_parent t_link, in units of the child chunk's size.
        offsets = scales[parent, None] * np.einsum("eij,ej->ei", rotations[parent], link_translations)
        units = np.maximum(scales[child] * spreads[child] * TRANSLATION_SIGMA, 1e-12)
        _, residual = solve(np.tile(np.eye(3), (len(links), 1, 1)), offsets[:, :, None], np.zeros((3, 1)),
                            translation_residual, units)
        keep = drop_outliers(residual)
    placed = np.flatnonzero(linked_to(count, child[keep], parent[keep], reference))
    return {int(k): (float(scales[k]), rotations[k], translations[k]) for k in placed}, keep


def refine_similarities(links, weights, spreads, similarities, reference):
    """Refine the chunk similarities together: for every link, the residual is the 7-vector
    Log(S_link^-1 S_parent^-1 S_child), in units of the sigmas, under the Cauchy loss."""
    free = np.array(sorted(k for k in similarities if k != reference), dtype=int)
    if not len(links) or not len(free):
        return similarities
    count = len(spreads)
    child, parent = (np.array([link[k] for link in links], dtype=int) for k in range(2))
    link_scales = np.array([link[2][0] for link in links])
    link_rotations = np.stack([link[2][1] for link in links])
    link_translations = np.stack([link[2][2] for link in links])
    prior = np.sqrt(np.clip(weights, 1e-6, None))
    scales, rotations, translations = np.ones(count), np.tile(np.eye(3), (count, 1, 1)), np.zeros((count, 3))
    for k, (scale, rotation, translation) in similarities.items():
        scales[k], rotations[k], translations[k] = scale, rotation, translation

    def update(x):
        delta = np.zeros((count, 7))
        delta[free] = x.reshape(-1, 7)
        return (scales * np.exp(delta[:, 0]), Rotation.from_rotvec(delta[:, 1:4]).as_matrix() @ rotations,
                translations + delta[:, 4:])

    def residuals(x):
        s, r, t = update(x)
        relative_rotation = r[parent].transpose(0, 2, 1) @ r[child]
        relative_translation = np.einsum("eji,ej->ei", r[parent], t[child] - t[parent]) / s[parent, None]
        rotation = Rotation.from_matrix(link_rotations.transpose(0, 2, 1) @ relative_rotation).as_rotvec()
        translation = np.einsum("eji,ej->ei", link_rotations, relative_translation - link_translations)
        return np.column_stack([rotation / np.deg2rad(ROTATION_SIGMA),
                                np.log(s[child] / s[parent] / link_scales) / SCALE_SIGMA,
                                translation / (link_scales * spreads[child] * TRANSLATION_SIGMA)[:, None]])

    def cost(x):
        return float(np.sum(prior**2 * np.log1p(np.sum(residuals(x)**2, axis=1))))

    slot = np.full(count, -1)
    slot[free] = np.arange(len(free))
    rows, columns = [], []
    for nodes in (child, parent):  # A link's residual depends on the 7 parameters of its two chunks.
        moving = np.flatnonzero(slot[nodes] >= 0)
        rows.append(np.repeat(7 * moving[:, None] + np.arange(7), 7, axis=1).ravel())
        columns.append(np.tile(7 * slot[nodes[moving], None] + np.arange(7), (1, 7)).ravel())
    sparsity = coo_matrix((np.ones(sum(map(len, rows))), (np.concatenate(rows), np.concatenate(columns))),
                          shape=(7 * len(links), 7 * len(free)))
    x = np.zeros(7 * len(free))
    best = cost(x)
    for _ in range(NUM_JOINT_REWEIGHTINGS):
        robust = prior / np.sqrt(1 + np.sum(residuals(x)**2, axis=1))
        result = least_squares(lambda x: (residuals(x) * robust[:, None]).ravel(), x, jac_sparsity=sparsity,
                               x_scale="jac", max_nfev=100)
        improvement = best - cost(result.x)
        if improvement <= 0:
            break
        x, best = result.x, best - improvement
        if improvement < 1e-4 * best:
            break
    s, r, t = update(x)
    return {k: (float(s[k]), r[k], t[k]) for k in similarities}


def merge_chunks(chunks, chunk_poses, count):
    """Place the chunk predictions in one frame.

    chunks: index arrays, earlier partitions first; chunk_poses: camera-to-world poses of each chunk in
    its own frame. Returns the poses (count, 4, 4) and the chunk every image takes its camera from: its
    chunk of the earliest partition that is linked to the reference chunk. Images of unlinked chunks get
    NaN poses.
    """
    membership = csr_matrix((np.ones(sum(map(len, chunks))), (np.repeat(np.arange(len(chunks)), list(map(len, chunks))),
                                                              np.concatenate(chunks))), shape=(len(chunks), count))
    shared = (membership @ membership.T).tocoo()
    links, weights = [], []
    for a, b, num_shared in zip(shared.row, shared.col, shared.data):
        if a < b and num_shared >= MIN_SHARED_CAMERAS:
            _, in_a, in_b = np.intersect1d(chunks[a], chunks[b], return_indices=True)
            link = align_cameras(chunk_poses[b][in_b], chunk_poses[a][in_a])
            if link is not None:
                links.append((int(b), int(a), link[0]))
                weights.append(link[1]**2)
    weights = np.array(weights)
    spreads = np.array([max(1e-12, np.median(np.linalg.norm(p[:, :3, 3] - np.median(p[:, :3, 3], axis=0), axis=1)))
                        for p in chunk_poses])
    # The reference is the largest chunk of the connected component with the most images.
    labels = connected_components(coo_matrix((np.ones(len(links)), ([link[0] for link in links],
                                                                    [link[1] for link in links])),
                                             shape=(len(chunks),) * 2), directed=False)[1]
    sizes = {label: len(np.unique(np.concatenate([chunks[k] for k in np.flatnonzero(labels == label)])))
             for label in np.unique(labels)}
    members = np.flatnonzero(labels == max(sizes, key=sizes.get))
    reference = int(members[np.argmax([len(chunks[k]) for k in members])])
    placed, keep = {reference: (1.0, np.eye(3), np.zeros(3))}, np.zeros(0, dtype=bool)
    if links:
        placed, keep = average_similarities(links, weights, spreads, reference)
        kept = [link for link, kept in zip(links, keep) if kept and link[0] in placed and link[1] in placed]
        kept_weights = np.array([w for w, link, k in zip(weights, links, keep)
                                 if k and link[0] in placed and link[1] in placed])
        placed = refine_similarities(kept, kept_weights, spreads, placed, reference)
    poses = np.full((count, 4, 4), np.nan)
    owner = np.zeros(count, dtype=int)
    for k in reversed(range(len(chunks))):  # Without a placed chunk, an image keeps the intrinsics of its first one.
        owner[chunks[k]] = k
    for k in sorted(placed, reverse=True):  # Earlier partitions overwrite later ones.
        scale, rotation, translation = placed[k]
        local = np.asarray(chunk_poses[k], dtype=np.float64)
        poses[chunks[k]] = np.eye(4)
        poses[chunks[k], :3, :3] = rotation @ local[:, :3, :3]
        poses[chunks[k], :3, 3] = scale * local[:, :3, 3] @ rotation.T + translation
        owner[chunks[k]] = k
    LOGGER.info("Placed %d of %d chunks with %d of %d links; %d of %d images without a camera", len(placed),
                len(chunks), int(keep.sum()), len(links), int(np.isnan(poses).any(axis=(1, 2)).sum()), count)
    return poses, owner
