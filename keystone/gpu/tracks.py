"""COLMAP's incremental triangulator and point filters (sfm/incremental_triangulator.cc,
sfm/observation_manager.cc), batched.

COLMAP visits keypoints and points one at a time; here every operation runs on all of them at once, and
conflicts (two candidate tracks wanting the same keypoint) are settled the way the sequential order would
mostly settle them:
- triangulation: a keypoint's candidate set (the keypoint and its untriangulated correspondences) is
  triangulated in a wave only if no lower keypoint id (COLMAP's image order) claims one of its members; the
  others wait for the next wave, and each keypoint is the reference once, as in TriangulateImage;
- continuation and track completion: a keypoint offered several points joins the one with the smallest error;
- merging: each point merges with at most one other point per wave, and waves repeat (COLMAP's recursion).
Every function returns the number of changed observations, as COLMAP's functions do.
"""

import logging
import math

import torch

from keystone.gpu.cameras import EPSILON
from keystone.gpu.state import expand_segments, segment_ptr
from keystone.gpu.triangulation import estimate_points

MAX_ANGLE_ERROR = math.radians(2.0)  # create_max_angle_error = continue_max_angle_error
RE_MAX_ANGLE_ERROR = math.radians(5.0)
RE_MIN_RATIO = 0.2
MAX_REPROJECTION_ERROR = 4.0  # Track completion, merging and filtering, pixels.
COMPLETE_MAX_TRANSITIVITY = 5
MIN_TRIANGULATION_ANGLE = math.radians(1.5)
MIN_RECURSIVE_TRACK_LENGTH = 3  # Create: outliers left over are triangulated again from this many.
LOGGER = logging.getLogger(__name__)
MAX_WAVES = 10000
EDGE_BUDGET = 2 ** 25  # Correspondences expanded at once.
MERGE_BUDGET = 2 ** 23  # Observations checked at once in merge_tracks.


def _first_per_key(keys, order_values):
    """Index of the smallest order value per distinct key (ties by position)."""
    order = torch.argsort(order_values, stable=True)
    keys_sorted = keys[order]
    order2 = torch.argsort(keys_sorted, stable=True)
    keys_sorted = keys_sorted[order2]
    first = torch.ones_like(keys_sorted, dtype=torch.bool)
    first[1:] = keys_sorted[1:] != keys_sorted[:-1]
    return order[order2[first]]


def _assign_best(state, keypoints, points, errors, max_error):
    """Each keypoint joins the candidate point with the smallest error, if within max_error."""
    ok = errors <= max_error
    if not bool(ok.any()):
        return 0
    keypoints, points, errors = keypoints[ok], points[ok], errors[ok]
    best = _first_per_key(keypoints, errors)
    state.point_of[keypoints[best]] = points[best]
    return len(best)


def _neighbors(state, sources, payload, keep):
    """Correspondences of the source keypoints, chunked: (source position, target keypoint) for which
    keep(source position, target) is true."""
    lengths = state.corr_ptr[sources + 1] - state.corr_ptr[sources]
    cumulative = torch.cumsum(lengths, 0)
    positions, targets = [], []
    start = 0
    while start < len(sources):
        limit = (cumulative[start - 1] if start else 0) + EDGE_BUDGET
        end = max(start + 1, int(torch.searchsorted(cumulative, limit, right=True)))
        rows = torch.arange(start, min(end, len(sources)), device=sources.device)
        position, edges = expand_segments(state.corr_ptr, sources[rows])
        position, target = rows[position], state.corr_target[edges]
        mask = keep(position, target)
        positions.append(position[mask])
        targets.append(target[mask])
        start = end
    if not positions:
        empty = torch.zeros(0, dtype=torch.long, device=sources.device)
        return empty, empty
    return torch.cat(positions), torch.cat(targets)


def create_points(state, set_ids, members, generator):
    """Triangulate candidate sets (COLMAP's Create): set_ids (n,) groups members (n,) keypoints.

    Sets are disjoint. RANSAC with the angular error; outliers left over are triangulated again while at
    least three remain. Returns the number of new observations.
    """
    if len(members) == 0:
        return 0
    order = torch.argsort(set_ids, stable=True)
    set_of = torch.unique_consecutive(set_ids[order], return_inverse=True)[1]
    return _triangulate_sets(state, members[order], set_of, generator)


def _triangulate_sets(state, keypoints, set_of, generator):
    """keypoints (M,) sorted by set (set_of: 0..S-1, non-decreasing)."""
    total = 0
    rays = state.rays()[0][keypoints]
    images = state.image_of[keypoints]
    projections, centers = state.projections(images), state.centers(images)
    num_sets = int(set_of[-1]) + 1 if len(set_of) else 0
    while num_sets:
        points, success, inliers = estimate_points(projections, rays, centers, set_of, num_sets,
                                                   MAX_ANGLE_ERROR, MIN_TRIANGULATION_ANGLE, generator)
        if bool(success.any()):
            ids = torch.full((num_sets,), -1, dtype=torch.long, device=state.device)
            ids[success] = state.add_points(points[success])
            state.point_of[keypoints[inliers]] = ids[set_of[inliers]]
            total += int(inliers.sum())
        remaining = ~inliers
        again = success & (torch.bincount(set_of[remaining], minlength=num_sets) >= MIN_RECURSIVE_TRACK_LENGTH)
        keep = remaining & again[set_of]
        if not bool(keep.any()):
            break
        keypoints, projections, centers, rays = keypoints[keep], projections[keep], centers[keep], rays[keep]
        set_of = torch.unique_consecutive(set_of[keep], return_inverse=True)[1]
        num_sets = int(set_of[-1]) + 1
    return total


def triangulate_images(state, images, generator):
    """COLMAP's TriangulateImage for the given images (bool (N,)): every keypoint is the reference once.

    The reference continues an existing point of its correspondences (angular error <= 2 degrees), and its
    untriangulated correspondences (plus itself) are triangulated into a new point.
    Returns the number of new observations.
    """
    usable = state.usable_images()
    references = (images & usable)[state.image_of]
    keep = references[state.corr_source] & usable[state.image_of[state.corr_target]]
    source, target = state.corr_source[keep], state.corr_target[keep]
    pending = torch.zeros(state.num_keypoints, dtype=torch.bool, device=state.device)
    pending[source] = True
    total = 0
    for wave in range(MAX_WAVES):
        # A reference only touches itself and its untriangulated correspondences (its set). It runs once no
        # lower pending reference has a member in common; sets only shrink, so this gives the same result as
        # COLMAP's sequential order.
        on = pending[source]
        source, target = source[on], target[on]
        if not len(source):
            break
        point_of = state.point_of
        edge = point_of[target] < 0
        own_ids = torch.nonzero(pending & (point_of < 0))[:, 0]
        set_ids = torch.cat((source[edge], own_ids))
        members = torch.cat((target[edge], own_ids))
        sizes = torch.bincount(set_ids, minlength=state.num_keypoints)
        pending &= (point_of < 0) | (sizes >= 2)  # Otherwise nothing to continue or create.
        if not bool(pending.any()):
            break
        valid = pending[set_ids]
        set_ids, members = set_ids[valid], members[valid]
        owner = torch.full((state.num_keypoints,), state.num_keypoints, dtype=torch.long, device=state.device)
        owner.scatter_reduce_(0, members, set_ids, reduce="amin")
        lost = torch.zeros(state.num_keypoints, dtype=torch.bool, device=state.device)
        lost[set_ids[owner[members] != set_ids]] = True
        winners = pending & ~lost
        pending &= ~winners
        # Continue: an untriangulated reference joins the best point among its correspondences.
        won = winners[source]
        target_point = point_of[target]
        cont = won & (point_of[source] < 0) & (target_point >= 0)
        if bool(cont.any()):
            k, p = source[cont], target_point[cont]
            total += _assign_best(state, k, p, state.angular_errors(k, state.xyz[p]), MAX_ANGLE_ERROR)
        # Create: the untriangulated members of reference + correspondences, if at least two.
        point_of = state.point_of
        edge = won & (point_of[target] < 0)
        own_ids = torch.nonzero(winners & (point_of < 0))[:, 0]
        set_ids = torch.cat((source[edge], own_ids))
        members = torch.cat((target[edge], own_ids))
        sizes = torch.bincount(set_ids, minlength=state.num_keypoints)
        valid = sizes[set_ids] >= 2
        total += create_points(state, set_ids[valid], members[valid], generator)
        if wave < 5 or wave % 50 == 0:
            LOGGER.debug("wave %d: %d winners, %d pending, %d sets", wave, int(winners.sum()), int(pending.sum()),
                         int(torch.unique(set_ids[valid]).numel()))
    LOGGER.debug("triangulate_images: %d waves, %d observations", wave + 1, total)
    return total


def retriangulate(state, generator):
    """COLMAP's Retriangulate: matches of under-reconstructed pairs (ratio of matches on one point < 0.2) are
    continued with 5 degrees or triangulated as two-view points with 2 degrees."""
    usable = state.usable_images()
    first, second = state.matches[:, 0], state.matches[:, 1]
    same = (state.point_of[first] >= 0) & (state.point_of[first] == state.point_of[second])
    num_pairs = len(state.pair_images)
    triangulated = torch.bincount(state.match_pair[same], minlength=num_pairs)
    total_matches = torch.bincount(state.match_pair, minlength=num_pairs)
    low = (triangulated < RE_MIN_RATIO * total_matches) & usable[state.pair_images[:, 0]] \
        & usable[state.pair_images[:, 1]]
    selected = torch.nonzero(low[state.match_pair])[:, 0]
    first, second = first[selected], second[selected]
    pending = torch.ones(len(selected), dtype=torch.bool, device=state.device)
    total = 0
    for _ in range(MAX_WAVES):
        if not bool(pending.any()):
            break
        pa, pb = state.point_of[first], state.point_of[second]
        pending &= ~((pa >= 0) & (pb >= 0))
        one = pending & ((pa >= 0) ^ (pb >= 0))
        if bool(one.any()):
            k = torch.where(pa[one] >= 0, second[one], first[one])
            p = torch.where(pa[one] >= 0, pa[one], pb[one])
            total += _assign_best(state, k, p, state.angular_errors(k, state.xyz[p]), RE_MAX_ANGLE_ERROR)
            pending &= ~one
        none = torch.nonzero(pending & (pa < 0) & (pb < 0))[:, 0]
        if not len(none):
            continue
        owner = torch.full((state.num_keypoints,), len(selected), dtype=torch.long, device=state.device)
        owner.scatter_reduce_(0, torch.cat((first[none], second[none])), torch.cat((none, none)), reduce="amin")
        win = none[(owner[first[none]] == none) & (owner[second[none]] == none)]
        pending[win] = False
        keypoints = torch.stack((first[win], second[win]), -1).reshape(-1)
        set_of = torch.arange(len(win), device=state.device).repeat_interleave(2)
        total += _triangulate_sets(state, keypoints, set_of, generator)
    return total


def complete_tracks(state):
    """COLMAP's CompleteAllTracks: breadth-first over correspondences (up to 5 steps), adding untriangulated
    keypoints of usable images that the point reprojects to within 4 pixels."""
    usable = state.usable_images()
    keypoints, points, _ = state.observations()
    max_sq = MAX_REPROJECTION_ERROR ** 2
    total = 0
    for _ in range(COMPLETE_MAX_TRANSITIVITY):
        if not len(keypoints):
            break
        point_of = state.point_of
        position, target = _neighbors(state, keypoints, points,
                                      lambda pos, t: usable[state.image_of[t]] & (point_of[t] < 0))
        if not len(target):
            break
        candidate_points = points[position]
        key = torch.unique(target * (len(state.xyz) + 1) + candidate_points)
        target, candidate_points = key // (len(state.xyz) + 1), key % (len(state.xyz) + 1)
        errors = state.squared_errors(target, state.xyz[candidate_points])
        ok = errors <= max_sq
        if not bool(ok.any()):
            break
        target, candidate_points, errors = target[ok], candidate_points[ok], errors[ok]
        best = _first_per_key(target, errors)
        keypoints, points = target[best], candidate_points[best]
        state.point_of[keypoints] = points
        total += len(best)
    return total


def merge_tracks(state):
    """COLMAP's MergeAllTracks: two points connected by a correspondence merge (track-length weighted
    position) if all observations of both reproject within 4 pixels to the merged position."""
    max_sq = MAX_REPROJECTION_ERROR ** 2
    device = state.device
    tried = torch.zeros(0, dtype=torch.long, device=device)
    chain = torch.zeros(len(state.xyz), dtype=torch.long, device=device)
    active = None
    for _ in range(MAX_WAVES):
        observed, observed_points, ptr = state.observations()
        keypoints, points = observed, observed_points
        if active is not None:  # Untried pairs involve a new point or a pair that waited.
            mask = torch.zeros(len(state.xyz), dtype=torch.bool, device=device)
            mask[active] = True
            keep = mask[points]
            keypoints, points = keypoints[keep], points[keep]
        point_of = state.point_of
        position, target = _neighbors(state, keypoints, points,
                                      lambda pos, t: (point_of[t] >= 0) & (point_of[t] != points[pos]))
        if not len(target):
            break
        a, b = points[position], point_of[target]
        key = torch.unique(torch.minimum(a, b) * 2 ** 32 + torch.maximum(a, b))
        key = key[~torch.isin(key, tried)]
        if not len(key):
            break
        a, b = key // 2 ** 32, key % 2 ** 32
        lengths = (ptr[1:] - ptr[:-1])
        la, lb = lengths[a].to(torch.float64), lengths[b].to(torch.float64)
        merged = (la[:, None] * state.xyz[a] + lb[:, None] * state.xyz[b]) / (la + lb)[:, None]
        bad = torch.zeros(len(key), dtype=torch.bool, device=device)
        for ends in (a, b):  # All observations of both points, in chunks of about MERGE_BUDGET observations.
            cumulative = torch.cumsum(lengths[ends], 0)
            start = 0
            while start < len(key):
                limit = (int(cumulative[start - 1]) if start else 0) + MERGE_BUDGET
                end = min(len(key), max(start + 1, int(torch.searchsorted(cumulative, limit, right=True))))
                rows = torch.arange(start, end, device=device)
                pair, element = expand_segments(ptr, ends[rows])
                errors = state.squared_errors(observed[element], merged[rows[pair]])
                bad[rows[pair[errors > max_sq]]] = True
                start = end
        ok = ~bad
        accepted = torch.nonzero(ok)[:, 0]
        # A matching: an accepted pair merges if it is the first accepted pair of both its points.
        first_of = torch.full((len(state.xyz),), len(key), dtype=torch.long, device=device)
        first_of.scatter_reduce_(0, torch.cat((a[accepted], b[accepted])), torch.cat((accepted, accepted)),
                                 reduce="amin")
        chosen = accepted[(first_of[a[accepted]] == accepted) & (first_of[b[accepted]] == accepted)]
        waiting = accepted[(first_of[a[accepted]] != accepted) | (first_of[b[accepted]] != accepted)]
        done = torch.ones(len(key), dtype=torch.bool, device=device)
        done[waiting] = False
        tried = torch.cat((tried, key[done]))
        if not len(chosen):
            break
        ids = state.add_points(merged[chosen])
        new_of = torch.full((len(state.xyz),), -1, dtype=torch.long, device=device)
        new_of[a[chosen]] = ids
        new_of[b[chosen]] = ids
        observed = state.point_of >= 0
        target_id = torch.full_like(state.point_of, -1)
        target_id[observed] = new_of[state.point_of[observed]]
        moved = target_id >= 0
        state.point_of[moved] = target_id[moved]
        state.alive[a[chosen]] = False
        state.alive[b[chosen]] = False
        chain = torch.cat((chain, (lengths[a[chosen]] + lengths[b[chosen]])))
        chain[a[chosen]] = 0
        chain[b[chosen]] = 0
        active = torch.cat((ids, a[waiting], b[waiting]))
    return int(chain[state.alive[:len(chain)]].sum()) if len(chain) else 0


def filter_points(state, max_error=MAX_REPROJECTION_ERROR, min_angle=MIN_TRIANGULATION_ANGLE):
    """COLMAP's FilterAllPoints3D: observations with a reprojection error above max_error are removed (the
    whole point if at most one observation would be left), then points whose largest triangulation angle is
    below min_angle. Returns the number of removed observations."""
    total = 0
    keypoints, points, ptr = state.observations()
    lengths = ptr[1:] - ptr[:-1]
    errors = state.squared_errors(keypoints, state.xyz[points])
    bad = errors > max_error * max_error
    num_bad = torch.bincount(points[bad], minlength=len(state.xyz))
    kill = state.alive & ((lengths < 2) | (num_bad >= lengths - 1))
    total += int(lengths[kill].sum())
    remove = bad & ~kill[points]
    total += int(remove.sum())
    state.point_of[keypoints[remove]] = -1
    state.kill_points(kill)

    keypoints, points, ptr = state.observations()
    lengths = ptr[1:] - ptr[:-1]
    angle = max_track_angle(state, keypoints, points, ptr)
    kill = state.alive & (angle < min_angle)
    total += int(lengths[kill].sum())
    state.kill_points(kill)
    return total


def max_track_angle(state, keypoints, points, ptr):
    """Largest triangulation angle per point over all pairs of its observations' projection centers."""
    lengths = ptr[1:] - ptr[:-1]
    angle = torch.zeros(len(state.xyz), dtype=torch.float64, device=state.device)
    centers = state.centers()[state.image_of[keypoints]]
    rank = torch.arange(len(keypoints), device=state.device) - ptr[points]
    length = 2
    max_length = int(lengths.max()) if len(lengths) else 0
    while length // 2 < max_length:
        rows = torch.nonzero((lengths <= length) & (lengths > length // 2))[:, 0] if length > 2 else \
            torch.nonzero((lengths >= 1) & (lengths <= 2))[:, 0]
        step = max(1, 2 ** 24 // (length * length))
        for start in range(0, len(rows), step):
            part = rows[start:start + step]
            row_of = torch.full((len(state.xyz),), -1, dtype=torch.long, device=state.device)
            row_of[part] = torch.arange(len(part), device=state.device)
            select = row_of[points] >= 0
            padded = torch.zeros(len(part), length, 3, dtype=torch.float64, device=state.device)
            mask = torch.zeros(len(part), length, dtype=torch.bool, device=state.device)
            padded[row_of[points[select]], rank[select]] = centers[select]
            mask[row_of[points[select]], rank[select]] = True
            directions = state.xyz[part][:, None] - padded
            directions = directions / directions.norm(dim=-1, keepdim=True).clamp_min(1e-300)
            cosine = torch.clamp(directions @ directions.transpose(1, 2), -1.0, 1.0)
            pair_angle = torch.arccos(cosine)
            pair_angle = torch.minimum(pair_angle, math.pi - pair_angle)
            pair_angle = torch.where(mask[:, :, None] & mask[:, None, :], pair_angle,
                                     torch.zeros_like(pair_angle))
            angle[part] = pair_angle.amax(dim=(1, 2))
        length *= 2
    return angle


def filter_negative_depth(state):
    """COLMAP's FilterObservationsWithNegativeDepth: observations behind their camera are removed; a point
    is removed when at most one observation would be left."""
    keypoints, points, ptr = state.observations()
    if not len(keypoints):
        return 0
    lengths = ptr[1:] - ptr[:-1]
    images = state.image_of[keypoints]
    depth = (state.rotation[images, 2] * state.xyz[points]).sum(-1) + state.translation[images, 2]
    bad = depth < EPSILON
    num_bad = torch.bincount(points[bad], minlength=len(state.xyz))
    kill = state.alive & (num_bad > 0) & (lengths - num_bad <= 1)
    state.point_of[keypoints[bad & ~kill[points]]] = -1
    state.kill_points(kill)
    return int(bad.sum())
