"""Keystone's refinement rounds on the GPU: the operations of the CPU backend (COLMAP's incremental
triangulator and iterative global refinement, see keystone_sfm.refinement.run_rounds), batched in torch.

The state is the 3D point of every keypoint (-1: none), the points, the poses and the cameras, all on the GPU;
the verified matches are a fixed list of edges between keypoints. Each round, like the CPU backend's:
1. triangulates the matches at the current cameras: continue (a free keypoint joins the point of one of its
   matches), then create (new points from a keypoint and its free matches), decided as COLMAP's order would;
2. completes and merges tracks, retriangulates image pairs with few triangulated matches;
3. runs bundle adjustment (keystone_sfm.gpu.bundle_adjustment), completes and merges tracks and filters points,
   until fewer than min_observation_change of the observations change (at most num_inner_iterations times).
The thresholds are the CPU backend's (RefinementOptions; COLMAP's defaults for retriangulation).

Differences from COLMAP (the CPU backend), all from batching:
- Order. COLMAP triangulates keypoint by keypoint (image by image), and every decision sees the ones before
  it. Here the keypoints (of all images, with options.batched_triangulation; else of one image after the
  other, the images in COLMAP's order) are decided in passes, each from the
  state before it, and the passes reproduce COLMAP's order: every continue and every create is a claim on
  keypoints with the place of its keypoint in COLMAP's order (a keypoint's continue just before its own
  create), a keypoint goes to the first claim, and a claim that loses a keypoint tries again in the next pass
  with what is left (up to CREATE_PASSES). So a keypoint that an earlier keypoint's create takes does not
  continue, and one whose match an earlier create took continues onto that point, as in COLMAP. Batching all
  images gives the same points as image by image (within 0.3 %) with a fifth of the kernel launches. The
  later steps (complete, merge, filter) decide for all keypoints or point pairs at once; conflicts there go to
  the smallest error (a keypoint that several points claim joins the closest one).
- Create. As COLMAP, per keypoint: a star of the keypoint and its untriangulated matches (one hop). COLMAP
  runs RANSAC on the star (all pairs of views as hypotheses up to 15 views, angular error) and then
  triangulates its inliers; it creates again from the rest while three or more remain. Here every pair of a
  star's members up to CREATE_HYPOTHESES (seeded random beyond, so stars of more than 15 differ) is
  triangulated as two views, the one with the most members within the angle error wins (scored in float32),
  and the point is refit to its inliers by least squares on the rays (twice, float64), not by COLMAP's
  estimator. Stars with three or more members left try again in the next pass.
- Continue. As COLMAP: the free keypoint joins the closest (angle error) point among its matches' points.
- Complete. As COLMAP: matches followed up to complete_max_transitivity hops from a track, through any
  keypoints, and the free ones within the reprojection error added; all tracks at once, a keypoint reached
  by several joins the closest.
- Merge. COLMAP merges linked points one pair at a time (the weighted mean of the two must reproject within
  the error for all their observations). Here all linked pairs are tested at once, and each pass merges the
  pairs that are each other's best (smallest largest error); passes repeat (up to MERGE_PASSES) until nothing
  merges, so chains merge pair by pair, every merge tested on its full track.
- Retriangulate. As COLMAP: in image pairs below re_min_ratio triangulated matches, continue within
  re_max_angle_error and create within the usual max_angle_error (COLMAP: a larger one makes points drift;
  with it, lounge lost 8 AUC@5 points to a few wrong two-view points tying images together). COLMAP goes
  match by match and creates from each pair; here the triangulation above runs on the pairs' keypoints,
  restricted to their matches, so create can use stars of several matches.
- Filter. As COLMAP: observations above the reprojection error or behind the camera, then points with fewer
  than two observations or a smaller triangulation angle than min_triangulation_angle (exact: the largest
  angle between two rays of the point).
- Bundle adjustment: keystone_sfm.gpu.bundle_adjustment (Levenberg-Marquardt as Ceres, soft-L1, COLMAP's gauge),
  not Ceres; it stops at the same relative cost decrease.
- Rays: COLMAP's undistortion (pycolmap cam_from_img, on the CPU) once per round, at the round's cameras.
- Not supported (Unsupported is raised before anything changes; the CPU backend runs instead): images without
  an initial pose, matches that form several connected groups of images, and cameras of different models.
"""

from copy import deepcopy
import logging
import math

import numpy as np
import pycolmap
import torch

from keystone_sfm.gpu import release_cached_memory
from keystone_sfm.gpu.bundle_adjustment import Problem, bundle_adjust, ordered_pairs, scatter, segment_index
from keystone_sfm.gpu.camera_models import MODELS, project

LOGGER = logging.getLogger(__name__)

CREATE_HYPOTHESES = 105  # Two-view hypotheses per star: all pairs up to 15 members, as COLMAP's RANSAC.
CREATE_PASSES = 10  # Passes of create: stars that lost an overlap, or have 3 members left, try again.
MERGE_PASSES = 10
RE_MAX_ANGLE_ERROR = 5.0  # COLMAP's retriangulation defaults.
RE_MIN_RATIO = 0.2
SEED = 0  # Of the random choice of create hypotheses.
STAGE_HOOK = None  # Debugging: called as STAGE_HOOK(step name, State) after every step of a round.


class Unsupported(Exception):
    """The scene needs the CPU backend."""


def best_per(group, score):
    """Mask of the entry with the smallest score in each group (ties: the first)."""
    order = torch.argsort(score, stable=True)
    order = order[torch.argsort(group[order], stable=True)]
    g = group[order]
    first = torch.ones_like(g, dtype=torch.bool)
    first[1:] = g[1:] != g[:-1]
    selected = torch.zeros(len(group), dtype=torch.bool, device=group.device)
    selected[order[first]] = True
    return selected


def segments(point, num_points):
    """Start and length of each point's entries, for entries sorted by point."""
    n = torch.bincount(point, minlength=num_points)
    return torch.cumsum(n, 0) - n, n


class State:
    """The scene on the GPU: keypoints, matches, cameras, poses, points and the point of every keypoint."""

    def __init__(self, reconstruction, graph, options, fixed, device):
        self.reconstruction, self.options, self.device = reconstruction, options, device
        self.image_ids = sorted(reconstruction.images)
        images = [reconstruction.images[i] for i in self.image_ids]
        if not all(image.has_pose for image in images):
            raise Unsupported("images without an initial pose")
        index = {image_id: n for n, image_id in enumerate(self.image_ids)}
        self.camera_ids = sorted({image.camera_id for image in images})
        models = {reconstruction.cameras[c].model.name for c in self.camera_ids}
        if len(models) > 1:
            raise Unsupported("cameras of different models")
        self.model = models.pop()
        if self.model not in MODELS:
            raise Unsupported(f"the camera model {self.model}")
        # Copies: the reconstruction stays as it is until write() (the CPU backend can still start from it).
        self.cameras = [deepcopy(reconstruction.cameras[c]) for c in self.camera_ids]
        camera_index = {c: n for n, c in enumerate(self.camera_ids)}

        f = lambda a, dtype=torch.float64: torch.as_tensor(np.asarray(a), dtype=dtype, device=device)
        keypoints = [np.asarray([p.xy for p in image.points2D], dtype=np.float64).reshape(-1, 2) for image in images]
        counts = np.array([len(k) for k in keypoints])
        self.offset = np.r_[0, np.cumsum(counts)]
        self.xy_host = np.concatenate(keypoints) if len(keypoints) else np.zeros((0, 2))
        self.image_host = np.repeat(np.arange(len(images)), counts)
        self.xy, self.kp_image = f(self.xy_host), f(self.image_host, torch.long)
        self.K = len(self.xy_host)

        a, b, pair = [], [], []
        for number, pair_id in enumerate(sorted(graph.image_pairs())):
            i, j = pycolmap.pair_id_to_image_pair(pair_id)
            m = np.asarray(graph.extract_two_view_geometry(i, j, True).inlier_matches, dtype=np.int64).reshape(-1, 2)
            a.append(self.offset[index[i]] + m[:, 0])
            b.append(self.offset[index[j]] + m[:, 1])
            pair.append(np.full(len(m), number))
        self.a, self.b = f(np.concatenate(a) if a else [], torch.long), f(np.concatenate(b) if b else [], torch.long)
        self.edge_pair = f(np.concatenate(pair) if pair else [], torch.long)
        self.num_pairs = len(pair)
        # Both directions of every match, sorted by source keypoint (for the neighbours of a keypoint).
        source, target = torch.cat([self.a, self.b]), torch.cat([self.b, self.a])
        order = torch.argsort(source, stable=True)
        self.neighbor = target[order]
        self.neighbor_edge = torch.arange(len(self.a), device=device).repeat(2)[order]  # Index into a, b.
        self.neighbor_start, self.neighbor_count = segments(source[order], self.K)

        poses = [image.cam_from_world().matrix() for image in images]
        self.R, self.t = f([p[:, :3] for p in poses]), f([p[:, 3] for p in poses])
        self.params = f([camera.params for camera in self.cameras])
        self.camera = f([camera_index[image.camera_id] for image in images], torch.long)
        first = self.cameras[0]
        refine = np.zeros(len(first.params), dtype=bool)
        if not fixed:
            refine[list(first.focal_length_idxs())] = options.refine_focal_length
            refine[list(first.principal_point_idxs())] = bool(options.refine_principal_point)
            refine[list(first.extra_params_idxs())] = options.refine_extra_params
        self.refine = torch.as_tensor(refine)
        self.point_of = torch.full((self.K,), -1, dtype=torch.long, device=device)
        self.X = torch.zeros(0, 3, dtype=torch.float64, device=device)
        self.generator = torch.Generator(device=device).manual_seed(SEED)

    # --- geometry -------------------------------------------------------------------------------------------

    @property
    def centers(self):
        return -(self.R.mT @ self.t[..., None])[..., 0]

    def update_rays(self):
        """Unit viewing rays in the world frame of every keypoint at the current cameras (COLMAP's
        undistortion), and whether it has one."""
        params = self.params.cpu().numpy()
        normalized = np.full((self.K, 2), np.nan)
        kp_camera = self.camera.cpu().numpy()[self.image_host]
        for c, camera in enumerate(self.cameras):
            camera.params = params[c]
            selected = kp_camera == c
            if selected.any():
                normalized[selected] = camera.cam_from_img(self.xy_host[selected])
        d = torch.as_tensor(np.c_[normalized, np.ones(self.K)], dtype=torch.float64, device=self.device)
        self.ray_ok = torch.isfinite(d).all(-1)
        d = torch.where(self.ray_ok[:, None], d, d.new_tensor([0.0, 0.0, 1.0]))
        self.ray = torch.nn.functional.normalize((self.R[self.kp_image].mT @ d[..., None])[..., 0], dim=-1)
        self.ray32, self.centers32 = self.ray.float(), self.centers.float()

    def angle_errors(self, kp, X):
        """Degrees between the rays of keypoints kp and the points X (inf without a ray)."""
        v = torch.nn.functional.normalize(X - self.centers[self.kp_image[kp]], dim=-1)
        cos = (v * self.ray[kp]).sum(-1).clamp(-1, 1)
        return torch.where(self.ray_ok[kp], torch.rad2deg(torch.acos(cos)), torch.inf)

    def within_angle(self, kp, X32, max_angle):
        """Whether the rays of keypoints kp are within max_angle degrees of the points X32 (float32): the
        cosine compared, in float32 (ample for the scoring of hypotheses)."""
        v = X32 - self.centers32[self.kp_image[kp]]
        dot = (v * self.ray32[kp]).sum(-1)
        return self.ray_ok[kp] & (dot > math.cos(math.radians(max_angle)) * v.norm(dim=-1))

    def reprojection_errors(self, kp, X):
        """Pixels between keypoints kp and the projections of X (inf behind the camera)."""
        image = self.kp_image[kp]
        p = (self.R[image] @ X[..., None])[..., 0] + self.t[image]
        xy, valid = project(self.model, self.params[self.camera[image]], p)
        return torch.where(valid, (xy - self.xy[kp]).norm(dim=-1), torch.inf)

    def observations(self):
        """Keypoints with a point, sorted by point, and their points."""
        kp = (self.point_of >= 0).nonzero().flatten()
        kp = kp[torch.argsort(self.point_of[kp], stable=True)]
        return kp, self.point_of[kp]

    def triangulation_angles(self, X, point, kp, min_angle):
        """Per point of X, the largest angle (degrees) between two of its rays, for observations kp of point
        (sorted by point). Exact where it decides: a lower bound (the largest angle to the ray farthest from
        the mean) for every point, the maximum over all pairs where the bound is below min_angle."""
        P = len(X)
        v = torch.nn.functional.normalize(X[point] - self.centers[self.kp_image[kp]], dim=-1)
        mean = torch.nn.functional.normalize(scatter(point, v, P), dim=-1)
        cos = (v * mean[point]).sum(-1)
        far = cos == X.new_full((P,), 2.0).scatter_reduce(0, point, cos, "amin")[point]
        far_v = torch.zeros_like(X).index_put_((point[far],), v[far])
        cos = (v * far_v[point]).sum(-1)
        angle = torch.rad2deg(torch.acos(X.new_ones(P).scatter_reduce(0, point, cos, "amin").clamp(-1, 1)))
        low = (angle < min_angle)[point]
        if low.any():
            sub_point = torch.unique(point[low], return_inverse=True)
            ids, inverse = sub_point
            start, length = segments(inverse, len(ids))
            total = int((length * (length - 1) // 2).sum())
            i, j = ordered_pairs(start, length, total)
            sub_v = v[low]
            cos = (sub_v[i] * sub_v[j]).sum(-1)
            exact = X.new_ones(len(ids)).scatter_reduce(0, inverse[i], cos, "amin")
            angle[ids] = torch.rad2deg(torch.acos(exact.clamp(-1, 1)))
        return angle

    # --- points ---------------------------------------------------------------------------------------------

    def compact(self):
        """Points with fewer than two observations removed (their keypoints freed), the rest renumbered.
        Returns the number of observations freed."""
        has = self.point_of >= 0
        ids = self.point_of[has]
        count = torch.bincount(ids, minlength=len(self.X))
        alive = count >= 2
        new = torch.cumsum(alive, 0) - 1
        self.point_of[has] = torch.where(alive[ids], new[ids], -1)
        self.X = self.X[alive]
        return int(count[~alive].sum())

    def add_points(self, X, point, kp):
        """New points X, with observations kp of point (indices into X)."""
        self.point_of[kp] = len(self.X) + point
        self.X = torch.cat([self.X, X])

    def matches_of(self, kp, edges=None):
        """The matches of keypoints kp: per match, the index into kp and the matched keypoint (only matches in
        the mask edges, if given)."""
        count = self.neighbor_count[kp]
        i, j = segment_index(count, int(count.sum()))
        slot = self.neighbor_start[kp[i]] + j
        other = self.neighbor[slot]
        if edges is not None:
            keep = edges[self.neighbor_edge[slot]]
            i, other = i[keep], other[keep]
        return i, other

    def continue_candidates(self, max_angle, sources, edges=None):
        """COLMAP's continue: for the free keypoints among sources, the closest (in angle) point among the
        points of their matches, within max_angle degrees. edges: a mask of the matches to use. Returns the
        keypoints and their points."""
        sources = sources[(self.point_of[sources] < 0) & self.ray_ok[sources]]
        i, other = self.matches_of(sources, edges)
        keep = self.point_of[other] >= 0
        P = max(len(self.X), 1)
        key = torch.unique(sources[i[keep]] * P + self.point_of[other[keep]])
        kp, point = key // P, key % P
        error = self.angle_errors(kp, self.X[point])
        accept = error < max_angle
        kp, point, error = kp[accept], point[accept], error[accept]
        chosen = best_per(kp, error)
        return kp[chosen], point[chosen]

    def triangulate(self, refs, max_angle, min_angle, continue_angle, edges=None):
        """COLMAP's triangulation (continue, then create) of the reference keypoints refs at once, decided as
        COLMAP's order (by keypoint id) would.

        Continue: a free reference joins the closest (angle error, within continue_angle) point among its
        matches' points. Create: a star is a reference and its untriangulated matches (and itself, if
        untriangulated). Every pair of a star's members is a two-view hypothesis (up to CREATE_HYPOTHESES, seeded
        random beyond); the one with the most members within max_angle wins and is refit to them. As COLMAP, a
        star creates again from its remaining members while at least three remain.

        Both are claims on keypoints, resolved by COLMAP's order: a star claims its inliers with its reference's
        place, a continue claims its keypoint just before that keypoint's own star (COLMAP continues a keypoint
        before creating from it). A keypoint goes to the first claim; a star that loses any inlier, or a
        continue that loses its keypoint, tries again in the next pass (up to CREATE_PASSES) with what is left.
        edges: a mask of the matches to use. Returns the observations added."""
        added = 0
        created = torch.zeros(len(refs), dtype=torch.bool, device=self.device)
        for index in range(CREATE_PASSES):
            ckp, cpoint = self.continue_candidates(continue_angle, refs, edges)
            i, other = self.matches_of(refs, edges)
            keep = (self.point_of[other] < 0) & self.ray_ok[other]
            i, other = i[keep], other[keep]
            free_ref = ((self.point_of[refs] < 0) & self.ray_ok[refs]).nonzero().flatten()
            star = torch.cat([free_ref, i])
            member = torch.cat([refs[free_ref], other])
            order = torch.argsort(star, stable=True)
            star, member = star[order], member[order]
            _, count = segments(star, len(refs))
            usable = (count >= torch.where(created, 3, 2))[star]
            star, member = star[usable], member[usable]
            if not len(star):
                self.point_of[ckp] = cpoint  # No stars: every continue stands.
                added += len(ckp)
                break
            ids, star = torch.unique_consecutive(star, return_inverse=True)  # ids: the stars' indices in refs.
            S = len(ids)
            start, count = segments(star, S)
            # Hypotheses: pairs of members of a star, at most CREATE_HYPOTHESES per star (seeded random).
            ha, hb = ordered_pairs(start, count, int((count * (count - 1) // 2).sum()))
            shuffle = torch.randperm(len(ha), generator=self.generator, device=self.device)
            shuffle = shuffle[torch.argsort(star[ha[shuffle]], stable=True)]
            first, _ = segments(star[ha[shuffle]], S)
            rank = torch.arange(len(shuffle), device=self.device) - first[star[ha[shuffle]]]
            chosen = torch.sort(shuffle[rank < CREATE_HYPOTHESES]).values
            ha, hb = ha[chosen], hb[chosen]
            X, ok = self.two_view_points(member[ha], member[hb], max_angle, min_angle)
            ha, X = ha[ok], X[ok]
            if not len(ha):
                self.point_of[ckp] = cpoint
                added += len(ckp)
                break
            h_star = star[ha]
            # Every hypothesis against every member of its star; the one with the most inliers per star.
            h, j = segment_index(count[h_star], int(count[h_star].sum()))
            inlier = self.within_angle(member[start[h_star[h]] + j], X.float()[h], max_angle)
            score = torch.bincount(h, weights=inlier.double(), minlength=len(ha))
            best = best_per(h_star, -score)
            X, winner = X[best], h_star[best]
            # Refit to the inliers by least squares on the rays, twice.
            slot = torch.full((S,), -1, dtype=torch.long, device=self.device)
            slot[winner] = torch.arange(len(winner), device=self.device)
            used = slot[star] >= 0
            kp, point = member[used], slot[star[used]]
            for _ in range(2):
                X, inlier = self.refit(X, kp, point, max_angle)
            kp, point = kp[inlier], point[inlier]
            n = torch.bincount(point, minlength=len(X))
            good = (n >= 2) & (self.triangulation_angles(X, point, kp, min_angle) >= min_angle)
            # Claims in COLMAP's order: keypoint r's continue (2 r) before its star (2 r + 1). A star is taken
            # when it gets all its inliers, a continue when it gets its keypoint.
            priority = 2 * refs[ids[winner]] + 1
            take = good[point]
            claim = torch.full((self.K,), 2 * self.K, dtype=torch.long, device=self.device)
            claim.scatter_reduce_(0, kp[take], priority[point[take]], "amin")
            claim.scatter_reduce_(0, ckp, 2 * ckp, "amin")
            lost = torch.zeros(len(X), dtype=torch.bool, device=self.device)
            lost[point[take & (claim[kp] != priority[point])]] = True
            joins = claim[ckp] == 2 * ckp
            if LOGGER.isEnabledFor(logging.DEBUG):
                LOGGER.debug("    pass %d: %d continues, %d taken; %d stars, %d with a point, %d of them lost a "
                             "keypoint", index, len(ckp), int(joins.sum()), S, int(good.sum()),
                             int((good & lost).sum()))
            self.point_of[ckp[joins]] = cpoint[joins]
            good &= ~lost
            renumber = torch.cumsum(good, 0) - 1
            keep = good[point]
            self.add_points(X[good], renumber[point[keep]], kp[keep])
            created[ids[winner[good]]] = True
            new = int(keep.sum()) + int(joins.sum())
            added += new
            if not new:
                break
        return added

    def triangulate_images(self, max_angle, min_angle):
        """COLMAP's triangulation of every image, in its order: continue, then create, for all images at once
        (options.batched_triangulation) or image by image (the keypoints of an image at once). Returns the
        observations added."""
        added = 0
        n = len(self.image_ids)
        step = max(n, 1) if self.options.batched_triangulation else 1
        for first in range(0, n, step):
            refs = torch.arange(int(self.offset[first]), int(self.offset[min(first + step, n)]), device=self.device)
            refs = refs[self.neighbor_count[refs] > 0]
            if len(refs):
                added += self.triangulate(refs, max_angle, min_angle, max_angle)
        return added

    def two_view_points(self, a, b, max_angle, min_angle):
        """Midpoints of the closest points of the rays of keypoints a and b, where both are in front, within
        max_angle of the point and at least min_angle apart."""
        Ca, Cb = self.centers[self.kp_image[a]], self.centers[self.kp_image[b]]
        da, db = self.ray[a], self.ray[b]
        w, c = Ca - Cb, (da * db).sum(-1)
        d, e = (da * w).sum(-1), (db * w).sum(-1)
        den = (1 - c * c).clamp_min(1e-12)
        s, t = (c * e - d) / den, (e - c * d) / den
        X = 0.5 * (Ca + s[:, None] * da + Cb + t[:, None] * db)
        va, vb = torch.nn.functional.normalize(X - Ca, dim=-1), torch.nn.functional.normalize(X - Cb, dim=-1)
        angle = torch.rad2deg(torch.acos((va * vb).sum(-1).clamp(-1, 1)))
        ok = (s > 0) & (t > 0) & (angle >= min_angle)
        ok &= (self.angle_errors(a, X) < max_angle) & (self.angle_errors(b, X) < max_angle)
        return X, ok

    def refit(self, X, kp, point, max_angle):
        """Points closest to the rays of their inliers (within max_angle of X; weighted by inverse squared
        distance), and the inliers at the new points."""
        inlier = self.angle_errors(kp, X[point]) < max_angle
        C, d = self.centers[self.kp_image[kp]], self.ray[kp]
        A = torch.eye(3, dtype=X.dtype, device=X.device) - d[:, :, None] * d[:, None, :]
        weight = inlier / (X[point] - C).square().sum(-1).clamp_min(1e-12)
        lhs = scatter(point, weight[:, None, None] * A, len(X)) + 1e-12 * torch.eye(3, dtype=X.dtype, device=X.device)
        rhs = scatter(point, weight[:, None] * (A @ C[..., None])[..., 0], len(X))
        new = torch.linalg.solve(lhs, rhs)
        new = torch.where(torch.isfinite(new).all(-1, keepdim=True), new, X)
        return new, self.angle_errors(kp, new[point]) < max_angle

    def complete_tracks(self, max_error, max_hops):
        """Free keypoints within max_hops matches of a track's observations (through any keypoints, as COLMAP)
        join it within max_error pixels; a keypoint reached by several tracks joins the closest. Returns the
        number of observations added."""
        kp, point = self.observations()
        visited = point * self.K + kp
        candidate_point, candidate_kp = [], []
        for _ in range(max_hops):
            count = self.neighbor_count[kp]
            total = int(count.sum())
            if not total:
                break
            i, j = segment_index(count, total)
            key = torch.unique(point[i] * self.K + self.neighbor[self.neighbor_start[kp[i]] + j])
            key = key[~torch.isin(key, visited)]
            if not len(key):
                break
            visited = torch.cat([visited, key])
            point, kp = key // self.K, key % self.K
            free = self.point_of[kp] < 0
            candidate_point.append(point[free])
            candidate_kp.append(kp[free])
        if not candidate_kp:
            return 0
        point, kp = torch.cat(candidate_point), torch.cat(candidate_kp)
        error = self.reprojection_errors(kp, self.X[point])
        accept = error < max_error
        point, kp, error = point[accept], kp[accept], error[accept]
        chosen = best_per(kp, error)
        self.point_of[kp[chosen]] = point[chosen]
        return int(chosen.sum())

    def merge_tracks(self, max_error):
        """Points linked by a match merge into the weighted mean of the two where it reprojects within
        max_error pixels for all their observations; pairs that are each other's best merge, pass by pass.
        Returns the number of observations of the merged points."""
        merged = 0
        for _ in range(MERGE_PASSES):
            pa, pb = self.point_of[self.a], self.point_of[self.b]
            linked = (pa >= 0) & (pb >= 0) & (pa != pb)
            if not linked.any():
                break
            P = len(self.X)
            key = torch.unique(torch.minimum(pa, pb)[linked] * P + torch.maximum(pa, pb)[linked])
            p, q = key // P, key % P
            kp, point = self.observations()
            start, length = segments(point, P)
            X = (length[p, None] * self.X[p] + length[q, None] * self.X[q]) / (length[p] + length[q])[:, None]
            n = length[p] + length[q]
            c, j = segment_index(n, int(n.sum()))
            in_p = j < length[p[c]]
            element = torch.where(in_p, start[p[c]] + j, start[q[c]] + j - length[p[c]])
            error = self.reprojection_errors(kp[element], X[c])
            worst = X.new_zeros(len(p)).scatter_reduce(0, c, error, "amax")
            accept = worst < max_error
            p, q, X, worst = p[accept], q[accept], X[accept], worst[accept]
            if not len(p):
                break
            # Pairs that are each other's best (smallest largest error).
            first, second = torch.cat([p, q]), torch.cat([q, p])
            best = best_per(first, torch.cat([worst, worst]))
            partner = torch.full((P,), -1, dtype=torch.long, device=self.device)
            partner[first[best]] = second[best]
            mutual = (partner[p] == q) & (partner[q] == p)
            p, q, X = p[mutual], q[mutual], X[mutual]
            relabel = torch.arange(P, device=self.device)
            relabel[q] = p
            has = self.point_of >= 0
            self.point_of[has] = relabel[self.point_of[has]]
            self.X[p] = X
            merged += int(torch.minimum(length[p], length[q]).sum())
            self.compact()
        return merged

    def filter_points(self, max_error, min_angle):
        """Observations above max_error pixels (or behind the camera) freed, then points with fewer than two
        observations or a triangulation angle below min_angle removed. Returns the observations removed."""
        kp, point = self.observations()
        bad = ~(self.reprojection_errors(kp, self.X[point]) < max_error)
        self.point_of[kp[bad]] = -1
        removed = int(bad.sum()) + self.compact()
        kp, point = self.observations()
        if len(kp):
            narrow = self.triangulation_angles(self.X, point, kp, min_angle) < min_angle
            drop = narrow[point]
            self.point_of[kp[drop]] = -1
            removed += int(drop.sum()) + self.compact()
        return removed

    def retriangulate(self, options):
        """Image pairs with fewer than RE_MIN_RATIO of their matches in one point: continue (within
        RE_MAX_ANGLE_ERROR) and create (within the usual max_angle_error: COLMAP keeps it, as a larger one makes
        points drift) restricted to their matches. Returns the observations added."""
        pa, pb = self.point_of[self.a], self.point_of[self.b]
        triangulated = torch.bincount(self.edge_pair, weights=((pa >= 0) & (pa == pb)).double(), minlength=self.num_pairs)
        total = torch.bincount(self.edge_pair, minlength=self.num_pairs)
        under = (triangulated < RE_MIN_RATIO * total)[self.edge_pair]
        refs = torch.unique(torch.cat([self.a[under], self.b[under]]))
        return self.triangulate(refs, options.max_angle_error, options.min_triangulation_angle, RE_MAX_ANGLE_ERROR,
                                under)

    def adjust(self):
        """Bundle adjustment of all poses, refined camera parameters and points."""
        kp, point = self.observations()
        problem = Problem(self.model, self.R, self.t, self.params, self.camera, self.X, point, self.kp_image[kp],
                          self.xy[kp])
        adjusted, _ = bundle_adjust(problem, refine_params=self.refine, loss_scale=1.0,
                                    max_iterations=self.options.ba_max_iterations,
                                    tolerance=self.options.ba_function_tolerance,
                                    dtype=getattr(torch, self.options.ba_precision))
        self.R, self.t, self.params, self.X = adjusted.R, adjusted.t, adjusted.params, adjusted.X

    def write(self):
        """The poses, cameras and points into the reconstruction (its earlier points removed)."""
        reconstruction = self.reconstruction
        for point_id in list(reconstruction.point3D_ids()):
            reconstruction.delete_point3D(point_id)
        params = self.params.cpu().numpy()
        for camera_id, value in zip(self.camera_ids, params):
            reconstruction.cameras[camera_id].params = value
        poses = torch.cat([self.R, self.t[..., None]], -1).cpu().numpy()
        for image_id, pose in zip(self.image_ids, poses):
            image = reconstruction.images[image_id]
            reconstruction.frames[image.frame_id].set_cam_from_world(image.camera_id, pycolmap.Rigid3d(pose))
        kp, point = self.observations()
        kp, point = kp.cpu().numpy(), point.cpu().numpy()
        image = self.image_host[kp]
        index = kp - self.offset[image]
        X = self.X.cpu().numpy()
        bounds = np.r_[0, np.cumsum(np.bincount(point, minlength=len(X)))]
        for p in range(len(X)):
            track = pycolmap.Track()
            for e in range(bounds[p], bounds[p + 1]):
                track.add_element(self.image_ids[image[e]], int(index[e]))
            reconstruction.add_point3D(X[p], track, np.zeros(3, dtype=np.uint8))

    def num_observations(self):
        return int((self.point_of >= 0).sum())


def run_rounds(reconstruction, graph, options, fixed=False, device=None):
    """Refine all cameras in place over options.num_rounds rounds on the GPU, as
    keystone_sfm.refinement.run_rounds (see the module docstring). Returns whether any 3D points remain.
    Raises Unsupported for scenes that need the CPU backend."""
    from keystone_sfm.refinement import connected_components
    if len(connected_components(graph)) > 1:
        raise Unsupported("matches that form several connected groups of images")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda":
        release_cached_memory()
    state = State(reconstruction, graph, options, fixed, device)
    max_error, min_angle = options.max_reprojection_error, options.min_triangulation_angle
    hops = pycolmap.IncrementalTriangulatorOptions().complete_max_transitivity

    def stage(name):
        LOGGER.debug("  %-28s %7d points, %7d observations", name, len(state.X), state.num_observations())
        if STAGE_HOOK is not None:
            STAGE_HOOK(name, state)

    for round_index in range(options.num_rounds):
        state.update_rays()
        state.triangulate_images(options.max_angle_error, min_angle)
        stage("triangulate images")
        if len(state.X):
            state.complete_tracks(max_error, hops)
            stage("complete")
            state.merge_tracks(max_error)
            stage("merge")
            state.retriangulate(options)
            stage("retriangulate")
            for _ in range(options.num_inner_iterations):
                num_observations = state.num_observations()
                state.adjust()
                changed = state.complete_tracks(max_error, hops)
                stage("BA, complete")
                changed += state.merge_tracks(max_error)
                stage("merge")
                changed += state.filter_points(max_error, min_angle)
                stage("filter")
                if num_observations == 0 or changed / num_observations < options.min_observation_change:
                    break
        LOGGER.info("Round %d/%d: %d points, %d observations", round_index + 1, options.num_rounds, len(state.X),
                    state.num_observations())
    state.write()
    return reconstruction.num_points3D() > 0
