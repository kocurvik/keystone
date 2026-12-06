"""Initial cameras from any feed-forward model, predicted in overlapping chunks when a scene is too large for
one pass, and the image pairs to match.

    def predict(paths):                      # your model on a list of image paths
        ...
        return keystone_sfm.Cameras(paths, world_from_cam=poses, K=K)    # K in original image pixels
    cameras = keystone_sfm.predict_in_chunks(predict, image_paths, {"layout": "sequence", "chunk_size": 60})

keystone_sfm.models.predictor(name) gives such a function for the models of the paper (Pi3X, DVLT, VGGT-Omega,
VGGT-mu, Solv3R).
"""

import logging
from pathlib import Path

import numpy as np

from keystone_sfm.alignment import merge_chunks
from keystone_sfm.cameras import Cameras
from keystone_sfm.chunking import chunk_pairs, make_chunks
from keystone_sfm.matching import all_pairs, read_image_size
from keystone_sfm.options import ChunkingOptions, MatchingOptions, options as make_options


LOGGER = logging.getLogger(__name__)


def compute_descriptors(image_paths):
    """Unit-length MegaLoc global descriptors (N, D) of the images; their dot product is the similarity."""
    from keystone_sfm.models.megaloc import MegaLoc
    LOGGER.info("Computing MegaLoc descriptors of %d images", len(image_paths))
    return MegaLoc().describe(image_paths)


def scene_chunks(image_names, options, descriptors=None):
    """Chunks (index arrays) of a scene with more than chunk_size images, earlier partitions first; None if
    the scene fits in one pass. The retrieval and sessions layouts need global descriptors."""
    if len(image_names) <= options.chunk_size:
        return None
    if options.layout != "sequence" and descriptors is None:
        raise ValueError(f"The {options.layout} layout needs global descriptors of the images")
    return make_chunks(options.layout, image_names, options.chunk_size, descriptors)


def needs_descriptors(count, matching=None, chunking=None):
    """Whether select_pairs and predict_in_chunks need global descriptors for a scene of count images."""
    matching, chunking = make_options(MatchingOptions, matching), make_options(ChunkingOptions, chunking)
    return matching.pairs == "retrieval" or (count > chunking.chunk_size and matching.pairs == "auto")


def select_pairs(image_paths, matching=None, chunking=None, descriptors=None):
    """Image pairs (i < j) to match, by MatchingOptions.pairs:

    auto: all pairs up to chunk_size images; otherwise the pairs inside each feed-forward chunk (by the
        chunking layout) plus every image's retrieval_neighbors most similar images;
    exhaustive: all pairs; retrieval: every image with its retrieval_neighbors most similar images;
    sequence: every image with the next sequence_window images in name order.
    Global descriptors (MegaLoc) are computed when needed and not given.
    """
    matching, chunking = make_options(MatchingOptions, matching), make_options(ChunkingOptions, chunking)
    names = [str(path) for path in image_paths]
    count = len(names)
    if matching.pairs == "exhaustive" or (matching.pairs == "auto" and count <= chunking.chunk_size):
        return all_pairs(count)
    if matching.pairs == "sequence":
        order = np.argsort(names)
        return sorted({tuple(sorted((int(order[a]), int(order[b])))) for a in range(count)
                       for b in range(a + 1, min(count, a + 1 + matching.sequence_window))})
    if descriptors is None:
        descriptors = compute_descriptors(image_paths)
    if matching.pairs == "retrieval":
        return chunk_pairs([np.array([index]) for index in range(count)], descriptors, matching.retrieval_neighbors)
    chunks = make_chunks(chunking.layout, [Path(name).name for name in names], chunking.chunk_size, descriptors)
    return chunk_pairs(chunks, descriptors, matching.retrieval_neighbors)


def predict_in_chunks(predict, image_paths, options=None, image_names=None, descriptors=None):
    """Initial cameras of the images from any feed-forward model.

    predict: a function of a list of image paths that returns their Cameras, in the same order (any image
        names; the poses in the model's own frame).
    options: ChunkingOptions or a dict of them. Up to chunk_size images are predicted at once. More are
        predicted in overlapping chunks, placed in one frame by similarity transformations estimated from
        the cameras they share (layout: retrieval for unordered photos, sequence for a video with frames in
        name order, sessions for several videos with images named <session>_<timestamp>.<ext>).
    image_names: names of the returned cameras; default the file names.
    descriptors: MegaLoc descriptors for the retrieval and sessions layouts; computed when not given.
    """
    options = make_options(ChunkingOptions, options)
    image_paths = [Path(path) for path in image_paths]
    names = tuple(image_names) if image_names is not None else tuple(path.name for path in image_paths)
    if len(image_paths) <= options.chunk_size:
        return rename(predict(image_paths), names)
    if options.layout != "sequence" and descriptors is None:
        descriptors = compute_descriptors(image_paths)
    chunks = scene_chunks(names, options, descriptors)
    LOGGER.info("Predicting %d images in %d chunks", len(image_paths), len(chunks))
    predictions = []
    for number, chunk in enumerate(chunks):
        LOGGER.info("Chunk %d of %d (%d images)", number + 1, len(chunks), len(chunk))
        predictions.append(predict([image_paths[index] for index in chunk]))
        try:
            import torch
            torch.cuda.empty_cache()
        except ImportError:
            pass
    world_from_cam = [np.concatenate([p.world_from_cam, np.tile([[[0, 0, 0, 1.0]]], (len(p), 1, 1))], axis=1)
                      for p in predictions]
    poses, owner = merge_chunks(chunks, world_from_cam, len(image_paths))
    rows = [int(np.flatnonzero(chunks[k] == index)[0]) for index, k in enumerate(owner)]
    fixed = {p.fixed for p in predictions}
    if len(fixed) > 1:
        raise ValueError("predict returned fixed cameras for some chunks and free cameras for others")
    fixed = fixed.pop()
    if all(p.K is not None for p in predictions):
        K = np.stack([predictions[k].K[row] for k, row in zip(owner, rows)])
        return Cameras(names, world_from_cam=poses, K=K, fixed=fixed)
    sizes = [read_image_size(path) for path in image_paths]
    cameras = [predictions[k].colmap_cameras([sizes[index] for index in chunks[k]])[row]
               for index, (k, row) in enumerate(zip(owner, rows))]
    return Cameras(names, world_from_cam=poses, cameras=cameras, fixed=fixed)


def rename(cameras, names):
    if len(cameras) != len(names):
        raise ValueError(f"predict returned {len(cameras)} cameras for {len(names)} images")
    if cameras.K is not None:
        return Cameras(names, cam_from_world=cameras.cam_from_world, K=cameras.K, fixed=cameras.fixed)
    return Cameras(names, cam_from_world=cameras.cam_from_world, cameras=cameras.cameras, fixed=cameras.fixed)
