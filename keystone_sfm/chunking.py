"""Chunks of a scene that is too large for one feed-forward pass, and the image pairs to match.

Every image is predicted in several chunks, which come from partitions of the images built so that the
chunks of one partition overlap several chunks of another (keystone_sfm/alignment.py places them in one frame):

- sequence: partition A cuts the frames into contiguous chunks, partition B shifts the cuts by half a chunk.
- retrieval (unordered images): A clusters the graph of visually similar images, B clusters it again with
  the links inside the chunks of A weakened, so that its chunks span several chunks of A.
- sessions (several recordings of one place): A and B cut every session like a sequence, and a third
  partition clusters the retrieval graph with the links inside a session weakened, to connect the sessions.
"""

import math
from pathlib import Path
import re

import numpy as np
from scipy.linalg import qr, svd
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import ArpackNoConvergence, eigsh


NUM_GRAPH_NEIGHBORS = 10  # Most similar images every image is linked to in the retrieval graph.
INSIDE_WEIGHT = 0.005  # Factor on links inside a chunk of an earlier partition (or inside a session).
MIN_CHUNK_SIZE = 4  # Smaller clusters join a neighboring cluster.


def sequence_chunks(count, chunk_size):
    """The chunks of partitions A and B for a sequence of count frames, as two lists of index arrays."""
    if count <= chunk_size:
        return [np.arange(count)], []
    first = np.array_split(np.arange(count), math.ceil(count / chunk_size))
    cuts = [0] + [int(chunk[len(chunk) // 2]) for chunk in first] + [count]
    return first, [np.arange(start, stop) for start, stop in zip(cuts[:-1], cuts[1:])]


def image_sessions(image_names):
    """Index arrays of the sessions, each in time order. Images are named <session>_<timestamp>.<ext>."""
    sessions = {}
    for index, name in enumerate(image_names):
        session, timestamp = re.fullmatch(r"(.+)_(\d+)", Path(name).stem).groups()
        sessions.setdefault(session, []).append((int(timestamp), index))
    return [np.array([index for _, index in sorted(frames)]) for _, frames in sorted(sessions.items())]


def retrieval_graph(descriptors):
    """Sparse symmetric graph linking every image to its most similar images, weighted by the similarity."""
    similarity = descriptors @ descriptors.T
    np.fill_diagonal(similarity, -np.inf)
    neighbors = np.argsort(-similarity, axis=1)[:, :NUM_GRAPH_NEIGHBORS]
    rows = np.repeat(np.arange(len(descriptors)), neighbors.shape[1])
    weights = np.clip(similarity[rows, neighbors.ravel()], 1e-6, None)
    graph = csr_matrix((weights, (rows, neighbors.ravel())), shape=similarity.shape)
    return graph.maximum(graph.T).tocsr()


def weaken_inside(graph, groups):
    """The graph with the links inside each group of images scaled by INSIDE_WEIGHT."""
    label = np.full(graph.shape[0], -1)
    for index, group in enumerate(groups):
        label[group] = index
    graph = graph.tocoo()
    inside = (label[graph.row] == label[graph.col]) & (label[graph.row] >= 0)
    weights = np.maximum(graph.data * np.where(inside, INSIDE_WEIGHT, 1.0), 1e-6)
    return csr_matrix((weights, (graph.row, graph.col)), shape=graph.shape)


def top_eigenvectors(matrix, count):
    """Eigenvalues and eigenvectors of the largest eigenvalues of a symmetric sparse matrix."""
    if matrix.shape[0] > 512:
        try:
            return eigsh(matrix, k=count, which="LA", v0=np.ones(matrix.shape[0]))
        except ArpackNoConvergence:
            pass
    values, vectors = np.linalg.eigh(matrix.toarray())
    return values[-count:], vectors[:, -count:]


def normalized(graph):
    degree = np.asarray(graph.sum(axis=1)).ravel() + 1e-12
    scale = diags(1 / np.sqrt(degree))
    return scale @ graph @ scale, degree


def spectral_chunks(graph, chunk_size):
    """Partition the images into clusters of at most chunk_size images that are well connected in the graph.

    Spectral clustering (normalized embedding, cluster assignment by pivoted QR), then clusters that are
    too large are halved at the median of their Fiedler vector, and very small ones join the cluster
    they are best connected to.
    """
    count = graph.shape[0]
    num_clusters = min(math.ceil(count / (0.8 * chunk_size)), max(1, count // MIN_CHUNK_SIZE))
    matrix, degree = normalized(graph)
    values, vectors = top_eigenvectors(matrix, num_clusters)
    embedding = vectors[:, np.argsort(-values)] / np.sqrt(degree)[:, None]
    embedding /= np.linalg.norm(embedding, axis=1, keepdims=True) + 1e-12
    pivots = qr(embedding.T, pivoting=True)[2][:num_clusters]
    u, _, vt = svd(embedding[pivots].T)
    labels = np.abs(embedding @ (u @ vt)).argmax(axis=1)
    chunks, pending = [], [np.flatnonzero(labels == label) for label in np.unique(labels)]
    while pending:
        indices = pending.pop()
        if len(indices) <= chunk_size:
            chunks.append(indices)
            continue
        matrix, degree = normalized(graph[indices][:, indices])
        values, vectors = top_eigenvectors(matrix, 2)
        order = np.lexsort((indices, vectors[:, np.argsort(values)[-2]] / np.sqrt(degree)))
        pending += [indices[order[:len(order) // 2]], indices[order[len(order) // 2:]]]
    chunks.sort(key=lambda chunk: (len(chunk), chunk[0]))
    isolated = []  # Small clusters without a connected cluster that has room.
    while len(chunks) > 1 and len(chunks[0]) < MIN_CHUNK_SIZE:
        small = chunks.pop(0)
        owner = np.full(count, -1)
        for index, chunk in enumerate(chunks):
            owner[chunk] = index
        links = graph[small]
        outside = owner[links.indices] >= 0
        weights = np.bincount(owner[links.indices][outside], weights=links.data[outside], minlength=len(chunks))
        weights[[len(chunk) + len(small) > chunk_size for chunk in chunks]] = 0
        if weights.max() <= 0:
            isolated.append(small)
            continue
        chunks[int(np.argmax(weights))] = np.r_[chunks[int(np.argmax(weights))], small]
        chunks.sort(key=lambda chunk: (len(chunk), chunk[0]))
    return sorted((np.sort(chunk) for chunk in chunks + isolated), key=lambda chunk: chunk[0])


def make_chunks(layout, image_names, chunk_size, descriptors=None):
    """The chunks of a scene as index arrays into image_names, earlier partitions first.

    layout: sequence, retrieval or sessions (see the module docstring). The retrieval and sessions
    layouts need a global descriptor per image (unit length).
    """
    count = len(image_names)
    if layout == "sequence":
        return sum(sequence_chunks(count, chunk_size), [])
    graph = retrieval_graph(descriptors)
    if layout == "retrieval":
        first = spectral_chunks(graph, chunk_size)
        return first + spectral_chunks(weaken_inside(graph, first), chunk_size)
    if layout == "sessions":
        sessions = image_sessions(image_names)
        first, second = [], []
        for session in sessions:
            if len(session) > 1:
                cuts = sequence_chunks(len(session), chunk_size)
                first += [session[chunk] for chunk in cuts[0]]
                second += [session[chunk] for chunk in cuts[1]]
        return first + second + spectral_chunks(weaken_inside(graph, sessions), chunk_size)
    raise ValueError(f"Unknown chunk layout {layout!r}; choose from sequence, retrieval, sessions")


def chunk_pairs(chunks, descriptors, num_neighbors):
    """Image pairs (i < j) to match: all pairs inside a chunk, plus every image's most similar images
    (by global descriptor) among those it shares no chunk with."""
    count = len(descriptors)
    together = np.zeros((count, count), dtype=bool)
    for chunk in chunks:
        together[np.ix_(chunk, chunk)] = True
    np.fill_diagonal(together, True)
    similarity = np.where(together, -np.inf, descriptors @ descriptors.T)
    neighbors = np.argsort(-similarity, axis=1)[:, :num_neighbors]
    retrieved = np.zeros_like(together)
    np.put_along_axis(retrieved, neighbors, np.isfinite(np.take_along_axis(similarity, neighbors, axis=1)), axis=1)
    return [(int(i), int(j)) for i, j in np.argwhere(np.triu(together | retrieved | retrieved.T, 1))]
