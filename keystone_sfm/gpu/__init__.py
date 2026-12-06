"""Keystone's refinement on the GPU (backend "gpu" of keystone_sfm.refine): run_rounds of keystone_sfm.refinement
(COLMAP and Ceres) ported to batched PyTorch, float64 on CUDA.

The same rounds and the same track handling as COLMAP's incremental triangulator and IterativeGlobalRefinement:
triangulation with continuation of existing points, track completion and merging, re-triangulation of
under-reconstructed pairs, outlier filtering, bundle adjustment with the soft-L1 loss (Schur complement, dense
Cholesky up to a size set by the GPU memory, preconditioned conjugate gradients beyond), and the registration of
images without an initial pose. COLMAP handles points one at a time; here they are handled in batches, so the
results are close to the CPU backend but not identical. All camera models of COLMAP (keystone_sfm.CAMERA_MODELS).
"""

import torch


def release_cached_memory():
    """Return the memory PyTorch's allocator keeps cached to the GPU. Call it once before a GPU refinement: a
    matcher or a feed-forward model run before it in the same process can leave the cache holding nearly the
    whole GPU, and every bundle adjustment then runs at the memory limit. Not per bundle adjustment: within a
    refinement the cache helps."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
