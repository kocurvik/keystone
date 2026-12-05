"""Keystone refinement on the GPU: the COLMAP backend of keystone.refinement ported to batched PyTorch.

Same verification (PoseLib, keystone.refinement.verify_matches), same rounds, and the same track handling as
COLMAP's incremental triangulator and IterativeGlobalRefinement (COLMAP 4.2.1): triangulation with
continuation of existing points, track completion and merging, re-triangulation of under-reconstructed pairs,
outlier filtering, and bundle adjustment with the soft-L1 loss. COLMAP handles points one at a time; here they
are handled in batches, so results are close to the CPU backend but not identical. Geometry is float64.
"""
