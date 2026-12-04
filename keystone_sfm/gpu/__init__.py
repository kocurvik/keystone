"""GPU backend of the refinement: camera models and bundle adjustment in torch."""

import torch


def release_cached_memory():
    """Return the memory PyTorch's allocator keeps cached to the GPU. Call it once before a GPU refinement: a
    matcher or a feed-forward model run before it in the same process can leave the cache holding nearly the
    whole GPU, and every bundle adjustment then runs at the memory limit (several times slower; under WSL the
    driver spills to system memory). Not per bundle adjustment: within a refinement the cache helps."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
