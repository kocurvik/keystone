"""COLMAP (https://colmap.github.io) as the initialization of Keystone.

    python examples/colmap.py path/to/images path/to/output

pycolmap (a dependency of Keystone) reconstructs the images with SIFT and incremental mapping; Keystone then
refines the largest reconstruction with LoMa matches. Any existing COLMAP model works the same way:
keystone_sfm.reconstruct(images, "path/to/sparse/0").
"""

import logging
from pathlib import Path
import sys

import pycolmap

import keystone_sfm

logging.basicConfig(level="INFO")
images, output = Path(sys.argv[1]), Path(sys.argv[2])
output.mkdir(parents=True, exist_ok=True)

# 1. COLMAP: SIFT features, exhaustive matching, incremental mapping. Image names are relative to the folder,
#    as in Keystone.
database = output / "colmap.db"
pycolmap.extract_features(database, images)
pycolmap.match_exhaustive(database)
models = pycolmap.incremental_mapping(database, images, output / "colmap")
model = max(models.values(), key=lambda model: model.num_reg_images())

# 2. Keystone: the COLMAP cameras (poses and intrinsics) as the initial cameras, refined on LoMa matches.
#    Images COLMAP did not register are left out.
result = keystone_sfm.reconstruct(images, model, cache_dir=output)
result.write(output / "sparse")
