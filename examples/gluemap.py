"""GLUEMAP (https://github.com/colmap/gluemap) as the initialization of Keystone.

    Install GLUEMAP and its checkpoints (its README and INSTALL.md), then, from the GLUEMAP folder:
    python path/to/keystone/examples/gluemap.py path/to/images path/to/output

GLUEMAP fuses Pi3 predictions on local groups of images with global SfM (rotation averaging, global bundle
adjustment). Its own refinement (SIFT tracks) is skipped: Keystone refines the coarse model on LoMa matches.
"""

import logging
from pathlib import Path
import subprocess
import sys

import keystone_sfm

logging.basicConfig(level="INFO")
images, output = Path(sys.argv[1]), Path(sys.argv[2])

# 1. GLUEMAP up to global mapping; it writes the COLMAP model to output/gluemap/coarse.
subprocess.run(["gluemap-demo", "--config", "configs/example.yaml", "--images_path", str(images),
                "--write_path", str(output / "gluemap"), "--intrinsics_mode", "SHARED", "--coarse_only"],
               check=True)

# 2. Keystone: GLUEMAP's cameras as the initial cameras, refined on LoMa matches.
result = keystone_sfm.reconstruct(images, output / "gluemap" / "coarse", cache_dir=output)
result.write(output / "sparse")
