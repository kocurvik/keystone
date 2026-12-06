"""A feed-forward model of the paper as the initialization of Keystone, from Python.

    python examples/feed_forward.py pi3x path/to/images path/to/output [--video]

The model is pi3x, dvlt, vggt_omega, vggt_mu, solv3r or solv3r_streaming; install its package first (see the
README). The same from the command line: keystone --images path/to/images --init pi3x --output path/to/output.
Any other model works the same way: give reconstruct a function that returns the Cameras of a list of images.
"""

import argparse
import logging

import keystone_sfm
from keystone_sfm.models import FEED_FORWARD_MODELS, predictor

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("model", choices=FEED_FORWARD_MODELS)
parser.add_argument("images")
parser.add_argument("output")
parser.add_argument("--video", action="store_true", help="The images are the frames of one video, in name order")
args = parser.parse_args()
logging.basicConfig(level="INFO")

# predict(image_paths) -> Cameras: the model's poses, and its intrinsics in original pixels with the principal
# point at the image center. reconstruct runs it in chunks of 60 images for larger scenes, matches the images
# with LoMa, and refines.
predict = predictor(args.model)
config = keystone_sfm.Config.from_dict({}, "video" if args.video else None)
result = keystone_sfm.reconstruct(args.images, predict, config, cache_dir=args.output)
result.write(f"{args.output}/sparse")
