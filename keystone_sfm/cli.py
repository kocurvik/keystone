"""keystone: refine the cameras of a set of images.

    keystone --images path/to/images --init path/to/sparse/0 --output out
    keystone --images path/to/images --init pi3x --output out --preset video
    keystone --print-config > my.yaml

--init is a COLMAP model of the images (from any method), a cameras .h5 file saved by keystone, a feed-forward
model of the paper (pi3x, dvlt, vggt_omega, vggt_mu, solv3r, solv3r_streaming), or file.py:function /
module:function naming a function that predicts the cameras of a list of image paths (see examples/). The
refined COLMAP model is written to <output>/sparse; the initial cameras and the matches are kept in <output> and
reused when the command runs again (delete them to recompute).
"""

import argparse
import logging
from pathlib import Path
import sys

import yaml

from keystone_sfm.options import Config, PRESETS, to_yaml


def parse_value(text):
    """A command-line value as YAML (numbers, booleans, null, lists)."""
    return yaml.safe_load(text)


def build_config(args):
    config = Config.load(args.config, args.preset) if args.config else Config.from_dict({}, args.preset)
    updates = {}
    for item in args.set or []:
        key, separator, value = item.partition("=")
        section, dot, name = key.partition(".")
        if not separator or not dot:
            raise SystemExit(f"--set expects section.key=value, got {item!r}")
        updates.setdefault(section, {})[name] = parse_value(value)
    shortcuts = dict(camera_model=("refinement", args.camera_model), camera_sharing=("refinement", args.camera_sharing),
                     backend=("refinement", args.backend), matcher=("matching", args.matcher),
                     layout=("chunking", args.layout))
    for key, (section, value) in shortcuts.items():
        if value is not None:
            updates.setdefault(section, {})[key] = parse_value(value) if key == "camera_sharing" else value
    return config.updated(updates)


def main(argv=None):
    """The keystone command."""
    parser = argparse.ArgumentParser(prog="keystone", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", type=Path, help="Folder with the images")
    parser.add_argument("--init", help="COLMAP model folder, cameras .h5 file, feed-forward model (pi3x, dvlt, "
                        "vggt_omega, vggt_mu, solv3r, solv3r_streaming), or file.py:function")
    parser.add_argument("--output", type=Path, help="Folder for the results")
    parser.add_argument("--config", type=Path, help="YAML, TOML or JSON file with options")
    parser.add_argument("--preset", choices=sorted(PRESETS), help="Options for a kind of input, under --config")
    parser.add_argument("--camera-model", help="COLMAP camera model to refine (default: that of the initial cameras)")
    parser.add_argument("--camera-sharing", help="image, size, single or exif")
    parser.add_argument("--fixed-intrinsics", action="store_true",
                        help="Keep the intrinsics of the COLMAP model in --init fixed")
    parser.add_argument("--backend", choices=["auto", "cpu", "gpu"],
                        help="Where the refinement rounds run (default auto: the GPU when CUDA is available)")
    parser.add_argument("--matcher", help="loma or vismatch:<name>")
    parser.add_argument("--layout", help="Chunk layout for more than chunk_size images: retrieval, sequence, sessions")
    parser.add_argument("--set", action="append", metavar="SECTION.KEY=VALUE",
                        help="Any option, e.g. --set refinement.num_rounds=3 (repeatable)")
    parser.add_argument("--text", action="store_true", help="Write the COLMAP model as text files")
    parser.add_argument("--print-config", action="store_true", help="Print the options (with --config, --preset "
                        "and the overrides applied) as YAML and exit")
    args = parser.parse_args(argv)
    config = build_config(args)
    if args.print_config:
        sys.stdout.write(to_yaml(config.to_dict()))
        return
    for name in ("images", "init", "output"):
        if getattr(args, name) is None:
            parser.error(f"--{name} is required")
    logging.basicConfig(level="INFO", format="%(asctime)s %(levelname)s %(message)s")

    from keystone_sfm.pipeline import reconstruct
    args.output.mkdir(parents=True, exist_ok=True)
    config.save(args.output / "config.yaml")
    result = reconstruct(args.images, args.init, config, cache_dir=args.output, fixed=args.fixed_intrinsics)
    result.write(args.output / "sparse", text=args.text)
    if not result.refined:
        logging.warning("The refinement left no 3D points: %s holds the initial cameras", args.output / "sparse")
    logging.info("%s: %s", result, args.output / "sparse")


if __name__ == "__main__":
    main()
