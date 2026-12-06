"""The whole pipeline in one call: initial cameras, matching, refinement."""

import importlib
import importlib.util
import json
import logging
from pathlib import Path

import pycolmap

from keystone_sfm.cameras import Cameras
from keystone_sfm.matching import Matches, match_images
from keystone_sfm.options import Config
from keystone_sfm.prediction import compute_descriptors, needs_descriptors, predict_in_chunks, select_pairs
from keystone_sfm.refinement import refine


LOGGER = logging.getLogger(__name__)
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def list_images(images):
    """Image paths and names: all images in a folder and its subfolders (names relative to it, sorted), or
    a list of paths (names: the file names, which must be unique)."""
    if isinstance(images, (str, Path)):
        folder = Path(images)
        if not folder.is_dir():
            raise ValueError(f"{folder} is not a folder")
        paths = sorted(path for path in folder.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
        names = tuple(path.relative_to(folder).as_posix() for path in paths)
    else:
        paths = [Path(path) for path in images]
        names = tuple(path.name for path in paths)
        if len(set(names)) != len(names):
            raise ValueError("Image file names are not unique: pass a folder instead")
    if not paths:
        raise ValueError(f"No images in {images}")
    return paths, names


def load_function(spec):
    """A function from "module:function" or "path/to/file.py:function"."""
    target, _, name = spec.rpartition(":")
    if not target or not name:
        raise ValueError(f"Expected module:function or file.py:function, got {spec!r}")
    if target.endswith(".py"):
        loaded = importlib.util.spec_from_file_location(Path(target).stem, target)
        module = importlib.util.module_from_spec(loaded)
        loaded.loader.exec_module(module)
    else:
        module = importlib.import_module(target)
    return getattr(module, name)


def resolve_model(init):
    """The predict function of a feed-forward model given by name (keystone_sfm.models.FEED_FORWARD_MODELS),
    unless a file or folder of that name exists; other values unchanged."""
    from keystone_sfm.models import FEED_FORWARD_MODELS, predictor
    if isinstance(init, str) and init in FEED_FORWARD_MODELS and not Path(init).exists():
        return predictor(init)
    return init


def initial_cameras(init, paths, names, config, descriptors, fixed=False):
    """Cameras from Cameras, a COLMAP model (path or pycolmap.Reconstruction), a cameras file (.h5), a
    function of image paths, or a "module:function" / "file.py:function" string naming one."""
    init = resolve_model(init)
    if isinstance(init, Cameras):
        return init
    if isinstance(init, pycolmap.Reconstruction):
        return Cameras.from_colmap(init, names, fixed=fixed)
    if isinstance(init, (str, Path)):
        path = Path(init)
        if path.is_dir():
            LOGGER.info("Reading the initial cameras from the COLMAP model %s", path)
            return Cameras.from_colmap(path, names, fixed=fixed)
        if path.suffix == ".h5" and path.is_file():
            return Cameras.load(path)
        if ":" in str(init):
            init = load_function(str(init))
        else:
            raise ValueError(f"{init} is not a COLMAP model folder, a cameras .h5 file or module:function")
    if callable(init):
        return predict_in_chunks(init, paths, config.chunking, names, descriptors)
    raise TypeError(f"Cannot make initial cameras from {type(init).__name__}")


def reconstruct(images, init, config=None, matches=None, matcher=None, cache_dir=None, fixed=False):
    """Refine the cameras of a set of images, end to end.

    images: a folder (all images in it and its subfolders) or a list of image paths.
    init: the initial cameras: Cameras, a COLMAP model (folder or pycolmap.Reconstruction), a cameras .h5
        file, or a function of a list of image paths returning their Cameras (any feed-forward model; run in
        chunks for large scenes, see predict_in_chunks), "file.py:function" naming one, or the name of a
        feed-forward model of the paper (pi3x, dvlt, vggt_omega, vggt_mu, solv3r, solv3r_streaming).
    config: a Config, a dict, or the path of a YAML / TOML / JSON file.
    matches: Matches to use instead of matching the images; matcher: a matcher instead of the configured one.
    cache_dir: keep the initial cameras and the matches there (cameras.h5, matches.h5) and reuse them.
    fixed: keep the intrinsics of a COLMAP model given as init fixed.
    Returns the refinement Result.
    """
    if config is None or isinstance(config, dict):
        config = Config.from_dict(config)
    elif isinstance(config, (str, Path)):
        config = Config.load(config)
    paths, names = list_images(images)
    init = resolve_model(init)
    cache_dir = Path(cache_dir) if cache_dir else None
    descriptors = None
    if needs_descriptors(len(paths), config.matching, config.chunking) or (
            len(paths) > config.chunking.chunk_size and config.chunking.layout != "sequence" and callable(init)):
        descriptors = compute_descriptors(paths)

    cameras = None
    if cache_dir and (cache_dir / "cameras.h5").is_file():
        cameras = Cameras.load(cache_dir / "cameras.h5")
        if set(cameras.image_names) != set(names):
            LOGGER.info("The saved cameras are of other images: predicting again")
            cameras = None
        else:
            LOGGER.info("Using the initial cameras in %s", cache_dir / "cameras.h5")
    if cameras is None:
        cameras = initial_cameras(init, paths, names, config, descriptors, fixed)
        if cache_dir:
            cameras.save(cache_dir / "cameras.h5")

    if matches is None and cache_dir and (cache_dir / "matches.h5").is_file():
        matches = Matches.load(cache_dir / "matches.h5")
        if matches.image_names != names:
            LOGGER.info("The saved matches are of other images: matching again")
            matches = None
        else:
            LOGGER.info("Using the matches in %s", cache_dir / "matches.h5")
    if matches is None:
        pairs = select_pairs(paths, config.matching, config.chunking, descriptors)
        matches = match_images(paths, pairs, matcher, names, config.matching)
        if cache_dir:
            matches.save(cache_dir / "matches.h5")

    LOGGER.info("Refining the cameras of %d images", len(names))
    result = refine(cameras, matches, config.refinement, images=paths if matches.image_names == names else None)
    if cache_dir:
        (cache_dir / "report.json").write_text(json.dumps(result.report, indent=2, default=str))
    return result
