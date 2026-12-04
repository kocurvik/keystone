"""Options of the refinement, the matching and the chunking, from Python, a dict or a YAML / TOML / JSON file.

    config = keystone_sfm.Config.load("my.yaml")                        # or .toml / .json
    config = keystone_sfm.Config.from_dict({"refinement": {"camera_model": "OPENCV"}}, preset="video")
    keystone_sfm.refine(cameras, matches, config.refinement)
    keystone_sfm.refine(cameras, matches, {"camera_model": "OPENCV"})  # a dict of RefinementOptions

Unknown keys are errors (with the closest valid name), and values are converted to the type of the field.
"""

from dataclasses import asdict, dataclass, field, fields
import difflib
import json
from pathlib import Path
import types
import typing


CAMERA_SHARING = ("image", "size", "single", "exif")
VERIFICATION = ("auto", "fundamental", "relative_pose")
BACKENDS = ("auto", "cpu", "gpu")
PRECISIONS = ("float64", "float32")
LAYOUTS = ("retrieval", "sequence", "sessions")
PAIRS = ("auto", "exhaustive", "retrieval", "sequence")


@dataclass
class RefinementOptions:
    """Options of keystone_sfm.refine()."""

    # Cameras.
    camera_model: str | None = None  # A COLMAP model (keystone_sfm.CAMERA_MODELS); None keeps the input model.
    # Which images share a camera: "image" (one camera per image), "size" (one per image size), "single" (one
    # for all images), "exif" (one per camera make, model, focal length and image size), a list with a camera
    # id per image, or a list of groups (lists of image names or indices; other images get their own camera).
    camera_sharing: typing.Any = "image"
    refine_focal_length: bool = True  # Of the cameras that are not fixed.
    refine_principal_point: bool | None = None  # None: refined for shared cameras, fixed for one per image.
    refine_extra_params: bool = True  # The distortion parameters of the camera model.
    # Rounds of triangulation and bundle adjustment.
    # Where they run: "gpu" (torch on CUDA), "cpu" (COLMAP and Ceres), or "auto" (the GPU when CUDA is
    # available). Scenes the GPU backend does not support (images without an initial pose, several groups of
    # images with no matches between them, cameras of different models) and a GPU out of memory fall back to
    # the CPU.
    backend: str = "auto"
    # GPU backend: triangulate all images in one step (nearly the same points as image by image, as COLMAP,
    # several times faster), or image by image (False).
    batched_triangulation: bool = True
    num_rounds: int = 5
    num_inner_iterations: int = 5  # Iterations of the inner loop of a round.
    min_observation_change: float = 0.001  # The inner loop stops below this fraction of changed observations.
    ba_max_iterations: int = 100
    # Bundle adjustment stops when an iteration lowers the cost by less than this fraction. Looser (1e-4,
    # 1e-3) is several times faster: the iterations it saves barely change the cost.
    ba_function_tolerance: float = 1e-6
    # GPU backend: precision of the linear system bundle adjustment solves, "float64" or "float32" (faster per
    # iteration; the variables and the cost stay float64). The CPU backend (Ceres) is always float64.
    ba_precision: str = "float64"
    # Verification of the matches (two-view RANSAC): "fundamental" (a fundamental matrix), "relative_pose" (an
    # essential matrix with the initial cameras, whether or not they are refined; for calibrated initial
    # cameras), or "auto" (relative_pose for fixed cameras, else fundamental).
    verification: str = "auto"
    verification_max_error: float = 4.0  # Pixels.
    min_num_inliers: int = 15  # Verified matches of a pair.
    planar_inlier_ratio: float = 0.9  # Homography over epipolar inliers, from which a pair counts as planar.
    # Triangulation and filtering.
    max_angle_error: float = 2.0  # Degrees, between a viewing ray and its triangulated point.
    max_reprojection_error: float = 4.0  # Pixels, for track completion, merging and filtering.
    min_triangulation_angle: float = 1.5  # Degrees.
    num_threads: int | None = None  # For the verification; None: all available cores.

    def __post_init__(self):
        sharing = self.camera_sharing
        if isinstance(sharing, str) and sharing not in CAMERA_SHARING:
            raise ValueError(f"camera_sharing must be one of {', '.join(CAMERA_SHARING)}, or a list; got {sharing!r}")
        if not isinstance(sharing, (str, list, tuple)):
            raise ValueError("camera_sharing must be a string or a list")
        if self.verification not in VERIFICATION:
            raise ValueError(f"verification must be one of {', '.join(VERIFICATION)}; got {self.verification!r}")
        if self.ba_precision not in PRECISIONS:
            raise ValueError(f"ba_precision must be one of {', '.join(PRECISIONS)}; got {self.ba_precision!r}")
        if self.backend not in BACKENDS:
            raise ValueError(f"backend must be one of {', '.join(BACKENDS)}; got {self.backend!r}")
        if self.camera_model is not None:
            from keystone_sfm.camera_models import check_camera_model
            check_camera_model(self.camera_model)


@dataclass
class MatchingOptions:
    """Options of keystone_sfm.match_images() and of the pairs to match."""

    matcher: str = "loma"  # "loma", or "vismatch:<name>" for a matcher of vismatch (pip install vismatch).
    num_keypoints: int = 4096
    resize: int | None = None  # vismatch: long side of the images given to the matcher; None: original size.
    merge_radius: float = 1.0  # vismatch: pixels within which matched keypoints of an image are merged.
    # Pairs: "auto" (all pairs up to chunk_size images, else the pairs inside each chunk plus retrieval
    # neighbors), "exhaustive", "retrieval" (retrieval neighbors only) or "sequence" (sequence_window
    # neighbors in name order).
    pairs: str = "auto"
    retrieval_neighbors: int = 20  # MegaLoc neighbors matched with every image.
    sequence_window: int = 10

    def __post_init__(self):
        if self.pairs not in PAIRS:
            raise ValueError(f"pairs must be one of {', '.join(PAIRS)}; got {self.pairs!r}")
        if self.matcher != "loma" and not self.matcher.startswith("vismatch:"):
            raise ValueError(f"matcher must be 'loma' or 'vismatch:<name>'; got {self.matcher!r}")


@dataclass
class ChunkingOptions:
    """How scenes too large for one feed-forward pass are split (keystone_sfm.predict_in_chunks)."""

    # retrieval (unordered photos), sequence (one video, frames in name order) or sessions (several videos,
    # images named <session>_<timestamp>.<ext>).
    layout: str = "retrieval"
    chunk_size: int = 60  # Images per feed-forward pass.

    def __post_init__(self):
        if self.layout not in LAYOUTS:
            raise ValueError(f"layout must be one of {', '.join(LAYOUTS)}; got {self.layout!r}")


@dataclass
class Config:
    refinement: RefinementOptions = field(default_factory=RefinementOptions)
    matching: MatchingOptions = field(default_factory=MatchingOptions)
    chunking: ChunkingOptions = field(default_factory=ChunkingOptions)

    @classmethod
    def from_dict(cls, values=None, preset=None):
        """A config from a nested dict, on top of a preset (see PRESETS)."""
        merged = merge(PRESETS[check_preset(preset)] if preset else {}, values or {})
        check_keys(merged, [f.name for f in fields(cls)], "config")
        return cls(**{name: from_dict(section, merged.get(name, {}), name) for name, section in SECTIONS.items()})

    @classmethod
    def load(cls, path, preset=None):
        """A config from a YAML, TOML or JSON file."""
        return cls.from_dict(read_file(path), preset)

    def to_dict(self):
        return asdict(self)

    def save(self, path):
        """Write the config as YAML, TOML or JSON (by the extension)."""
        write_file(path, self.to_dict())

    def updated(self, values):
        """A copy with the values of a nested dict changed."""
        return Config.from_dict(merge(self.to_dict(), values))


SECTIONS = dict(refinement=RefinementOptions, matching=MatchingOptions, chunking=ChunkingOptions)

PRESETS = {
    "photos": {},
    # One video: frames in name order, one camera, principal point fixed (poorly constrained when the camera
    # mostly moves forward).
    "video": dict(refinement=dict(camera_sharing="size", refine_principal_point=False),
                  chunking=dict(layout="sequence")),
}


def check_preset(name):
    if name not in PRESETS:
        raise ValueError(f"Unknown preset {name!r}; choose from {', '.join(PRESETS)}")
    return name


def check_keys(values, valid, where):
    if not isinstance(values, dict):
        raise ValueError(f"{where} must be a dict, got {type(values).__name__}")
    for key in values:
        if key not in valid:
            close = difflib.get_close_matches(key, valid, n=1)
            hint = f"; did you mean {close[0]!r}?" if close else f"; valid keys: {', '.join(valid)}"
            raise ValueError(f"Unknown key {key!r} in {where}{hint}")


def convert(value, kind, name):
    """The value as the type of a field (bool, int, float, str, their optional forms, or anything)."""
    options = typing.get_args(kind) if typing.get_origin(kind) in (typing.Union, types.UnionType) else (kind,)
    if value is None:
        if type(None) in options or kind is typing.Any:
            return None
        raise ValueError(f"{name} must not be null")
    for option in options:
        if option is typing.Any:
            return value
        if option is bool:
            if isinstance(value, bool):
                return value
            if isinstance(value, str) and value.lower() in {"true", "false"}:
                return value.lower() == "true"
        elif option is int and not isinstance(value, bool):
            if isinstance(value, int) or (isinstance(value, float) and value.is_integer()):
                return int(value)
            if isinstance(value, str):
                try:
                    return int(value)
                except ValueError:
                    pass
        elif option is float and not isinstance(value, bool):
            if isinstance(value, (int, float)):
                return float(value)
            if isinstance(value, str):  # PyYAML reads 1e-3 as a string.
                try:
                    return float(value)
                except ValueError:
                    pass
        elif option is str and isinstance(value, str):
            return value
    raise ValueError(f"{name}: cannot use {value!r} as {kind}")


def from_dict(cls, values, where):
    """Options of a dataclass from a dict, with unknown keys rejected and values converted."""
    if isinstance(values, cls):
        return values
    check_keys(values, [f.name for f in fields(cls)], where)
    hints = typing.get_type_hints(cls)
    return cls(**{key: convert(value, hints[key], f"{where}.{key}") for key, value in values.items()})


def options(cls, values=None, **overrides):
    """Options of cls from an instance, a dict or None, with keyword overrides."""
    if values is None:
        values = {}
    if isinstance(values, cls):
        values = asdict(values)
    return from_dict(cls, merge(values, overrides), cls.__name__)


def merge(base, update):
    """A nested dict with the values of update on top of base."""
    result = dict(base)
    for key, value in update.items():
        result[key] = merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else value
    return result


def read_file(path):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        import yaml
        values = yaml.safe_load(path.read_text(encoding="utf-8"))
    elif suffix == ".toml":
        import tomllib
        values = tomllib.loads(path.read_text(encoding="utf-8"))
    elif suffix == ".json":
        values = json.loads(path.read_text(encoding="utf-8"))
    else:
        raise ValueError(f"Unknown config format {suffix!r}: use .yaml, .yml, .toml or .json")
    return values or {}


def write_file(path, values):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        path.write_text(to_yaml(values), encoding="utf-8")
    elif suffix == ".toml":
        path.write_text(to_toml(values), encoding="utf-8")
    elif suffix == ".json":
        path.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")
    else:
        raise ValueError(f"Unknown config format {suffix!r}: use .yaml, .yml, .toml or .json")


def to_yaml(values):
    import yaml
    return yaml.safe_dump(values, sort_keys=False)


def to_toml(values):
    """TOML of a dict of sections with scalar or list values (None values are left out: TOML has no null)."""
    def scalar(value):
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, (int, float)):
            return repr(value)
        if isinstance(value, str):
            return json.dumps(value)
        if isinstance(value, (list, tuple)):
            return "[" + ", ".join(scalar(item) for item in value) + "]"
        raise ValueError(f"Cannot write {value!r} to TOML")

    lines = []
    for section, entries in values.items():
        lines.append(f"[{section}]")
        lines += [f"{key} = {scalar(value)}" for key, value in entries.items() if value is not None]
        lines.append("")
    return "\n".join(lines)
