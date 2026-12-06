"""Dataset configuration: one flat YAML file per dataset."""

from dataclasses import dataclass, fields
from pathlib import Path

import yaml


@dataclass
class Config:
    dataset: str
    root: Path  # Scenes: <root>/<scene>/images and <root>/<scene>/colmap_gt.
    output: Path  # Result files of all stages.
    scenes: list[str] | None = None
    camera_model: str = "PINHOLE"  # PINHOLE, SIMPLE_PINHOLE or RADIAL.
    shared_camera: bool = False  # One camera per scene (and image size) instead of one per image.
    refine_principal_point: bool | None = None  # Default: refined for a shared camera, fixed otherwise.
    # Scenes too large for one feed-forward pass (see keystone_sfm/chunking.py):
    chunk_layout: str | None = None  # sequence (video), sessions (several recordings) or retrieval (unordered).
    chunk_size: int = 60  # Images per feed-forward chunk.
    retrieval_neighbors: int = 20  # Retrieved images matched with every image, besides the pairs inside a chunk.
    auc_thresholds: tuple = (1, 3, 5)  # Relative pose error, degrees.
    absolute_thresholds: tuple | None = None  # (meters, degrees) pairs; None for ground truth without metric scale.

    def __post_init__(self):
        self.root, self.output = Path(self.root).expanduser(), Path(self.output).expanduser()
        if self.refine_principal_point is None:
            self.refine_principal_point = self.shared_camera
        if self.chunk_layout not in {None, "sequence", "sessions", "retrieval"}:
            raise ValueError(f"Unsupported chunk layout: {self.chunk_layout}")
        if self.camera_model not in {"PINHOLE", "SIMPLE_PINHOLE", "RADIAL"}:
            raise ValueError(f"Unsupported camera model: {self.camera_model}")

    def ff_path(self, model):
        return self.output / f"{self.dataset}_{model}.h5"

    @property
    def matches_path(self):
        return self.output / f"{self.dataset}_matches.h5"

    @property
    def retrieval_path(self):
        return self.output / f"{self.dataset}_retrieval.h5"

    def refined_path(self, model):
        return self.output / f"{self.dataset}_{model}_refined.h5"


def load_config(path):
    values = yaml.safe_load(Path(path).read_text())
    unknown = set(values) - {field.name for field in fields(Config)}
    if unknown:
        raise ValueError(f"Unknown keys in {path}: {sorted(unknown)}")
    return Config(**values)
