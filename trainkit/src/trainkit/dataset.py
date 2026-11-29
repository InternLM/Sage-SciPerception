"""Read a `sage-training-data-v1` export: the manifest, its split rows and its frozen features.

This is the read side of the format only: the manifest, the JSONL rows of a split and the frozen
encoder states addressed by a row's `array_index`. Data preparation, signal processing and feature
encoding are not part of this package, so training needs nothing but `json`, `pathlib` and numpy to
reach its inputs. The sample export at
[`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training)
is a working example of the layout this module expects.
"""

from collections.abc import Iterator
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

SCHEMA = "sage-training-data-v1"


def read_rows(path: Path) -> Iterator[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def read_manifest(manifest: Path) -> dict[str, Any]:
    spec: dict[str, Any] = json.loads(Path(manifest).read_text(encoding="utf-8"))
    if spec.get("schema") != SCHEMA:
        raise ValueError(f"{manifest} is not a {SCHEMA} manifest")
    return spec


def split_files(manifest: Path, split: str) -> list[Path]:
    """The JSONL files of one split, in manifest order, resolved next to the manifest."""
    spec = read_manifest(manifest)
    return [Path(manifest).parent / name for name in spec["splits"][split]]


def features_file(manifest: Path) -> Path:
    """The `features.json` the manifest points at."""
    return Path(manifest).parent / str(read_manifest(manifest)["features"])


class FeatureCache:
    """Frozen encoder states of an export, addressed by a row's `array_index`."""

    def __init__(self, features: Path) -> None:
        directory = Path(features)
        if directory.is_file():
            directory = directory.parent
        self.directory = directory
        self.spec: dict[str, Any] = json.loads((directory / "features.json").read_text(encoding="utf-8"))
        self.feature_dim = int(self.spec["feature_dim"])
        self.offsets: NDArray[np.int64] = np.load(directory / "offsets.npy")
        self._nodes: NDArray[Any] | None = None

    @property
    def rows(self) -> int:
        return len(self.offsets) - 1

    @property
    def nodes(self) -> NDArray[Any]:
        if self._nodes is None:
            # Memory-mapped so dataloader workers share the cache instead of each holding a copy.
            self._nodes = np.load(self.directory / "nodes.npy", mmap_mode="r")
        return self._nodes

    def length(self, index: int) -> int:
        return int(self.offsets[index + 1] - self.offsets[index])

    def states(self, index: int) -> NDArray[np.float32]:
        start, end = int(self.offsets[index]), int(self.offsets[index + 1])
        values = np.asarray(self.nodes[start:end], dtype=np.float32)
        if values.shape[1] != self.feature_dim:
            raise ValueError(f"feature row {index} has width {values.shape[1]}, expected {self.feature_dim}")
        return values

    def lengths(self, row: dict[str, Any]) -> list[int]:
        return [self.length(index) for index in row["array_index"]]


def feature_cache(manifest: Path) -> FeatureCache:
    return FeatureCache(features_file(manifest))
