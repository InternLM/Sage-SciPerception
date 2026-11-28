"""Registered evaluation datasets: one module per upstream dataset or suite, each task listed here by ID."""

from typing import Any

from evalkit.datasets.base import EvalDataset
from evalkit.datasets.scits import ScitsNeu06

DATASETS: dict[str, EvalDataset[Any]] = {dataset.name: dataset for dataset in (ScitsNeu06(),)}
