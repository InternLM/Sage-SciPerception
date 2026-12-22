"""CPU tests for examples/weather_era5 pure-PyTorch projector inference."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.torch import save_file
import torch

from examples.weather_era5 import infer_weather_era5
from modeling_projector import build

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_weather_era5_dry_run_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    proj_dir = tmp_path / "projector"
    proj_dir.mkdir()
    cfg = {
        "format_version": "sage-projector-v1",
        "component_type": "scientific_projector",
        "task": "weather/weather-era5",
        "weights": "projector.safetensors",
        "projector": {
            "id": "weather-era5-climax-readout",
            "kind": "atom",
            "modality": "weather-grid",
            "feature_dim": 16,
            "index_dim": 8,
            "max_atoms": 65,
            "hidden_dim": 32,
            "side_dim": 4,
            "side_hidden_dim": 16,
        },
        "output_dim": 24,
    }
    torch.manual_seed(0)
    model = build(cfg["projector"], cfg["output_dim"])
    save_file(model.state_dict(), str(proj_dir / "projector.safetensors"))
    (proj_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    feat_dir = tmp_path / "features"
    feat_dir.mkdir()
    rng = np.random.default_rng(17)
    np.save(feat_dir / "nodes.npy", rng.normal(size=(130, 16)).astype(np.float16))
    np.save(feat_dir / "offsets.npy", np.array([0, 65, 130], dtype=np.int64))
    np.save(feat_dir / "side.npy", np.full((2, 4), 0.25, dtype=np.float32))

    infer_weather_era5.main(
        [
            "--projector",
            str(proj_dir),
            "--projector-code",
            str(REPO_ROOT / "modeling_projector.py"),
            "--features",
            str(feat_dir),
            "--index",
            "1",
            "--dry-run",
        ]
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary["dry_run"] is True
    assert summary["states_shape"] == [65, 16]
    assert summary["side_shape"] == [65, 4]
    assert summary["projected_shape"] == [65, 24]
    assert summary["finite"] is True
