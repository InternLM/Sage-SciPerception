"""CPU tests for examples/nmr_elucidation pure-PyTorch projector inference."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.torch import save_file
import torch

from examples.nmr_elucidation import infer_nmr_projector
from modeling_projector import build

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_nmr_elucidation_sample_features_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    proj_dir = tmp_path / "projector"
    proj_dir.mkdir()
    cfg = {
        "format_version": "sage-projector-v1",
        "component_type": "scientific_projector",
        "task": "nmr/nmr-elucidation",
        "weights": "projector.safetensors",
        "projector": {
            "id": "nmr-alberts-1h13c-readout",
            "kind": "atom",
            "modality": "nmr",
            "feature_dim": 16,
            "index_dim": 8,
            "max_atoms": 64,
            "hidden_dim": 32,
            "discrete_dim": 8,
            "discrete_sizes": [2],
            "side_dim": 12,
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
    rng = np.random.default_rng(13)
    np.save(feat_dir / "nodes.npy", rng.normal(size=(128, 16)).astype(np.float16))
    np.save(feat_dir / "offsets.npy", np.array([0, 64, 128], dtype=np.int64))
    mod_col = np.tile(np.concatenate([np.zeros(32, dtype=np.int64), np.ones(32, dtype=np.int64)]), 2)[:, None]
    np.save(feat_dir / "modality.npy", mod_col)
    np.save(feat_dir / "side.npy", rng.uniform(0.0, 1.0, size=(2, 12)).astype(np.float32))

    infer_nmr_projector.main(
        [
            "--sample-features",
            str(feat_dir),
            "--row",
            "1",
            "--projector-dir",
            str(proj_dir),
            "--projector-code",
            str(REPO_ROOT / "modeling_projector.py"),
            "--device",
            "cpu",
        ]
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary["projected_shape"] == [64, 24]
    assert summary["finite"] is True
    assert 0.0 <= summary["side_prob_mean"] <= 1.0
