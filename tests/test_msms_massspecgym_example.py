"""CPU tests for examples/msms_massspecgym pure-PyTorch projector inference."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.torch import save_file
import torch

from examples.msms_massspecgym import infer_msms_massspecgym
from modeling_projector import build

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_msms_massspecgym_dry_run_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    proj_dir = tmp_path / "projector"
    proj_dir.mkdir()
    cfg = {
        "format_version": "sage-projector-v1",
        "component_type": "scientific_projector",
        "task": "msms/msms-massspecgym",
        "weights": "projector.safetensors",
        "projector": {
            "id": "msms-massspecgym-dreams-readout",
            "kind": "atom",
            "modality": "msms",
            "feature_dim": 16,
            "index_dim": 8,
            "max_atoms": 65,
            "hidden_dim": 32,
            "side_dim": 8,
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
    rng = np.random.default_rng(23)
    np.save(feat_dir / "nodes.npy", rng.normal(size=(80, 16)).astype(np.float16))
    np.save(feat_dir / "offsets.npy", np.array([0, 35, 80], dtype=np.int64))
    probs = np.array(
        [
            [0.05, 0.05, 0.55, 0.05, 0.05, 0.05, 0.10, 0.10],
            [0.10, 0.40, 0.10, 0.10, 0.05, 0.05, 0.10, 0.10],
        ],
        dtype=np.float32,
    )
    np.save(feat_dir / "side.npy", probs)

    infer_msms_massspecgym.main(
        [
            "--sample-features",
            str(feat_dir),
            "--row",
            "1",
            "--projector-dir",
            str(proj_dir),
            "--projector-code",
            str(REPO_ROOT / "modeling_projector.py"),
            "--dry-run",
        ]
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary["peak_tokens_shape"] == [45, 16]
    assert summary["projected_embeds_shape"] == [45, 24]
    assert summary["projected_embeds_finite"] is True
    assert summary["readout_top1"] == "B"
