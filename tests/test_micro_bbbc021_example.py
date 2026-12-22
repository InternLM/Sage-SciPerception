"""CPU tests for examples/micro_bbbc021 pure-PyTorch projector inference."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.torch import save_file
import torch

from examples.micro_bbbc021 import infer_micro_bbbc021
from modeling_projector import build
from tests.test_vllm_cif import StubTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_tiny_micro_bundle(tmp_path: Path) -> tuple[Path, Path]:
    proj_dir = tmp_path / "projector"
    proj_dir.mkdir()
    cfg = {
        "format_version": "sage-projector-v1",
        "component_type": "scientific_projector",
        "task": "microscopy/micro-bbbc021",
        "weights": "projector.safetensors",
        "projector": {
            "id": "micro-bbbc021-openphenom-readout",
            "kind": "atom",
            "modality": "microscopy",
            "feature_dim": 16,
            "index_dim": 8,
            "max_atoms": 52,
            "hidden_dim": 32,
            "side_dim": 12,
            "side_hidden_dim": 16,
        },
        "output_dim": 24,
        "prompt": {
            "system": "You annotate compound Mechanisms of Action from multi-channel fluorescence microscopy profiles.",
            "names": [["Fluorescence microscopy field-of-view morphology profile"]],
            "template_kwargs": {"reasoning_effort": "low"},
            "include_reasoning": True,
            "atom_numbering": False,
        },
    }
    torch.manual_seed(0)
    model = build(cfg["projector"], cfg["output_dim"])
    save_file(model.state_dict(), str(proj_dir / "projector.safetensors"))
    (proj_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    feat_dir = tmp_path / "features"
    feat_dir.mkdir()
    nodes = np.random.default_rng(7).normal(size=(104, 16)).astype(np.float16)
    offsets = np.array([0, 52, 104], dtype=np.int64)
    side = np.full((2, 12), 1.0 / 12.0, dtype=np.float32)
    np.save(feat_dir / "nodes.npy", nodes)
    np.save(feat_dir / "offsets.npy", offsets)
    np.save(feat_dir / "side.npy", side)
    return proj_dir, feat_dir


def test_micro_bbbc021_dry_run_and_embed_splicing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    proj_dir, feat_dir = _make_tiny_micro_bundle(tmp_path)

    infer_micro_bbbc021.main(
        [
            "--projector",
            str(proj_dir),
            "--projector-code",
            str(REPO_ROOT / "modeling_projector.py"),
            "--sample-features",
            str(feat_dir),
            "--row",
            "1",
            "--dry-run",
        ]
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary["dry_run"] is True
    assert summary["states_shape"] == [52, 16]
    assert summary["side_shape"] == [12]
    assert summary["projected_shape"] == [52, 24]
    assert summary["finite"] is True

    projector, cfg = infer_micro_bbbc021.load_projector(proj_dir, REPO_ROOT / "modeling_projector.py", "cpu")
    states, side = infer_micro_bbbc021.load_sample_row(feat_dir, row=0)
    embed_layer = torch.nn.Embedding(4096, 24)
    tokenizer = StubTokenizer()
    embeds = infer_micro_bbbc021.build_inputs_embeds(
        tokenizer, embed_layer, projector, cfg, states, side, "cpu"
    )
    assert embeds.ndim == 3
    assert embeds.shape[0] == 1
    assert embeds.shape[2] == 24
    assert embeds.shape[1] > 52
    assert torch.isfinite(embeds).all()
