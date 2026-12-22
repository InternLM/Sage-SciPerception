"""CPU tests for examples/astro_desi pure-PyTorch SpecFormer, readout, and projector inference."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.torch import save_file
import torch

from examples.astro_desi import infer_astro_desi
from modeling_projector import build

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_tiny_astro_bundle(tmp_path: Path) -> tuple[Path, Path]:
    proj_dir = tmp_path / "projector"
    proj_dir.mkdir()
    cfg = {
        "format_version": "sage-projector-v1",
        "component_type": "scientific_projector",
        "task": "astro-spectra/astro-desi",
        "weights": "projector.safetensors",
        "projector": {
            "id": "astro-desi-specformer-readout",
            "kind": "atom",
            "modality": "astro-spectra",
            "feature_dim": 16,
            "index_dim": 8,
            "max_atoms": 64,
            "hidden_dim": 32,
            "side_dim": 68,
            "side_hidden_dim": 32,
        },
        "output_dim": 24,
        "prompt": {
            "system": "You are an astrophysics assistant analyzing DESI optical spectra.",
            "names": [["DESI optical spectrum"]],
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
    rng = np.random.default_rng(11)
    nodes = rng.normal(size=(128, 16)).astype(np.float16)
    offsets = np.array([0, 64, 128], dtype=np.int64)
    side = rng.normal(size=(2, 68)).astype(np.float32)
    np.save(feat_dir / "nodes.npy", nodes)
    np.save(feat_dir / "offsets.npy", offsets)
    np.save(feat_dir / "side.npy", side)
    return proj_dir, feat_dir


def test_astro_desi_sample_features_cli_and_tiny_specformer_forward(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    proj_dir, feat_dir = _make_tiny_astro_bundle(tmp_path)

    infer_astro_desi.main(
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
    assert summary["tokens_shape"] == [64, 16]
    assert summary["side_shape"] == [64, 68]
    assert summary["projected_shape"] == [64, 24]
    assert summary["projected_finite"] is True

    # Verify tiny pure-PyTorch SpecFormer + SpectralRedshiftReadout forward pass on CPU
    torch.manual_seed(1)
    sf = infer_astro_desi.SpecFormer(
        input_dim=22, embed_dim=24, num_layers=1, num_heads=3, max_len=128, slice_section_length=20, slice_overlap=10
    ).eval()
    ro = infer_astro_desi.SpectralRedshiftReadout(in_dim=24, hidden_dim=24, n_tokens=16, dropout=0.0).eval()
    flux = torch.randn(1, 200)
    with torch.inference_mode():
        tokens = sf.encode_tokens(flux, pool_tokens=16)
        z_hat, probs, sigma = ro(tokens, temperature=1.2)
    assert tokens.shape == (1, 16, 24)
    assert z_hat.shape == (1,)
    assert probs.shape == (1, 64)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(1), atol=1e-5)
    assert float(sigma[0]) > 0.0
