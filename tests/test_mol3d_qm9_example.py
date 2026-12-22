"""CPU tests for examples/mol3d_qm9 pure-PyTorch Uni-Mol, readout, and projector inference."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.torch import save_file
import torch

from examples.mol3d_qm9 import infer_mol3d_qm9


def _make_tiny_mol3d_bundle(tmp_path: Path) -> tuple[Path, Path]:
    proj_dir = tmp_path / "projector"
    proj_dir.mkdir()
    cfg = {
        "format_version": "sage-projector-v1",
        "component_type": "scientific_projector",
        "task": "mol3d/mol3d-qm9",
        "weights": "projector.safetensors",
        "projector": {
            "id": "mol3d-qm9-unimol",
            "kind": "atom",
            "modality": "mol3d",
            "feature_dim": 16,
            "index_dim": 8,
            "max_atoms": 29,
            "hidden_dim": 32,
            "side_dim": 32,
            "side_hidden_dim": 16,
        },
        "output_dim": 24,
        "prompt": {
            "system": "You predict quantum-chemical properties of 3D organic molecules.",
            "names": [["3D molecular conformer"]],
            "template_kwargs": {"reasoning_effort": "low"},
            "include_reasoning": True,
            "atom_numbering": False,
        },
    }
    torch.manual_seed(0)
    model = infer_mol3d_qm9.AtomProjector(cfg["projector"], cfg["output_dim"])
    save_file(model.state_dict(), str(proj_dir / "projector.safetensors"))
    (proj_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    feat_dir = tmp_path / "features"
    feat_dir.mkdir()
    rng = np.random.default_rng(19)
    nodes = rng.normal(size=(23, 16)).astype(np.float16)
    offsets = np.array([0, 9, 23], dtype=np.int64)
    side = rng.normal(size=(2, 32)).astype(np.float32)
    np.save(feat_dir / "nodes.npy", nodes)
    np.save(feat_dir / "offsets.npy", offsets)
    np.save(feat_dir / "side.npy", side)
    return proj_dir, feat_dir


def test_mol3d_qm9_sample_features_cli_and_tiny_unimol_forward(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    proj_dir, feat_dir = _make_tiny_mol3d_bundle(tmp_path)

    infer_mol3d_qm9.main(
        [
            "--sample-features",
            str(feat_dir),
            "--row",
            "1",
            "--projector-dir",
            str(proj_dir),
            "--dry-run-embeds",
        ]
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary["n_atoms"] == 14
    assert summary["projected_shape"] == [14, 24]
    assert summary["projected_finite"] is True

    # Verify tiny pure-PyTorch UniMolEncoder + ReadoutMLP + load_xyz on CPU
    xyz_path = tmp_path / "ethanol.xyz"
    xyz_lines = ["3", "water", "O 0.0 0.0 0.0", "H 0.757 0.586 0.0", "H -0.757 0.586 0.0"]
    xyz_path.write_text("\n".join(xyz_lines) + "\n", encoding="utf-8")
    z, pos = infer_mol3d_qm9.load_xyz(xyz_path)
    assert z.tolist() == [8, 1, 1]
    assert pos.shape == (3, 3)

    torch.manual_seed(1)
    enc = infer_mol3d_qm9.UniMolEncoder(layers=1, embed_dim=16, ffn_dim=32, heads=4).eval()
    tok = torch.tensor([[1, 6, 8, 8, 2]], dtype=torch.long)
    coords = torch.zeros(1, 5, 3)
    coords[0, 1:4] = torch.from_numpy(pos)
    with torch.inference_mode():
        rep = enc(tok, torch.cdist(coords, coords), tok.unsqueeze(2) * infer_mol3d_qm9.VOCAB_SIZE + tok.unsqueeze(1))
        ro = infer_mol3d_qm9.ReadoutMLP(in_dim=32, hidden=16).eval()
        mu, log_s = ro(torch.randn(1, 32))
    assert rep.shape == (1, 5, 16)
    assert torch.isfinite(rep).all()
    assert mu.shape == (1,) and log_s.shape == (1,)
