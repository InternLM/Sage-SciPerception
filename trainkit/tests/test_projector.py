from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from trainkit.xtuner_ext import projector  # noqa: E402

ALL_NINE_SPECS: dict[str, dict[str, Any]] = {
    "cif/jarvis": {
        "kind": "atom", "feature_dim": 64, "hidden_dim": 1024, "index_dim": 32, "max_atoms": 512, "tokens": None,
    },
    "dna/splice": {
        "kind": "atom", "feature_dim": 3, "hidden_dim": 256, "index_dim": 8, "max_atoms": 1, "tokens": None,
    },
    "ecg/phu01": {
        "kind": "atom", "feature_dim": 768, "hidden_dim": 1024, "index_dim": 32, "max_atoms": 512, "tokens": None,
    },
    "eeg/neu06": {
        "kind": "atom", "feature_dim": 512, "hidden_dim": 1024, "index_dim": 32, "max_atoms": 512, "tokens": None,
    },
    "protein-seq/mpbind": {
        "kind": "atom", "feature_dim": 1280, "hidden_dim": 1024, "index_dim": 32, "max_atoms": 512, "tokens": None,
        "task_head_outputs": 1, "readout_classes": 1, "readout_uses_side": False, "side_dim": 2, "side_hidden_dim": 128,
    },
    "protein-struct/psr": {
        "kind": "atom", "feature_dim": 384, "hidden_dim": 1024, "index_dim": 32, "max_atoms": 512, "tokens": None,
        "task_head_outputs": 1,
    },
    "rna/ncrna": {
        "kind": "atom", "feature_dim": 640, "hidden_dim": 1024, "index_dim": 32, "max_atoms": 1024, "tokens": None,
        "side_dim": 13, "side_hidden_dim": 128,
    },
    "spectra/qm9s": {
        "kind": "atom", "feature_dim": 50, "hidden_dim": 1024, "index_dim": 32, "max_atoms": 384, "tokens": None,
        "discrete_dim": 16, "discrete_sizes": [3],
    },
    "xrd/simxrd": {
        "kind": "atom", "feature_dim": 512, "hidden_dim": 1024, "index_dim": 32, "max_atoms": 110, "tokens": None,
    },
}


@pytest.mark.parametrize(("task", "spec"), sorted(ALL_NINE_SPECS.items()))
def test_all_nine_modalities_build_forward_and_load_state(task: str, spec: dict[str, Any]) -> None:
    model = projector.build(spec, output_dim=64)
    n_rows = 1 if spec["max_atoms"] == 1 else 6
    values = torch.randn(n_rows, spec["feature_dim"])
    indices = torch.zeros(n_rows, dtype=torch.long) if spec["max_atoms"] == 1 else torch.arange(n_rows)
    discrete = (
        torch.stack([torch.randint(0, s, (n_rows,)) for s in spec["discrete_sizes"]], dim=-1)
        if spec.get("discrete_sizes")
        else None
    )
    side = torch.randn(n_rows, spec["side_dim"]) if spec.get("side_dim") else None

    out = model(values, indices, discrete, side=side)
    assert out.shape == (n_rows, 64), f"{task}: bad output shape {out.shape}"

    if spec.get("readout_classes"):
        trainable = {name for name, p in model.named_parameters() if p.requires_grad}
        assert trainable == {name for name, _ in model.readout.bridge.named_parameters(prefix="readout.bridge")}
        assert "readout.feature_mean" in model.state_dict()
        assert "readout.feature_std" in model.state_dict()

    clone = projector.build(spec, output_dim=64)
    projector.load_state(clone, {k: v.clone() for k, v in model.state_dict().items()})
    assert torch.allclose(out, clone(values, indices, discrete, side=side))


def test_deep_output_scale_and_multiclass_readout(tmp_path: Path) -> None:
    spec = {
        "kind": "atom", "feature_dim": 16, "hidden_dim": 32, "index_dim": 8, "max_atoms": 64,
        "depth": 2, "block_mult": 2, "block_exit_norm": True, "output_scale": 1.5,
        "readout_classes": 4, "readout_uses_side": True, "side_dim": 3, "side_hidden_dim": 16,
    }
    model = projector.build(spec, output_dim=24)
    values = torch.randn(10, 16)
    indices = torch.cat([torch.arange(4), torch.arange(6)])
    side = torch.randn(10, 3)
    counts = torch.tensor([4, 6])
    out = model(values, indices, side=side, counts=counts)
    assert out.shape == (10, 24)
    norms = out.norm(dim=-1)
    assert torch.allclose(norms, torch.full_like(norms, 1.5), atol=1e-4)

    exported = projector.export(
        model,
        tmp_path / "exp",
        {"weights": "projector.safetensors", "projector": spec, "output_dim": 24},
        {"step": 1},
    )
    loaded = projector.read_state(exported / "projector.safetensors")
    assert set(loaded) == set(model.state_dict())


def test_unsupported_architectures_fail_explicitly() -> None:
    base = {"kind": "atom", "feature_dim": 8, "hidden_dim": 16, "index_dim": 4, "max_atoms": 8}
    with pytest.raises(ValueError, match="only the atom projector"):
        projector.build({**base, "kind": "atom-set"}, 16)
    for field in ("graph_layers", "context_layers", "stem_dims", "tokens"):
        with pytest.raises(ValueError, match=field):
            projector.build({**base, field: 1}, 16)
