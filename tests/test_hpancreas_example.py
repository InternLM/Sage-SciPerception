"""CPU tests for examples/hpancreas pure-PyTorch feature extraction and generation."""

from __future__ import annotations

from contextlib import nullcontext
import importlib
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType
from typing import Any
import urllib.request

import numpy as np
import pytest
from safetensors.torch import save_file
import torch

from evalkit.datasets.hpancreas import CLASSES
from examples.hpancreas import generate_hpancreas, scgpt_features
from modeling_projector import build
from tests.test_vllm_cif import StubTokenizer

SEEN_CLASSES = tuple(label for label in CLASSES if label != "MHC class II")


class _H5Array:
    def __init__(self, values: np.ndarray | list[str]) -> None:
        self.values = values

    def asstr(self) -> _H5Array:
        return self

    def __getitem__(self, index: slice) -> np.ndarray | list[str]:
        return self.values[index]


class _H5Group(dict[str, Any]):
    def __init__(self, mapping: dict[str, Any], index_name: str = "_index") -> None:
        super().__init__(mapping)
        self.attrs = {"_index": index_name}


def _fake_h5ad(cell_ids: list[str], var_names: list[str], counts: np.ndarray) -> dict[str, Any]:
    return {
        "obs": _H5Group({"_index": _H5Array(cell_ids)}),
        "var": _H5Group({"_index": _H5Array(var_names)}),
        "X": counts,
    }


def _tiny_encoder(tmp_path: Path) -> Path:
    enc = tmp_path / "encoder"
    enc.mkdir()
    vocab = {"GENE_A": 0, "GENE_B": 1, "GENE_C": 2, "GENE_D": 3}
    for special in ("<pad>", "<cls>", "<eoc>"):
        vocab.setdefault(special, len(vocab))
    spec = {
        "embsize": 8,
        "nheads": 2,
        "d_hid": 16,
        "nlayers": 1,
        "n_bins": 5,
        "max_seq_len": 8,
        "pad_token": "<pad>",
        "pad_value": -2,
        "dropout": 0.0,
    }
    torch.manual_seed(0)
    model = scgpt_features.ScGptReadout(spec, vocab, dropout=0.0)
    torch.save(model.state_dict(), enc / "readout.pt")
    (enc / "args.json").write_text(json.dumps(spec))
    (enc / "vocab.json").write_text(json.dumps(vocab))
    (enc / "standardization.json").write_text(
        json.dumps(
            {
                "temperature": 1.25,
                "side_classes": 10,
                "standardization": {"mean": [0.0] * 8, "scale": [1.0] * 8},
            }
        )
    )
    return enc


def test_scgpt_readout_strict_load_and_bin_determinism(tmp_path: Path) -> None:
    enc = _tiny_encoder(tmp_path)
    spec, vocab, _ = scgpt_features.load_encoder_assets(enc)
    ref = scgpt_features.ScGptReadout(spec, vocab, dropout=0.0).eval()
    ref.load_state_dict(torch.load(enc / "readout.pt", map_location="cpu", weights_only=True), strict=True)

    tokens = torch.tensor(
        [[vocab["<cls>"], 0, 1, vocab["<pad>"], vocab["<pad>"], vocab["<pad>"], vocab["<pad>"], vocab["<pad>"]]]
    )
    values = torch.tensor([[0.0, 4.0, 2.0, -2.0, -2.0, -2.0, -2.0, -2.0]])
    with torch.inference_mode():
        logits, states = ref(tokens, values, padded=True)
    assert logits.shape == (1, 10)
    assert states.shape == (1, 8, 8)

    bad_state = dict(ref.state_dict())
    bad_state.pop(next(iter(bad_state)))
    with pytest.raises(RuntimeError):
        ref.load_state_dict(bad_state, strict=True)

    x = np.array([1.0, 2.0, 2.0, 5.0], dtype=np.float32)
    b1 = scgpt_features.bin_expression(x, np.random.default_rng(42), 5)
    b2 = scgpt_features.bin_expression(x, np.random.default_rng(42), 5)
    assert np.array_equal(b1, b2)


def test_extract_features_with_stub_h5py(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    enc = _tiny_encoder(tmp_path)
    fake_source = _fake_h5ad(
        ["cell_0", "cell_1"],
        ["GENE_A", "UNKNOWN", "GENE_B", "GENE_C", "GENE_D"],
        np.array(
            [
                [5.0, 9.0, 3.0, 0.0, 1.0],
                [0.0, 2.0, 0.0, 4.0, 0.0],
            ],
            dtype=np.float32,
        ),
    )
    module = ModuleType("h5py")
    module.__dict__["File"] = lambda path, mode: nullcontext(fake_source)
    monkeypatch.setitem(sys.modules, "h5py", module)

    h5ad = tmp_path / "demo_test.h5ad"
    h5ad.write_bytes(b"stub")
    out = tmp_path / "features"
    scgpt_features.extract_features(h5ad, enc, out, device="cpu", batch_size=2)

    nodes = np.load(out / "nodes.npy")
    offsets = np.load(out / "offsets.npy")
    side = np.load(out / "side.npy")
    ids = np.load(out / "ids.npy")
    meta = json.loads((out / "features.json").read_text())

    assert offsets.tolist() == [0, 4, 6]
    assert nodes.shape == (6, 8) and nodes.dtype == np.float16
    assert side.shape == (2, 10) and side.dtype == np.float32
    assert np.allclose(side.sum(axis=1), 1.0, atol=1e-5)
    assert ids.tolist() == ["cell_0", "cell_1"]
    assert meta["side_classes"] == list(SEEN_CLASSES)
    assert meta["encoder_sha256"]


def test_extract_features_requires_h5py(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    enc = _tiny_encoder(tmp_path)
    monkeypatch.setitem(sys.modules, "h5py", None)
    with pytest.raises(RuntimeError, match="requires h5py"):
        scgpt_features.extract_features(tmp_path / "missing.h5ad", enc, tmp_path / "out", device="cpu")


def test_generate_hpancreas_dry_run_and_http_post(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class _Tok(StubTokenizer):
        pad_token_id = 0

    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **kw: _Tok())

    base_model = tmp_path / "base"
    base_model.mkdir()
    (base_model / "config.json").write_text(json.dumps({"eos_token_id": [2]}))
    save_file({"model.embed_tokens.weight": torch.zeros((64, 8))}, str(base_model / "model-00001-of-00001.safetensors"))
    (base_model / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.embed_tokens.weight": "model-00001-of-00001.safetensors"}})
    )

    spec = {
        "id": "hpancreas-scgpt-readout",
        "kind": "atom",
        "modality": "sc-rna",
        "feature_dim": 6,
        "tokens": None,
        "hidden_dim": 12,
        "index_dim": 4,
        "max_atoms": 8,
        "side_dim": 10,
        "side_hidden_dim": 8,
    }
    ckpt = tmp_path / "proj"
    ckpt.mkdir()
    save_file(build(spec, 8).state_dict(), str(ckpt / "projector.safetensors"))
    (ckpt / "config.json").write_text(
        json.dumps(
            {
                "task": "sc-rna/hpancreas",
                "projector": spec,
                "output_dim": 8,
                "weights": "projector.safetensors",
                "base_model": {"repo_id": "stub/glm"},
                "prompt": {
                    "system": "You annotate human pancreas cells from gene expression profiles.",
                    "names": [["Single-cell gene expression profile"]],
                    "template_kwargs": {"reasoning_effort": "low"},
                    "atom_numbering": False,
                },
                "scientific_inputs": [{"encoder": {"checkpoint_sha256": "abc123"}}],
            }
        )
    )

    fdir = tmp_path / "features"
    fdir.mkdir()
    np.save(fdir / "nodes.npy", np.zeros((3, 6), dtype=np.float16))
    np.save(fdir / "offsets.npy", np.array([0, 3], dtype=np.int64))
    probs = np.full((1, 10), 0.1, dtype=np.float32)
    np.save(fdir / "side.npy", probs)
    np.save(fdir / "ids.npy", np.array(["cell_0"]))
    (fdir / "features.json").write_text(
        json.dumps(
            {
                "feature_dim": 6,
                "encoder_sha256": "abc123",
                "side_classes": list(SEEN_CLASSES),
            }
        )
    )

    dry_args = generate_hpancreas.build_parser().parse_args(
        [
            "--features",
            str(fdir),
            "--projector",
            str(ckpt),
            "--base-model",
            str(base_model),
            "--dry-run",
        ]
    )
    dry = generate_hpancreas.run(dry_args)
    assert dry["task"] == "hpancreas"
    assert dry["states_shape"] == [3, 6]
    assert dry["side_shape"] == [3, 10]

    class _Resp:
        status = 200

        def __enter__(self) -> _Resp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps({"choices": [{"text": "<answer>alpha</answer>", "finish_reason": "stop"}]}).encode()

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: _Resp())
    out_jsonl = tmp_path / "responses.jsonl"
    run_args = generate_hpancreas.build_parser().parse_args(
        [
            "--features",
            str(fdir),
            "--projector",
            str(ckpt),
            "--base-model",
            str(base_model),
            "--api-base",
            "http://127.0.0.1:9999/v1",
            "--model",
            "stub-model",
            "--out",
            str(out_jsonl),
            "--workers",
            "1",
        ]
    )
    generate_hpancreas.run(run_args)
    records = [json.loads(line) for line in out_jsonl.read_text().splitlines() if line]
    assert len(records) == 1
    assert records[0]["eval_id"] == "hpancreas:cell_0"
    assert records[0]["content"] == "<answer>alpha</answer>"


if importlib.util.find_spec("h5py") is not None:

    def test_extract_features_real_h5py_csr_roundtrip(tmp_path: Path) -> None:
        h5py = importlib.import_module("h5py")
        enc = _tiny_encoder(tmp_path)
        h5ad = tmp_path / "csr.h5ad"
        with h5py.File(h5ad, "w") as handle:
            obs = handle.create_group("obs")
            obs.attrs["_index"] = "_index"
            obs["_index"] = [b"c0"]
            var = handle.create_group("var")
            var.attrs["_index"] = "_index"
            var["_index"] = [b"GENE_A", b"GENE_B", b"GENE_C"]
            xg = handle.create_group("X")
            xg.attrs["encoding-type"] = "csr_matrix"
            xg["data"] = np.array([2.0, 5.0], dtype=np.float32)
            xg["indices"] = np.array([0, 2], dtype=np.int32)
            xg["indptr"] = np.array([0, 2], dtype=np.int32)
        out = tmp_path / "out_csr"
        scgpt_features.extract_features(h5ad, enc, out, device="cpu", batch_size=1)
        assert np.load(out / "offsets.npy").tolist() == [0, 3]
        assert np.load(out / "nodes.npy").shape == (3, 8)


def test_scip_eval_and_train_preflight_synthetic_hpancreas_fixtures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify scip eval and scip train preflight on synthetic tiny sc-rna/hpancreas fixtures."""
    from evalkit.datasets import hpancreas as hpancreas_ds
    from scipkit import cli as scip_cli
    from trainkit import dataset as train_dataset
    from trainkit import prompt as train_prompt

    # 1. Synthetic `scip eval score --task hpancreas` check
    fake_refs = [
        hpancreas_ds.CellReference("hpancreas:cell-0", "alpha"),
        hpancreas_ds.CellReference("hpancreas:cell-1", "beta"),
    ]
    monkeypatch.setattr(hpancreas_ds, "load_hpancreas", lambda _path: list(fake_refs))
    ref_file = tmp_path / "demo_test.h5ad"
    ref_file.write_bytes(b"synthetic")
    responses = tmp_path / "responses.jsonl"
    responses.write_text(
        "\n".join(
            [
                json.dumps({"eval_id": "hpancreas:cell-0", "content": "<answer>alpha</answer>", "status": "ok"}),
                json.dumps({"eval_id": "hpancreas:cell-1", "content": "<answer>beta</answer>", "status": "ok"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    score_dir = tmp_path / "score"
    scip_cli.main(
        [
            "eval",
            "score",
            "--task",
            "hpancreas",
            "--references",
            str(ref_file),
            "--responses",
            str(responses),
            "--out-dir",
            str(score_dir),
            "--format",
            "markdown",
        ]
    )
    md_out = capsys.readouterr().out
    assert "hpancreas" in md_out and "Macro-F1" in md_out
    summary = json.loads((score_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["score"] == pytest.approx(1.0)
    assert summary["accuracy"] == pytest.approx(1.0)

    # 2. Synthetic `sage-training-data-v1` export + per-object side broadcast + `scip train preflight`
    export_dir = tmp_path / "hpancreas_export"
    fdir = export_dir / "features"
    fdir.mkdir(parents=True)
    np.save(fdir / "offsets.npy", np.array([0, 3, 5], dtype=np.int64))
    np.save(fdir / "nodes.npy", np.arange(5 * 8, dtype=np.float16).reshape(5, 8))
    np.save(fdir / "side.npy", np.full((2, 10), 0.1, dtype=np.float32))
    (fdir / "features.json").write_text(
        json.dumps(
            {
                "modality": "sc-rna",
                "feature_dim": 8,
                "rows": 2,
                "nodes": 5,
                "maximum_tokens": 33,
                "side_features": "side.npy",
                "side_features_per_object": True,
                "side_dim": 10,
                "side_classes": list(SEEN_CLASSES),
            }
        ),
        encoding="utf-8",
    )
    (export_dir / "train.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "task_id": "hp:0",
                        "array_index": [0],
                        "question": "Annotate cell type.",
                        "answer": "<answer>alpha</answer>",
                        "think": "Check marker genes.",
                    }
                ),
                json.dumps(
                    {
                        "task_id": "hp:1",
                        "array_index": [1],
                        "question": "Annotate cell type.",
                        "answer": "<answer>beta</answer>",
                        "think": "Check insulin expression.",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    manifest = export_dir / "dataset.json"
    manifest.write_text(
        json.dumps(
            {
                "schema": train_dataset.SCHEMA,
                "dataset_id": "hpancreas",
                "modality": "sc-rna",
                "revision": "synthetic-hpancreas-v1",
                "features": "features/features.json",
                "side_features": "features/side.npy",
                "side_features_per_object": True,
                "side_zero": False,
                "splits": {"train": ["train.jsonl"]},
            }
        ),
        encoding="utf-8",
    )

    cache = train_dataset.feature_cache(manifest)
    assert cache.rows == 2 and cache.has_side and cache.side_per_object
    assert cache.states(0).shape == (3, 8)
    assert cache.side(0).shape == (3, 10)
    assert cache.side(1).shape == (2, 10)

    prompt_spec = {
        "system": "You annotate human pancreas cells.",
        "names": [["Single-cell gene expression profile"]],
        "template_kwargs": {"reasoning_effort": "low"},
        "include_reasoning": True,
        "atom_numbering": False,
    }
    proj_cfg = tmp_path / "projector_config.json"
    proj_cfg.write_text(json.dumps({"task": "sc-rna/hpancreas", "prompt": prompt_spec}), encoding="utf-8")

    class _TrainStubTokenizer(StubTokenizer):
        eos_token_id = 1
        pad_token_id = 0

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            tokenize: bool = False,
            add_generation_prompt: bool = False,
            **kwargs: object,
        ) -> str:
            assert tokenize is False and kwargs == {"reasoning_effort": "low"}
            base = f"<sys> {messages[0]['content']} </sys> <usr> {messages[1]['content']} </usr> <asst>"
            if add_generation_prompt:
                return base
            asst = messages[2]
            return f"{base} {asst.get('reasoning_content', '')} {asst['content']} </asst>"

    rows = [row for path in train_dataset.split_files(manifest, "train") for row in train_dataset.read_rows(path)]
    encoded = [train_prompt.encode(_TrainStubTokenizer(), row, prompt_spec, cache.lengths(row)) for row in rows]
    assert [sample["payload_spans"][0][1] for sample in encoded] == [3, 2]

    preflight_calls: list[Path] = []

    def _fake_preflight_run(manifest_arg: Path, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
        preflight_calls.append(Path(manifest_arg))
        loaded = train_dataset.read_manifest(manifest_arg)
        return {
            "manifest_revision": loaded["revision"],
            "tokens": {"samples": len(rows)},
            "packing": {"2048": {"packs": 1}},
            "sizing": {"total_step": 1},
            "collate": {"packs": [{"payload_states": 5}]},
        }

    fake_packing = ModuleType("trainkit.xtuner_ext.packing")
    fake_packing.SP_SIZE = 8  # type: ignore[attr-defined]
    fake_preflight = ModuleType("trainkit.xtuner_ext.preflight")
    fake_preflight.run = _fake_preflight_run  # type: ignore[attr-defined]
    fake_ext = ModuleType("trainkit.xtuner_ext")
    fake_ext.packing = fake_packing  # type: ignore[attr-defined]
    fake_ext.preflight = fake_preflight  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "trainkit.xtuner_ext", fake_ext)
    monkeypatch.setitem(sys.modules, "trainkit.xtuner_ext.packing", fake_packing)
    monkeypatch.setitem(sys.modules, "trainkit.xtuner_ext.preflight", fake_preflight)

    scip_cli.main(
        [
            "train",
            "preflight",
            "--manifest",
            str(manifest),
            "--model",
            str(tmp_path / "stub_model"),
            "--projector-config",
            str(proj_cfg),
            "--work-dir",
            str(tmp_path / "preflight_work"),
            "--pack-max-length",
            "2048",
            "--global-batch-size",
            "2",
            "--pack-chunk-size",
            "1",
        ]
    )
    assert preflight_calls == [manifest]
    preflight_out = json.loads(capsys.readouterr().out)
    assert preflight_out["manifest_revision"] == "synthetic-hpancreas-v1"
    assert preflight_out["tokens"]["samples"] == 2
