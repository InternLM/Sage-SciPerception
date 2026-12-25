"""Exercise both preflight modes with real manifests and stand-ins for the optional XTuner stack."""

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

from fixtures import PROMPT, Tokenizer
import numpy as np
import pytest
from test_dataset_reader import STAGE, write_export, write_json, write_rows

from trainkit import dataset
from trainkit.scits import RAW_SCHEMA
from trainkit.xtuner_ext import packing, preflight, preflight_raw


class _Packed(list[int]):
    pack_infos = {"indices": [[0], [1]]}


@pytest.fixture
def builds(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Count dataset construction while keeping the real packing config, sizing and report code."""
    lengths: list[int] = []
    config_module = SimpleNamespace(DatasetConfig=SimpleNamespace, DataloaderConfig=SimpleNamespace)
    monkeypatch.setitem(sys.modules, "xtuner.v1.datasets.config", config_module)
    cached_module = SimpleNamespace(SciPayloadTokenizeFnConfig=SimpleNamespace)
    monkeypatch.setitem(sys.modules, "trainkit.xtuner_ext.data", cached_module)
    raw_module = SimpleNamespace(SciTSRawTokenizeFnConfig=SimpleNamespace)
    monkeypatch.setitem(sys.modules, "trainkit.xtuner_ext.data_raw", raw_module)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(float32=np.float32))
    tokenizer = SimpleNamespace(from_pretrained=lambda *args, **kwargs: Tokenizer())
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=tokenizer))
    monkeypatch.setenv("SCIP_PREFLIGHT_COLLATE_PACKS", "1")

    def build(config: Any, tokenizer: Any) -> _Packed:
        lengths.append(config.pack_max_length)
        config.pack_extra_buffer_size = 0
        config.pack_to_max_length = True
        config.pad_token_id = 7
        return _Packed([0, 1])

    def collator(config: Any) -> Any:
        raw = hasattr(config.dataset_config_list[0]["tokenize_fn"], "manifest")
        ctx = SimpleNamespace(
            input_ids=np.array([[1, 7, 7, 9]]), mm_token_type_ids=np.array([[0, 1, 1, 0]]),
            num_img_tokens=[[2]], cu_seq_lens_k=np.array([0, 4]), num_padding=0,
            pixel_values=None if raw else np.ones((2, 8)),
            raw_signals=[np.ones((12, 3), dtype=np.float32)] if raw else None,
        )
        return lambda items: [{"seq_ctx": ctx, "shifted_labels": np.array([[-100, -100, -100, 9]])} for _ in items]

    monkeypatch.setattr(packing, "packed_dataset", build)
    monkeypatch.setattr(packing, "sampler", lambda config, packed, size: range(len(packed) // size * size))
    monkeypatch.setattr(packing, "collator", collator)
    return lengths


def _raw_export(root: Path) -> Path:
    write_rows(root / "train.jsonl", [{**STAGE, "num_encoder_states": 2}] * 2)
    manifest = root / "dataset.json"
    write_json(manifest, {
        "schema": RAW_SCHEMA, "revision": "raw-v1", "splits": {"train": ["train.jsonl"]}, "encoder": {"name": "ts"},
    })
    return manifest


@pytest.mark.parametrize(
    ("seed", "ratio", "expected_seed", "warmup_steps"),
    [(None, None, 42, 2), ("", "", 42, 2), ("17", "0.25", 17, 5), ("0", "0", 0, 0)],
)
def test_packing_environment(
    monkeypatch: pytest.MonkeyPatch, seed: str | None, ratio: str | None, expected_seed: int, warmup_steps: int
) -> None:
    for key, value in (("SCIP_SEED", seed), ("SCIP_WARMUP_RATIO", ratio)):
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    # The recipe reads its environment at import. Keep the shared module untouched.
    spec = importlib.util.spec_from_file_location("packing_probe", packing.__file__)
    assert spec and spec.loader
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    monkeypatch.setattr(probe, "sampler", lambda config, packed, size: range(len(packed)))
    config = SimpleNamespace(pack_max_length=128, pack_chunk_size=1, pack_extra_buffer_size=0, round_up=False)
    sizing = probe.sizing(config, range(40), global_batch_size=2, total_epoch=1)
    assert sizing["seed"] == expected_seed
    assert sizing["warmup_steps"] == warmup_steps


@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("caps", [(4096, 8192, 16384, 32768, 65536), (16384,), (4096, 8192), (4096, 4096, 16384)])
def test_preflight_builds_each_length_once(
    tmp_path: Path, builds: list[int], raw: bool, caps: tuple[int, ...]
) -> None:
    manifest = _raw_export(tmp_path) if raw else write_export(tmp_path, rows=(2, 2, 2))
    config = tmp_path / "projector.json"
    write_json(config, {"prompt": PROMPT})
    report = preflight.run(
        manifest, "train", tmp_path, config, tmp_path, caps, (1, 3), 16384, 2,
        total_epoch=2, sp_size=4, pack_chunk_size=50,
    )
    assert builds == list(dict.fromkeys((*caps, 16384)))
    assert list(report["packing"]) == [str(cap) for cap in dict.fromkeys(caps)]
    assert report["packing"][str(caps[0])]["sizing"]["3"]["dropped_tail_packs"] == 2
    assert report["sizing"]["total_step"] == 2
    assert report["sizing"]["sp_size"] == 4 and report["sizing"]["pack_chunk_size"] == 50
    assert report["tokens"]["payload_tokens"] == 4
    assert json.loads((tmp_path / "preflight.json").read_text()) == report
    collate = report["collate"]
    first = collate["packs"][0]
    assert first["supervised_tokens"] == 1 and first["supervised_payload_positions"] == 0
    assert first["payload_placeholders"] == 2 and first["attention_boundary_tokens"] == 4
    if raw:
        assert report["features_json"] is None and report["input_mode"] == "raw" and report["raw_dtype"] == "float32"
        assert report["tokens"]["raw_objects"] == 2 and report["encoder"] == {"name": "ts"}
        assert collate["pure_raw"] and collate["packs_checked"] == 1 and not collate["all_packs_collated"]
        assert first["expected_encoder_states"] == 2 and first["raw_channels"] == [3]
    else:
        assert report["features_json"] == str(dataset.features_file(manifest)) and "input_mode" not in report
        assert report["tokens"]["feature_rows"] == 3 and report["encoder"]["name"] == "reve-base"
        assert collate["padding_token_idx"] == 7 and len(collate["packs"]) == 2
        assert first["payload_states"] == 2 and first["payload_feature_width"] == 8


def test_raw_legacy_arguments_and_collate_guard(
    tmp_path: Path, builds: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _raw_export(tmp_path)
    args = (manifest, "train", Tokenizer(), PROMPT, tmp_path)
    result = preflight_raw.pack_report(*args, (128,), (1,), 1, 17)
    assert result["128"]["sizing"]["1"]["sp_size"] == 1
    assert result["128"]["sizing"]["1"]["pack_chunk_size"] == 17
    monkeypatch.setenv("SCIP_PREFLIGHT_COLLATE_PACKS", "0")
    with pytest.raises(ValueError, match="SCIP_PREFLIGHT_COLLATE_PACKS"):
        preflight_raw.collate_check(*args, 128, 17)
    assert builds == [128, 128]

    # The raw-only API must reject a cached manifest even when the shared runner can process it.
    cached = write_export(tmp_path)
    with pytest.raises(ValueError, match=RAW_SCHEMA):
        preflight_raw.run(cached, "train", tmp_path, tmp_path / "config.json", tmp_path, (128,), (1,), 128, 1)


@pytest.mark.parametrize("kind", ["atom", "synergistic"])
def test_projector_forward_check_handles_registered_routes(tmp_path: Path, kind: str) -> None:
    torch = pytest.importorskip("torch")
    dist = torch.distributed
    spec: dict[str, Any] = {"kind": kind, "index_dim": 4, "max_atoms": 8, "hidden_dim": 12}
    if kind == "synergistic":
        spec["modalities"] = {
            "signal": {"id": 3, "feature_dim": 8, "side_dim": 2},
            "image": {"id": 9, "feature_dim": 6, "discrete_sizes": [4], "discrete_dim": 2},
        }
        spec["fusion_mode"] = "none"
    else:
        spec["feature_dim"] = 8
    started = not dist.is_initialized()
    if started:
        dist.init_process_group("gloo", init_method=(tmp_path / "gloo").as_uri(), rank=0, world_size=1)
    try:
        report = preflight.projector_forward_check(spec, output_dim=16, rows=2, objects=3)
    finally:
        if started:
            dist.destroy_process_group()
    assert report["output_shape"] == [6, 16] and report["grads_all_present"]
    assert report["max_abs_output_delta"] == 0 and max(report["max_abs_grad_delta"].values()) == 0
    if kind == "synergistic":
        for branch in spec["modalities"]:
            assert any(key.startswith(f"branches.{branch}.") for key in report["max_abs_grad_delta"])


@pytest.mark.parametrize("field", ["modality_ids", "pair_group_id"])
def test_synergistic_rejects_scalar_booleans(field: str) -> None:
    torch = pytest.importorskip("torch")
    from trainkit.xtuner_ext import projector

    model = projector.build({
        "kind": "synergistic", "index_dim": 4, "max_atoms": 8, "hidden_dim": 12,
        "modalities": {"signal": {"id": 1, "feature_dim": 8}},
        "fusion_mode": "cross_instrument",
    }, output_dim=16)
    with pytest.raises(TypeError, match=f"{field} cannot be a boolean"):
        model(torch.ones(2, 8), **{field: True})
