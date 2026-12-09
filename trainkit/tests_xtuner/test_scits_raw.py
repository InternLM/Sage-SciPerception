"""Pure-raw SciTS data, F frozen-encoder and G joint-training contracts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from fixtures import PROMPT, Tokenizer
import numpy as np
import pytest
from safetensors.torch import save_file
from test_model_qwen3 import _base_config, _settings, _write_base_checkpoint
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_optimizer_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
)
from torch.distributed.tensor import DTensor
from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.loss import CELossConfig

from tools.build_scits_raw import process_group
from trainkit.scits import (
    ConvertedRecord,
    RawSignalRecord,
    raw_row,
    raw_split_files,
    read_raw_manifest,
    read_rows,
    write_raw_export,
)
from trainkit.ts_encoder.encoder import (
    TimeSeriesEncoder,
    TimeSeriesEncoderConfig,
    encoder_output_length,
    load_encoder_package,
)
from trainkit.xtuner_ext.collator import sci_payload_collator
from trainkit.xtuner_ext.data_raw import SciTSRawTokenizeFunction
from trainkit.xtuner_ext.model_qwen3 import (
    UNUSED_TS_ENCODER_PARAMETERS,
    SciQwen3Dense,
    SciQwen3DenseConfig,
)
from trainkit.xtuner_ext.optim import SciTSMuonConfig
from trainkit.xtuner_ext.projector_blocks import whole


@pytest.fixture(autouse=True)
def _xtuner_cpu_memory_profiling(monkeypatch: pytest.MonkeyPatch) -> None:
    """Match the existing Qwen CPU tests without changing production XTuner code."""
    if not hasattr(torch.cpu, "reset_peak_memory_stats"):
        monkeypatch.setattr(torch.cpu, "reset_peak_memory_stats", lambda: None, raising=False)
    if not hasattr(torch.cpu, "max_memory_allocated"):
        monkeypatch.setattr(torch.cpu, "max_memory_allocated", lambda: 0, raising=False)
    if not torch.cuda.is_available():
        monkeypatch.setattr(torch.accelerator, "synchronize", lambda device=None: None)


def tiny_encoder_config() -> TimeSeriesEncoderConfig:
    return TimeSeriesEncoderConfig(
        d_model=16,
        encoder_attention_heads=4,
        encoder_ffn_dim=32,
        encoder_layers=1,
        max_source_positions=64,
        ts_adapt_out_dim=16,
        ts_hidden_dim=16,
        out_hidden_size=24,
        subsampling_hidden_dim=32,
        qformer_layers=1,
        positional_encoding_max_len=64,
        attention_backend="eager",
    )


def write_encoder_package(path: Path) -> TimeSeriesEncoder:
    path.mkdir()
    torch.manual_seed(1234)
    encoder = TimeSeriesEncoder(tiny_encoder_config())
    save_file(encoder.state_dict(), str(path / "model.safetensors"))
    (path / "config.json").write_text(json.dumps(encoder.config.to_dict()), encoding="utf-8")
    weights_hash = hashlib.sha256((path / "model.safetensors").read_bytes()).hexdigest()
    (path / "manifest.json").write_text(
        json.dumps(
            {
                "format": "ts-sft-encoder-v1",
                "length_version": "interns2-preview-fixlen-qformer-v1",
                "source": {"sha256": "0" * 64},
                "artifacts": {"weights_sha256": weights_hash},
            }
        ),
        encoding="utf-8",
    )
    return encoder


def converted(path: str, index: int) -> ConvertedRecord:
    return ConvertedRecord(path, path, f"Question {index}", "Answer", 100.0, index)


def raw_record(record: ConvertedRecord, root: Path, config: TimeSeriesEncoderConfig) -> RawSignalRecord:
    path = root / record.relative_path
    values = np.load(path, allow_pickle=False)
    return RawSignalRecord(
        converted=record,
        length=values.shape[0],
        source_length=values.shape[0],
        channels=values.shape[1],
        output_length=encoder_output_length(
            values.shape[0], chunk_size=config.chunk_size, chunk_step=config.chunk_step
        ),
        effective_sampling_rate=100.0,
        source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def write_raw(tmp_path: Path) -> tuple[Path, TimeSeriesEncoder]:
    root = tmp_path / "signals"
    root.mkdir()
    np.save(root / "a.npy", np.arange(65 * 2, dtype=np.float32).reshape(65, 2) / 1000)
    np.save(root / "b.npy", np.arange(7, dtype=np.float32).reshape(7, 1) / 1000)
    package = tmp_path / "encoder-package"
    encoder = write_encoder_package(package)
    records = [converted("a.npy", 0), converted("b.npy", 1)]
    group = [raw_record(record, root, encoder.config) for record in records]
    report = write_raw_export(
        tmp_path / "raw-export",
        [(Path("understanding-en.jsonl"), group)],
        time_series_root=root,
        encoder_package=package,
        generator={"time_series_root": str(root), "name": "unit-test"},
    )
    assert report["pure_raw"] and report["objects"] == 2
    return report["manifest"], encoder


def raw_model(package: Path, tmp_path: Path, train_encoder: bool) -> SciQwen3Dense:
    settings = _settings(tmp_path / "unused.safetensors")
    settings.spec = {**settings.spec, "feature_dim": 16, "max_atoms": 64}
    settings.export["projector"] = settings.spec
    settings.export["scientific_inputs"] = {"feature_dim": 16}
    base = _base_config()
    config = SciQwen3DenseConfig(
        **{name: getattr(base, name) for name in type(base).model_fields},
        sci_projector=settings,
        ts_encoder_package=package,
        ts_encoder_train=train_encoder,
    )
    return config.build()


def raw_context(encoder: TimeSeriesEncoder, signals: list[torch.Tensor]) -> SequenceContext:
    counts = encoder.output_lengths([signal.shape[0] for signal in signals])
    ids = torch.tensor([[1] + [4] * sum(counts) + [2]], dtype=torch.long)
    ctx = SequenceContext.from_input_ids((ids[:, :-1],), device="cpu")
    ctx.mm_token_type_ids = torch.tensor(
        [[0] + [1] * sum(counts)], dtype=torch.long
    )
    ctx.num_img_tokens = [counts]
    ctx.raw_signals = signals
    return ctx


def raw_loss(ctx: SequenceContext) -> Any:
    shifted_labels = ctx.mm_token_type_ids.clone()
    loss_cfg = CELossConfig(mode="eager")
    loss_ctx = loss_cfg.build(data={"shifted_labels": shifted_labels}, sp_mesh=None)
    return loss_cfg.loss_ctx_cls.build_batches([loss_ctx])[0]


def full_tensor(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.full_tensor() if isinstance(tensor, DTensor) else tensor


def test_parallel_raw_builder_preserves_source_order(tmp_path: Path) -> None:
    _, encoder = write_raw(tmp_path)
    records = [converted("a.npy", 0), converted("b.npy", 1)]
    common = {
        "time_series_root": tmp_path / "signals",
        "encoder_package": tmp_path / "encoder-package",
        "max_time_points": 240000,
        "label": "unit-test",
    }
    sequential = process_group(records, workers=1, **common)
    parallel = process_group(records, workers=2, **common)
    assert [raw_row(record) for record in sequential] == [raw_row(record) for record in parallel]


def test_raw_export_tokenize_and_variable_shape_collate(tmp_path: Path) -> None:
    manifest, encoder = write_raw(tmp_path)
    assert read_raw_manifest(manifest)["schema"] == "sage-training-raw-v1"
    assert "features" not in read_raw_manifest(manifest)
    rows = [row for path in raw_split_files(manifest, "train") for row in read_rows(path)]
    tokenize = SciTSRawTokenizeFunction(Tokenizer(), manifest, PROMPT)
    items = [tokenize(row) for row in rows]
    assert [item["raw_values"].dtype for item in items] == [torch.float32, torch.float32]
    assert [tuple(item["raw_values"].shape) for item in items] == [(65, 2), (7, 1)]
    assert all("pixel_values" not in item for item in items)

    batch = sci_payload_collator([items], pack_max_length=512, padding_token_idx=0, pack_to_max_length=False)
    ctx = batch[0]["seq_ctx"]
    assert ctx.pixel_values is None
    assert len(ctx.raw_signals) == 2
    assert ctx.num_img_tokens == [[encoder.output_lengths([65])[0]], [encoder.output_lengths([7])[0]]]
    assert all(
        torch.equal(actual, item["raw_values"]) for actual, item in zip(ctx.raw_signals, items, strict=True)
    )

    mixed = dict(items[0])
    mixed.pop("raw_values")
    mixed.pop("raw_length")
    mixed.pop("raw_channels")
    mixed["pixel_values"] = torch.zeros((items[0]["num_img_tokens"][0], 16), dtype=torch.float32)
    with pytest.raises(ValueError, match="mixed raw and cached-feature"):
        sci_payload_collator(
            [[items[1], mixed]], pack_max_length=512, padding_token_idx=0, pack_to_max_length=False
        )


def test_frozen_raw_encoder_backpropagates_only_to_projector(tmp_path: Path) -> None:
    package = tmp_path / "encoder-package"
    encoder = write_encoder_package(package)
    model = raw_model(package, tmp_path, train_encoder=False)
    _write_base_checkpoint(tmp_path / "base")
    model.from_hf(tmp_path / "base", strict=True)
    initial = {name: tensor.detach().clone() for name, tensor in model.ts_encoder.state_dict().items()}
    signals = [torch.randn(65, 2), torch.randn(7, 1)]
    ctx = raw_context(encoder, signals)
    output = model(ctx, {"lm": raw_loss(ctx)})
    assert output.loss is not None and torch.isfinite(output.loss)
    output.loss.backward()
    assert all(parameter.grad is None for parameter in model.ts_encoder.parameters())
    assert not model.ts_encoder.training
    assert model.sci_projector.layers[1].weight.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in model.layers.parameters())
    for name, tensor in model.ts_encoder.state_dict().items():
        torch.testing.assert_close(tensor, initial[name], rtol=0, atol=0)


def test_joint_raw_encoder_projector_gradients_and_complete_export(tmp_path: Path) -> None:
    package = tmp_path / "encoder-package"
    encoder = write_encoder_package(package)
    model = raw_model(package, tmp_path, train_encoder=True)
    _write_base_checkpoint(tmp_path / "base")
    model.from_hf(tmp_path / "base", strict=True)
    signals = [torch.randn(65, 2), torch.randn(7, 1)]
    ctx = raw_context(encoder, signals)
    output = model(ctx, {"lm": raw_loss(ctx)})
    assert output.loss is not None and torch.isfinite(output.loss)
    output.loss.backward()
    assert model.ts_encoder.encoder.layers[0].fc1.weight.grad.abs().sum() > 0
    assert model.sci_projector.layers[1].weight.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in model.layers.parameters())

    model.save_hf(tmp_path / "hf-3")
    exported = load_encoder_package(tmp_path / "hf-3" / "encoder")
    for name, tensor in exported.state_dict().items():
        torch.testing.assert_close(tensor, whole(model.ts_encoder.state_dict(keep_vars=True)[name]), rtol=0, atol=0)
    config = json.loads((tmp_path / "hf-3" / "config.json").read_text(encoding="utf-8"))
    assert config["scientific_inputs"]["input_mode"] == "raw"
    assert config["scientific_inputs"]["encoder_package"] == "encoder"
    expected_projector = sum(
        parameter.numel() for parameter in model.sci_projector.parameters() if parameter.requires_grad
    )
    expected_encoder = sum(
        parameter.numel() for parameter in model.ts_encoder.parameters() if parameter.requires_grad
    )
    assert config["training"]["trainable_parameters"] == expected_projector + expected_encoder
    assert config["training"]["projector_trainable_parameters"] == expected_projector
    assert config["training"]["encoder_trainable_parameters"] == expected_encoder
    assert (tmp_path / "hf-3" / "projector.safetensors").is_file()


@pytest.fixture
def raw_gloo_process_group(tmp_path: Path) -> Any:
    init_file = tmp_path / "gloo-init"
    init_file.touch()
    dist.init_process_group("gloo", init_method=init_file.as_uri(), rank=0, world_size=1)
    yield
    dist.destroy_process_group()


def test_raw_fully_shard_keeps_encoder_fp32_and_trainable(
    raw_gloo_process_group: Any, tmp_path: Path
) -> None:
    package = tmp_path / "encoder-package"
    write_encoder_package(package)
    with torch.device("meta"):
        model = raw_model(package, tmp_path, train_encoder=True)
    assert all(parameter.is_meta for parameter in model.ts_encoder.parameters())
    model.fully_shard(
        FSDPConfig(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.bfloat16,
            recompute_ratio=0,
            torch_compile=False,
        )
    )
    _write_base_checkpoint(tmp_path / "base")
    model.from_hf(tmp_path / "base", strict=True)
    source = load_encoder_package(package)
    embeddings = model.ts_encoder.encoder_embed.mrqformer.transformer.embeddings
    torch.testing.assert_close(
        embeddings.position_ids,
        torch.arange(max(model.ts_encoder.config.num_query_list)).expand((1, -1)),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(embeddings.token_type_ids, torch.zeros_like(embeddings.position_ids), rtol=0, atol=0)
    for name, tensor in source.state_dict().items():
        actual = full_tensor(model.ts_encoder.state_dict(keep_vars=True)[name])
        assert not actual.is_meta
        torch.testing.assert_close(actual, tensor, rtol=0, atol=0)
    for parameter in model.ts_encoder.parameters():
        assert isinstance(parameter, DTensor)
        assert parameter.dtype == torch.float32
        assert len(parameter.placements) == 1
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert trainable
    assert all(name.startswith(("sci_projector.", "ts_encoder.")) for name in trainable)
    assert any(name.startswith("ts_encoder.") for name in trainable)
    assert all(
        not parameter.requires_grad
        for name, parameter in model.ts_encoder.named_parameters()
        if name in UNUSED_TS_ENCODER_PARAMETERS
    )

    ctx = raw_context(source, [torch.randn(65, 2), torch.randn(7, 1)])
    output = model(ctx, {"lm": raw_loss(ctx)})
    assert output.loss is not None and torch.isfinite(output.loss)
    output.loss.backward()
    assert model.ts_encoder.encoder.layers[0].fc1.weight.grad is not None

    optimizer = SciTSMuonConfig(lr=8e-6, encoder_lr=2e-6, swap_optimizer=False).build(model)
    groups = optimizer.param_groups
    assert {group["component"] for group in groups} == {"ts_encoder", "sci_projector"}
    assert all(group["lr"] == 2e-6 for group in groups if group["component"] == "ts_encoder")
    assert all(group["lr"] == 8e-6 for group in groups if group["component"] == "sci_projector")
    grouped = [id(parameter) for group in groups for parameter in group["params"]]
    assert len(grouped) == len(set(grouped))
    assert {id(parameter) for parameter in model.parameters() if parameter.requires_grad} == set(grouped)

    # Exercise the actual DCP optimizer-state path: unused parameters are frozen, so saving after
    # a real step and restoring into a fresh meta/FSDP model must not invent or require their state.
    optimizer.step()
    options = StateDictOptions(cpu_offload=True, ignore_frozen_params=True)
    saved = {
        "model": get_model_state_dict(model, options=options),
        "optimizer": get_optimizer_state_dict(model, optimizer, options=options),
    }
    checkpoint = tmp_path / "dcp"
    dcp.save(saved, checkpoint_id=checkpoint)

    with torch.device("meta"):
        restored_model = raw_model(package, tmp_path, train_encoder=True)
    restored_model.fully_shard(
        FSDPConfig(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.bfloat16,
            recompute_ratio=0,
            torch_compile=False,
        )
    )
    restored_model.from_hf(tmp_path / "base", strict=True)
    restored_optimizer = SciTSMuonConfig(lr=8e-6, encoder_lr=2e-6, swap_optimizer=False).build(restored_model)
    loaded = {
        "model": get_model_state_dict(restored_model, options=options),
        "optimizer": get_optimizer_state_dict(restored_model, restored_optimizer, options=options),
    }
    dcp.load(loaded, checkpoint_id=checkpoint)
    set_options = StateDictOptions(cpu_offload=True, strict=False)
    set_model_state_dict(restored_model, loaded["model"], options=set_options)
    set_optimizer_state_dict(
        restored_model, restored_optimizer, optim_state_dict=loaded["optimizer"], options=set_options
    )
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            restored = dict(restored_model.named_parameters())[name]
            torch.testing.assert_close(full_tensor(parameter), full_tensor(restored), rtol=0, atol=0)


def test_features_tokenize_preserves_fp32_transport(tmp_path: Path) -> None:
    from test_dataset_reader import read_split, write_export

    from trainkit import dataset as scip_dataset
    from trainkit.xtuner_ext.data import SciPayloadTokenizeFunction

    manifest = write_export(tmp_path)
    cache = scip_dataset.feature_cache(manifest)
    tokenize = SciPayloadTokenizeFunction(Tokenizer(), scip_dataset.features_file(manifest), PROMPT)
    sample = tokenize(read_split(manifest, "train")[0])
    assert sample["pixel_values"].dtype == torch.float32
    assert np.array_equal(sample["pixel_values"].numpy(), cache.states(0))
