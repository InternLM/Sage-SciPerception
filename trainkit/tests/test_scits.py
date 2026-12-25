"""SciTS conversion, raw/frozen-feature export, projector, mini-GLM config, and raw inference tests."""

from __future__ import annotations

import base64
import functools
import hashlib
import importlib
import importlib.util
import io
import json
from pathlib import Path
import sys
from types import ModuleType
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import save_file  # noqa: E402

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parents[1]
for _path in (str(TESTS_DIR), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from fixtures import PROMPT, Tokenizer  # noqa: E402

from tools.build_mini_glm53_qa_checkpoint import build_mini_config  # noqa: E402
from tools.build_scits_raw import main as build_scits_raw  # noqa: E402
from tools.compute_scits_benchmark_metrics import classification_eval  # noqa: E402
import tools.eval_scits_glm53_checkpoint as eval_glm_mod  # noqa: E402
from trainkit import dataset  # noqa: E402
from trainkit.scits import convert_legacy_record, read_raw_manifest, write_export  # noqa: E402
from trainkit.ts_encoder.encoder import TimeSeriesEncoder, TimeSeriesEncoderConfig  # noqa: E402
from trainkit.ts_encoder.inference import GlmRawTimeSeriesSession  # noqa: E402
from trainkit.xtuner_ext import projector  # noqa: E402

QWEN_CONFIG = Path(__file__).parents[1] / "configs" / "scits_qwen3_8b" / "config.json"
GLM_CONFIG = Path(__file__).parents[1] / "configs" / "scits_glm53" / "config.json"
LEGACY_ROOT = "/legacy/ts_data"


def _legacy_record(path: str) -> dict[str, Any]:
    return {
        "id": "sample-1",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "time_series_url", "time_series_url": {"url": path, "sampling_rate": 100}},
                    {"type": "text", "text": "Describe <TS_CONTEXT> please."},
                ],
            },
            {"role": "assistant", "content": "Stable."},
        ],
    }


def _write_tiny_encoder_package(path: Path) -> TimeSeriesEncoder:
    path.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(1234)
    cfg = TimeSeriesEncoderConfig(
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
    encoder = TimeSeriesEncoder(cfg)
    weights_path = path / "model.safetensors"
    save_file(encoder.state_dict(), str(weights_path))
    (path / "config.json").write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
    weights_hash = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    (path / "manifest.json").write_text(
        json.dumps(
            {
                "format": "ts-sft-encoder-v1",
                "length_version": "original-interns2-time-series-v1",
                "source": {"sha256": "0" * 64},
                "artifacts": {"weights_sha256": weights_hash},
            }
        ),
        encoding="utf-8",
    )
    return encoder


def test_conversion_and_export_round_trip(tmp_path: Path) -> None:
    encoder_package = tmp_path / "encoder"
    _write_tiny_encoder_package(encoder_package)
    signal = tmp_path / "sample.npy"
    np.save(signal, np.arange(8, dtype=np.float32).reshape(4, 2))
    record = convert_legacy_record(
        _legacy_record(f"{LEGACY_ROOT}/{signal.name}"),
        tmp_path,
        0,
        legacy_ts_root=LEGACY_ROOT,
    )
    assert record.question == "Describe please."
    rel_record = convert_legacy_record(_legacy_record(signal.name), tmp_path, 0)
    assert rel_record == record

    report = write_export(
        tmp_path / "export",
        [(Path("understanding-en.jsonl"), [record])],
        [np.arange(3 * 1024, dtype=np.float32).reshape(3, 1024)],
        encoder_package=encoder_package,
        generator={"time_series_root": str(tmp_path), "name": "unit-test"},
    )
    assert report["objects"] == 1
    assert report["rows"] == 3
    cache = dataset.feature_cache(report["manifest"])
    assert cache.states(0).shape == (3, 1024)
    row = json.loads((tmp_path / "export" / "understanding-en.jsonl").read_text(encoding="utf-8"))
    assert row["array_index"] == [0]
    assert row["answer"] == "Stable."


def test_export_rejects_nonfinite_features(tmp_path: Path) -> None:
    encoder_package = tmp_path / "encoder"
    _write_tiny_encoder_package(encoder_package)
    np.save(tmp_path / "sample.npy", np.ones((4, 1), dtype=np.float32))
    record = convert_legacy_record(
        _legacy_record(f"{LEGACY_ROOT}/sample.npy"),
        tmp_path,
        0,
        legacy_ts_root=LEGACY_ROOT,
    )
    with pytest.raises(ValueError, match="NaN/Inf"):
        write_export(
            tmp_path / "bad-export",
            [(Path("understanding-en.jsonl"), [record])],
            [np.full((2, 1024), np.nan, dtype=np.float32)],
            encoder_package=encoder_package,
            generator={"time_series_root": str(tmp_path), "name": "unit-test"},
        )
    assert not (tmp_path / "bad-export").exists()


def test_export_preserves_finite_fp32_without_fp16_transport(tmp_path: Path) -> None:
    encoder_package = tmp_path / "encoder"
    _write_tiny_encoder_package(encoder_package)
    np.save(tmp_path / "sample.npy", np.ones((4, 1), dtype=np.float32))
    record = convert_legacy_record(
        _legacy_record(f"{LEGACY_ROOT}/sample.npy"),
        tmp_path,
        0,
        legacy_ts_root=LEGACY_ROOT,
    )
    report = write_export(
        tmp_path / "fp32-export",
        [(Path("understanding-en.jsonl"), [record])],
        [np.full((2, 1024), 1e30, dtype=np.float32)],
        encoder_package=encoder_package,
        generator={"time_series_root": str(tmp_path), "name": "unit-test"},
    )
    cache = dataset.feature_cache(report["manifest"])
    assert np.array_equal(cache.states(0), np.full((2, 1024), 1e30, dtype=np.float32))
    assert cache.spec["transport_dtype"] == "float32"
    assert "fp16_transport_checked_finite" not in cache.spec


@pytest.mark.parametrize("config_path", [QWEN_CONFIG, GLM_CONFIG])
def test_custom_projector_forward_and_backward(config_path: Path) -> None:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    spec = config["projector"]
    assert spec["feature_dim"] == 1024
    assert spec["max_atoms"] >= 262
    model = projector.build(spec, config["output_dim"])
    model.train()
    values = torch.randn(5, 1024, requires_grad=True)
    positions = torch.arange(5)
    output = model(values, positions)
    output.square().sum().backward()
    assert output.shape == (5, 4096)
    assert values.grad is not None and torch.isfinite(values.grad).all()
    assert any(parameter.grad is not None for parameter in model.parameters() if parameter.requires_grad)


def test_build_scits_raw_end_to_end_export(tmp_path: Path) -> None:
    encoder_package = tmp_path / "encoder"
    _write_tiny_encoder_package(encoder_package)
    ts_root = tmp_path / "signals"
    ts_root.mkdir()
    np.save(ts_root / "ecg.npy", np.arange(65 * 2, dtype=np.float32).reshape(65, 2) / 100.0)
    source_jsonl = tmp_path / "train_understanding_en.jsonl"
    source_jsonl.write_text(
        json.dumps(_legacy_record(f"{LEGACY_ROOT}/ecg.npy")) + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "raw-export"
    build_scits_raw(
        [
            "--input",
            str(source_jsonl),
            "--output",
            str(output),
            "--time-series-root",
            str(ts_root),
            "--legacy-ts-root",
            LEGACY_ROOT,
            "--encoder-package",
            str(encoder_package),
            "--num-samples",
            "1",
            "--workers",
            "1",
        ]
    )
    manifest = read_raw_manifest(output / "dataset.json")
    assert manifest["num_objects"] == 1
    assert manifest["splits"] == {"train": ["train_understanding_en.jsonl"]}
    row = json.loads((output / "train_understanding_en.jsonl").read_text(encoding="utf-8"))
    assert row["raw_length"] == 65
    assert row["channels"] == 2
    assert row["num_encoder_states"] > 0


def test_build_mini_glm53_config_preserves_all_components() -> None:
    full_cfg = {
        "architectures": ["Glm5NextForConditionalGeneration"],
        "text_config": {
            "hidden_size": 4096,
            "num_hidden_layers": 45,
            "first_k_dense_replace": 3,
            "layer_types": (["linear_attention"] * 3 + ["deepseek_sparse_attention"]) * 11 + ["linear_attention"],
            "mlp_layer_types": ["dense"] * 3 + ["sparse"] * 42,
            "indexer_types": ["full"] * 45,
            "linear_attn_config": {
                "num_heads": 64,
                "head_dim": 128,
                "kda_layers": [],
                "full_attn_layers": [],
            },
            "n_routed_experts": 288,
            "num_experts_per_tok": 8,
            "num_nextn_predict_layers": 1,
        },
        "vision_config": {"depth": 24, "hidden_size": 1024, "out_hidden_size": 4096},
    }
    mini = build_mini_config(full_cfg, num_routed_experts=16, vision_depth=2)
    text = mini["text_config"]
    assert text["hidden_size"] == 4096
    assert text["num_hidden_layers"] == 4
    assert text["first_k_dense_replace"] == 1
    assert text["layer_types"] == [
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "deepseek_sparse_attention",
    ]
    assert text["mlp_layer_types"] == ["dense", "sparse", "sparse", "sparse"]
    assert text["indexer_types"] == ["full"] * 4
    assert text["linear_attn_config"]["kda_layers"] == [0, 1, 2]
    assert text["linear_attn_config"]["full_attn_layers"] == [3]
    assert text["n_routed_experts"] == 16
    assert text["num_nextn_predict_layers"] == 1
    assert mini["vision_config"]["depth"] == 2


def test_glm_raw_inference_and_eval_without_xtuner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hidden_size = 16
    export_dir = tmp_path / "hf-1"
    export_dir.mkdir()
    _write_tiny_encoder_package(export_dir / "encoder")

    proj_spec = {
        "kind": "atom",
        "feature_dim": 16,
        "tokens": None,
        "hidden_dim": 8,
        "index_dim": 2,
        "max_atoms": 64,
    }
    proj = projector.build(proj_spec, hidden_size)
    save_file(
        {k: v.detach().cpu().contiguous() for k, v in proj.state_dict().items()},
        str(export_dir / "projector.safetensors"),
    )
    (export_dir / "config.json").write_text(
        json.dumps(
            {
                "component_type": "scientific_projector",
                "task": "timeseries/scits-understanding",
                "weights": "projector.safetensors",
                "projector": proj_spec,
                "output_dim": hidden_size,
                "base_model": "zai-org/GLM-5.3-Flash-BF16",
                "prompt": PROMPT,
                "scientific_inputs": {
                    "feature_dim": 16,
                    "input_mode": "raw",
                    "encoder_package": "encoder",
                },
            }
        ),
        encoding="utf-8",
    )

    base_dir = tmp_path / "glm-base"
    base_dir.mkdir()
    save_file(
        {"model.language_model.embed_tokens.weight": torch.randn(512, hidden_size)},
        str(base_dir / "model.safetensors"),
    )
    (base_dir / "config.json").write_text(
        json.dumps({"text_config": {"eos_token_id": [2], "hidden_size": hidden_size}}),
        encoding="utf-8",
    )

    sig_path = tmp_path / "ecg.npy"
    raw_arr = np.arange(65 * 2, dtype=np.float32).reshape(65, 2) / 100.0
    np.save(sig_path, raw_arr)

    # A wheel has no repository wrapper four directories above the inference module.
    with monkeypatch.context() as patch:
        installed = tmp_path / "lib/python/site-packages/trainkit/ts_encoder/inference.py"
        patch.setattr("trainkit.ts_encoder.inference.__file__", str(installed))
        session = GlmRawTimeSeriesSession(export_dir, base_model=base_dir, device="cpu")
        assert session.projector_code == Path(projector.__file__)
        custom = tmp_path / "explicit_projector.py"
        explicit = GlmRawTimeSeriesSession(export_dir, base_model=base_dir, device="cpu", projector_code=custom)
        assert explicit.projector_code == custom
    monkeypatch.setattr(session._get_vllm_session(), "_load_tokenizer", lambda: Tokenizer())
    body = session.vllm_request_body(sig_path, question="Classify this segment.", max_tokens=32, temperature=0.0)
    assert body["stop_token_ids"] == [2]
    decoded = torch.load(io.BytesIO(base64.b64decode(body["prompt_embeds"])), weights_only=True)
    assert decoded.shape[1] == hidden_size

    data_dir = tmp_path / "bench"
    data_dir.mkdir()
    (data_dir / "STEAD.jsonl").write_text(
        json.dumps(
            {
                "id": "row-0",
                "uid": "uid-0",
                "dataset_name": "STEAD",
                "ts_path": str(sig_path),
                "sr": 100.0,
                "task": "detection",
                "scene": "seismic",
                "conversations": [
                    {"from": "human", "value": "Is there an earthquake?"},
                    {"from": "gpt", "value": "No event detected."},
                ],
                "gt_result": {"gt_class": {"default": "false"}},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    class _StubTokenizer(Tokenizer):
        def batch_decode(self, tokens: Any, **kwargs: Any) -> list[str]:
            return ["thinking</think>No event detected." for _ in range(len(tokens))]

    class _StubHFModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(512, hidden_size)

        def get_input_embeddings(self) -> torch.nn.Module:
            return self.emb

        def generate(self, input_ids: torch.Tensor, inputs_embeds: torch.Tensor, **kwargs: Any) -> torch.Tensor:
            extra = torch.full((input_ids.shape[0], 2), 2, dtype=torch.long, device=input_ids.device)
            return torch.cat([input_ids, extra], dim=1)

    monkeypatch.setattr(eval_glm_mod, "_load_hf_model", lambda *args, **kwargs: (_StubTokenizer(), _StubHFModel(), [2]))
    out_hf = tmp_path / "preds-hf"
    eval_glm_mod.main(
        [
            "--checkpoint",
            str(export_dir),
            "--data-file-folder",
            str(data_dir),
            "--output-folder",
            str(out_hf),
            "--backend",
            "hf",
            "--model-path",
            str(base_dir),
            "--batch-size",
            "2",
            "--num-workers",
            "0",
            "--max-new-tokens",
            "8",
            "--device",
            "cpu",
        ]
    )
    hf_rows = [
        json.loads(line)
        for line in (out_hf / "STEAD.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(hf_rows) == 1 and hf_rows[0]["generated_text"] == "No event detected."

    from evalkit.glm_prompt_embeds import GlmProjectorSession

    monkeypatch.setattr(GlmProjectorSession, "_load_tokenizer", lambda self: Tokenizer())
    monkeypatch.setattr(
        eval_glm_mod.generation,
        "completion",
        lambda api_base, body, timeout: {"status": "ok", "content": "</think>No event detected."},
    )
    out_vllm = tmp_path / "preds-vllm"
    eval_glm_mod.main(
        [
            "--checkpoint",
            str(export_dir),
            "--data-file-folder",
            str(data_dir),
            "--output-folder",
            str(out_vllm),
            "--backend",
            "vllm",
            "--model-path",
            str(base_dir),
            "--api-base",
            "http://127.0.0.1:8000/v1",
            "--served-model",
            "glm53-mini",
            "--num-workers",
            "2",
            "--max-new-tokens",
            "8",
            "--device",
            "cpu",
        ]
    )
    vllm_rows = [
        json.loads(line) for line in (out_vllm / "STEAD.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    assert len(vllm_rows) == 1 and vllm_rows[0]["generated_text"] == "No event detected."


def test_classification_eval_single_choice_longest_first_and_multilabel_list() -> None:
    single_en = [
        {
            "generated_text": "The segment is abnormal due to abrupt amplitude spikes.",
            "gt_result": {"gt_class": {"default": "abnormal"}},
        },
        {
            "generated_text": "The segment remains normal across the observation window.",
            "gt_result": {"gt_class": {"default": "normal"}},
        },
    ]
    res_en = classification_eval(single_en)
    assert res_en["accuracy"] == pytest.approx(1.0)
    assert res_en["uar"] == pytest.approx(1.0)
    assert res_en["f1_score"] == pytest.approx(1.0)

    single_zh = [
        {
            "generated_text": "该段生理信号表现为非正常波动。",
            "gt_result": {"gt_class": {"default": "非正常"}},
        },
        {
            "generated_text": "该段生理信号整体正常。",
            "gt_result": {"gt_class": {"default": "正常"}},
        },
    ]
    res_zh = classification_eval(single_zh)
    assert res_zh["accuracy"] == pytest.approx(1.0)
    assert res_zh["uar"] == pytest.approx(1.0)
    assert res_zh["f1_score"] == pytest.approx(1.0)

    # Multi-label list gt_class preserves direct substring matching without blanking shorter labels.
    multilabel_rows = [
        {
            "generated_text": "Detected phase code modulation.",
            "gt_result": {"gt_class": {"default": ["code", "phase code"]}},
        },
        {
            "generated_text": "Detected code modulation.",
            "gt_result": {"gt_class": {"default": ["code"]}},
        },
    ]
    res_multi = classification_eval(multilabel_rows)
    assert res_multi["accuracy"] == pytest.approx(1.0)
    assert res_multi["uar"] == pytest.approx(1.0)
    assert res_multi["f1_score"] == pytest.approx(1.0)


def _load_data_raw_module(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Import trainkit.xtuner_ext.data_raw using real xtuner when installed, or CPU stubs in CI."""
    if importlib.util.find_spec("xtuner") is not None:
        return importlib.import_module("trainkit.xtuner_ext.data_raw")

    def stub(name: str, **attrs: Any) -> None:
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)

    class _CachableTokenizeFunction:
        def __class_getitem__(cls, _item: Any) -> type:
            return cls

        def __init__(self, tokenizer: Any) -> None:
            self.tokenizer = tokenizer
            self.state = "runtime"

        def set_state(self, state: str) -> None:
            self.state = state

    def _with_proxy_attention_flops(fn: Any) -> Any:
        @functools.wraps(fn)
        def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            out = fn(self, *args, **kwargs)
            if isinstance(out, dict) and "num_tokens" in out:
                out.setdefault("proxy_attn_flops", float(out["num_tokens"] ** 2))
            return out

        return wrapper

    if importlib.util.find_spec("cyclopts") is None:
        stub("cyclopts", Parameter=lambda *args, **kwargs: None)
    if importlib.util.find_spec("pydantic") is None:
        stub("pydantic", BaseModel=type("BaseModel", (), {}), ConfigDict=lambda **kwargs: dict(kwargs))
    stub("xtuner")
    stub("xtuner.v1")
    stub("xtuner.v1.datasets")
    stub("xtuner.v1.datasets.data_item", CacheItem=dict, Glm53VLDataItem=dict)
    stub(
        "xtuner.v1.datasets.utils",
        CachableTokenizeFunction=_CachableTokenizeFunction,
        tokenizer_xxhash=lambda _tokenizer: "0" * 32,
        with_proxy_attention_flops=_with_proxy_attention_flops,
    )
    stub("trainkit.xtuner_ext.data", PAYLOAD_MODALITY=1)

    spec = importlib.util.find_spec("trainkit.xtuner_ext.data_raw")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_raw_tokenize_cache_fast_path_skips_disk_and_validates_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from trainkit.ts_encoder import signals as signals_mod

    data_raw_mod = _load_data_raw_module(monkeypatch)
    SciTSRawTokenizeFunction = data_raw_mod.SciTSRawTokenizeFunction

    encoder_package = tmp_path / "encoder"
    _write_tiny_encoder_package(encoder_package)
    ts_root = tmp_path / "signals"
    ts_root.mkdir()
    np.save(ts_root / "ecg.npy", np.arange(65 * 2, dtype=np.float32).reshape(65, 2) / 100.0)
    source_jsonl = tmp_path / "train_understanding_en.jsonl"
    source_jsonl.write_text(
        json.dumps(_legacy_record(f"{LEGACY_ROOT}/ecg.npy")) + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "raw-export"
    build_scits_raw(
        [
            "--input",
            str(source_jsonl),
            "--output",
            str(output),
            "--time-series-root",
            str(ts_root),
            "--legacy-ts-root",
            LEGACY_ROOT,
            "--encoder-package",
            str(encoder_package),
            "--num-samples",
            "1",
            "--workers",
            "1",
        ]
    )
    row = json.loads((output / "train_understanding_en.jsonl").read_text(encoding="utf-8"))
    fn = SciTSRawTokenizeFunction(Tokenizer(), output / "dataset.json", PROMPT, tokenizer_hash="deadbeefcafebabe")

    runtime_item = fn(row)
    assert runtime_item["num_imgs"] == [1]
    assert runtime_item["raw_values"].dtype == torch.float32

    def _forbid_disk_read(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("load_signal should not be called while building tokenizer cache")

    monkeypatch.setattr(signals_mod, "load_signal", _forbid_disk_read)
    fn.set_state("cache")
    cache_item = fn(row)
    assert cache_item["num_tokens"] == runtime_item["num_tokens"]
    assert cache_item["num_img_tokens"] == runtime_item["num_img_tokens"]
    assert "proxy_attn_flops" in cache_item and cache_item["proxy_attn_flops"] >= 0

    for bad_patch in (
        {"num_encoder_states": row["num_encoder_states"] + 1},
        {"raw_length": 0},
        {"source_raw_length": row["raw_length"] - 1},
        {"source_raw_length": row["raw_length"] + 1},
        {"raw_length": fn.max_time_points + 1, "source_raw_length": fn.max_time_points + 1},
        {"channels": 0},
    ):
        with pytest.raises(ValueError, match="raw metadata does not match"):
            fn({**row, **bad_patch})
