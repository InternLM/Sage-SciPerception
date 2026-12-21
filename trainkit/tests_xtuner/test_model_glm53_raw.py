"""CPU/Gloo tests for GLM-5.3-Flash pure-raw joint training, SP raw context, inference and mini-QA config."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import runpy
from typing import Any

from fixtures import PROMPT, Tokenizer
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import save_file  # noqa: E402
from test_model_qwen3 import _settings  # noqa: E402
from test_scits_raw import full_tensor, write_encoder_package, write_raw  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.distributed.checkpoint as dcp  # noqa: E402
from torch.distributed.checkpoint.state_dict import (  # noqa: E402
    StateDictOptions,
    get_model_state_dict,
    get_optimizer_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
)
from torch.distributed.tensor import DTensor  # noqa: E402
from xtuner.v1.config import FSDPConfig  # noqa: E402
from xtuner.v1.data_proto import SequenceContext  # noqa: E402
from xtuner.v1.loss import CELossConfig  # noqa: E402
from xtuner.v1.model.compose.glm53.glm53_config import (  # noqa: E402
    Glm53BaseConfig,
    Glm53ProjectorConfig,
    Glm53VisionConfig,
)
from xtuner.v1.model.moe.glm53.glm53 import Glm53TextMoEConfig  # noqa: E402
from xtuner.v1.model.moe.glm53.nope_dsa_mla import NoPEDSAMLAConfig  # noqa: E402
from xtuner.v1.module.attention.kda import KDAConfig  # noqa: E402
from xtuner.v1.module.decoder_layer.mhc import MHCConfig  # noqa: E402
from xtuner.v1.module.mtp import MTPConfig  # noqa: E402
from xtuner.v1.module.router.noaux_router import NoAuxRouterConfig  # noqa: E402

from tools.build_mini_glm53_qa_checkpoint import build_mini_config  # noqa: E402
from trainkit.ts_encoder.encoder import TimeSeriesEncoder, load_encoder_package  # noqa: E402
from trainkit.ts_encoder.inference import GlmRawTimeSeriesSession  # noqa: E402
from trainkit.xtuner_ext.collator import SciRawSequenceContext  # noqa: E402
from trainkit.xtuner_ext.data import PAYLOAD_MODALITY  # noqa: E402
from trainkit.xtuner_ext.model import (  # noqa: E402
    UNUSED_TS_ENCODER_PARAMETERS,
    SciGlm53,
    SciGlm53Config,
)
from trainkit.xtuner_ext.optim import SciTSMuonConfig  # noqa: E402
from trainkit.xtuner_ext.projector_blocks import whole  # noqa: E402

HIDDEN_SIZE = 16


@pytest.fixture(autouse=True)
def _xtuner_cpu_memory_profiling(monkeypatch: pytest.MonkeyPatch) -> None:
    if not hasattr(torch.cpu, "reset_peak_memory_stats"):
        monkeypatch.setattr(torch.cpu, "reset_peak_memory_stats", lambda: None, raising=False)
    if not hasattr(torch.cpu, "max_memory_allocated"):
        monkeypatch.setattr(torch.cpu, "max_memory_allocated", lambda: 0, raising=False)
    if not torch.cuda.is_available():
        monkeypatch.setattr(torch.accelerator, "synchronize", lambda device=None: None)
        monkeypatch.setattr(torch.cuda, "Stream", lambda *args, **kwargs: None)


def _tiny_glm53_base_config(
    *,
    dense_only: bool = True,
    num_attention_heads: int = 2,
) -> Glm53BaseConfig:
    return Glm53BaseConfig(
        vision_config=Glm53VisionConfig(
            in_channels=3,
            depth=1,
            hidden_size=16,
            num_heads=2,
            intermediate_size=32,
            patch_size=2,
            temporal_patch_size=2,
            spatial_merge_size=2,
            attn_impl="eager_attention",
        ),
        projector_config=Glm53ProjectorConfig(
            vision_hidden_size=16,
            out_hidden_size=HIDDEN_SIZE,
            spatial_merge_size=2,
            projection_intermediate_size=32,
        ),
        text_config=Glm53TextMoEConfig(
            vocab_size=512,
            max_position_embeddings=64,
            pad_token_id=0,
            eos_token_id=2,
            hf_eos_token_id=[2],
            num_hidden_layers=2,
            first_k_dense_replace=2 if dense_only else 1,
            hidden_size=HIDDEN_SIZE,
            intermediate_size=32,
            moe_intermediate_size=16,
            n_routed_experts=4,
            n_shared_experts=1,
            num_experts_per_tok=2,
            router=NoAuxRouterConfig(
                n_group=1,
                topk_group=1,
                scoring_func="sigmoid",
                norm_topk_prob=True,
                router_scaling_factor=1.0,
            ),
            attention=NoPEDSAMLAConfig(
                num_attention_heads=num_attention_heads,
                head_dim=8,
                kv_lora_rank=8,
                q_lora_rank=8,
                qk_rope_head_dim=0,
                qk_nope_head_dim=8,
                v_head_dim=8,
                index_topk=8,
                index_head_dim=8,
                index_n_heads=2,
                index_kpool=2,
                sparse_mla_backend="torch",
                indexer_backend="torch",
            ),
            linear_attention=KDAConfig(num_heads=2, head_dim=8, gate_lower_bound=-5.0),
            glm53_layer_types=["deepseek_sparse_attention", "deepseek_sparse_attention"],
            mhc=MHCConfig(hc_mult=2, hc_eps=1e-6, hc_sinkhorn_iters=2),
            num_nextn_predict_layers=0 if dense_only else 1,
            mtp_config=(
                None
                if dense_only
                else MTPConfig(
                    num_layers=1,
                    share_weights=True,
                    loss_type="ce",
                    loss_scaling_factor=0.1,
                    detach_mtp_inputs=False,
                    detach_mtp_lm_head_weight=False,
                )
            ),
            dispatcher=None,
            ep_size=1,
            compile_cfg=False,
            float8_cfg=None,
            freeze_routers=True,
        ),
        freeze_vision=True,
        freeze_projector=True,
        freeze_language=True,
    )


def _glm_raw_model(
    package: Path | None,
    tmp_path: Path,
    train_encoder: bool,
    *,
    dense_only: bool = True,
) -> SciGlm53:
    settings = _settings(tmp_path / "unused.safetensors")
    settings.spec = {**settings.spec, "feature_dim": 16, "max_atoms": 64}
    settings.export["projector"] = settings.spec
    settings.export["base_model"] = "zai-org/GLM-5.3-Flash-BF16"
    settings.export["scientific_inputs"] = {"feature_dim": 16}
    base = _tiny_glm53_base_config(dense_only=dense_only)
    config = SciGlm53Config(
        **{name: getattr(base, name) for name in type(base).model_fields},
        sci_projector=settings,
        ts_encoder_package=package,
        ts_encoder_train=train_encoder,
    )
    model = config.build()
    if dense_only:
        # CPU tests use dense_only layers because XTuner has no CPU MoE permute/group_gemm kernel.
        model.language_model.aux_loss.finalize = lambda **kwargs: (None, None, torch.zeros((1, 4)))  # type: ignore[method-assign]
    return model


def _write_tiny_glm_checkpoint(directory: Path, *, dense_only: bool = True) -> Path:
    directory.mkdir(exist_ok=True)
    torch.manual_seed(2026)
    base = _tiny_glm53_base_config(dense_only=dense_only).build()
    state: dict[str, torch.Tensor] = {}

    for sub in (base.language_model, base.vision_tower, base.multi_modal_projector):
        for name, tensor in sub.state_dict().items():
            hf_keys = sub.to_hf_key_list(name)
            t = tensor.detach().cpu().contiguous()
            if len(hf_keys) == 1:
                state[hf_keys[0]] = t
            elif "fused_w1w3.weight" in name:
                n_exp = base.config.text_config.n_routed_experts
                chunks = t.chunk(n_exp * 2, dim=0)
                for key, chunk in zip(hf_keys, chunks, strict=True):
                    state[key] = chunk.contiguous()
            elif "fused_w2.weight" in name:
                n_exp = base.config.text_config.n_routed_experts
                chunks = t.chunk(n_exp, dim=0)
                for key, chunk in zip(hf_keys, chunks, strict=True):
                    state[key] = chunk.contiguous()
            else:
                raise AssertionError(f"Unexpected multi-key tensor: {name} -> {hf_keys}")

    shard_name = "model.safetensors"
    save_file(state, str(directory / shard_name))
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {k: shard_name for k in sorted(state)}}, indent=2),
        encoding="utf-8",
    )
    (directory / "config.json").write_text(
        json.dumps({"text_config": {"eos_token_id": [2], "hidden_size": HIDDEN_SIZE}}, indent=2),
        encoding="utf-8",
    )
    return directory


def _raw_context(encoder: TimeSeriesEncoder, signals: list[torch.Tensor]) -> SciRawSequenceContext:
    counts = encoder.output_lengths([signal.shape[0] for signal in signals])
    ids = torch.tensor([[1] + [4] * sum(counts) + [5, 6, 2]], dtype=torch.long)
    ctx = SequenceContext.from_input_ids((ids[:, :-1],), device="cpu")
    ctx.mm_token_type_ids = torch.tensor(
        [[0] + [PAYLOAD_MODALITY] * sum(counts) + [0, 0]], dtype=torch.long
    )
    ctx.num_img_tokens = [counts]
    return SciRawSequenceContext.from_sequence_context(ctx, signals)


def _lm_loss(ctx: SequenceContext) -> dict[str, Any]:
    shifted = torch.full_like(ctx.input_ids, -100)
    shifted[:, -2:] = torch.tensor([[6, 2]], dtype=torch.long)
    loss_cfg = CELossConfig(mode="eager")
    loss_ctx = loss_cfg.build(data={"shifted_labels": shifted}, sp_mesh=None)
    return {"lm": loss_cfg.loss_ctx_cls.build_batches([loss_ctx])[0]}


def test_raw_sequence_context_preserves_signals_across_copy_and_sp_split(monkeypatch: pytest.MonkeyPatch) -> None:
    signals = [torch.randn(10, 2), torch.randn(7, 1)]
    ids = torch.tensor([[1, 4, 4, 5, 6, 7]], dtype=torch.long)
    base = SequenceContext.from_input_ids((ids,), device="cpu")
    base.mm_token_type_ids = torch.tensor([[0, PAYLOAD_MODALITY, PAYLOAD_MODALITY, 0, 0, 0]], dtype=torch.long)
    base.num_img_tokens = [[1], [1]]
    raw_ctx = SciRawSequenceContext.from_sequence_context(base, signals)

    copied = raw_ctx.copy(input_ids=None)
    assert isinstance(copied, SciRawSequenceContext)
    assert copied.raw_signals is signals

    class _FakeSPMesh:
        def size(self) -> int:
            return 2

        def get_local_rank(self) -> int:
            return 1

        def get_group(self) -> Any:
            return "fake-sp-group"

    monkeypatch.setattr(dist, "get_rank", lambda group=None: 1)
    split_ctx = raw_ctx.split(sequence_parallel_mesh=_FakeSPMesh())
    assert isinstance(split_ctx, SciRawSequenceContext)
    assert split_ctx.raw_signals is signals
    assert split_ctx.input_ids.shape == (1, 3)
    assert split_ctx.mm_token_type_ids.shape == (1, 3)
    assert int((split_ctx.mm_token_type_ids == PAYLOAD_MODALITY).sum()) == 0


def test_glm53_raw_frozen_joint_zero_local_sp_and_complete_export(tmp_path: Path) -> None:
    package = tmp_path / "encoder-package"
    encoder = write_encoder_package(package)
    base_dir = _write_tiny_glm_checkpoint(tmp_path / "glm-base")

    # 1. Frozen raw encoder: gradients reach projector only.
    frozen_model = _glm_raw_model(package, tmp_path, train_encoder=False)
    frozen_model.from_hf(base_dir, strict=True)
    initial_enc = {k: v.detach().clone() for k, v in frozen_model.ts_encoder.state_dict().items()}
    ctx = _raw_context(encoder, [torch.randn(65, 2), torch.randn(7, 1)])
    out = frozen_model(ctx, _lm_loss(ctx))
    assert out.loss is not None and torch.isfinite(out.loss)
    out.loss.backward()
    assert all(p.grad is None for p in frozen_model.ts_encoder.parameters())
    assert not frozen_model.ts_encoder.training
    assert frozen_model.sci_projector.layers[1].weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in frozen_model.language_model.parameters())
    assert all(p.grad is None for p in frozen_model.vision_tower.parameters())
    assert all(p.grad is None for p in frozen_model.multi_modal_projector.parameters())
    for k, v in frozen_model.ts_encoder.state_dict().items():
        torch.testing.assert_close(v, initial_enc[k], rtol=0, atol=0)

    # 2. Joint raw training: gradients reach both encoder and projector; GLM base stays frozen; full export reloads.
    joint_model = _glm_raw_model(package, tmp_path, train_encoder=True)
    joint_model.from_hf(base_dir, strict=True)
    out2 = joint_model(ctx, _lm_loss(ctx))
    assert out2.loss is not None and torch.isfinite(out2.loss)
    out2.loss.backward()
    assert joint_model.ts_encoder.encoder.layers[0].fc1.weight.grad.abs().sum() > 0
    assert joint_model.sci_projector.layers[1].weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in joint_model.language_model.parameters())
    assert all(
        not p.requires_grad
        for name, p in joint_model.ts_encoder.named_parameters()
        if name in UNUSED_TS_ENCODER_PARAMETERS
    )

    # 3. Zero-local-placeholder SP shard keeps autograd connected without mutating inputs_embeds.
    joint_model.zero_grad(set_to_none=True)
    inputs_embeds = torch.randn(1, 3, HIDDEN_SIZE)
    payload = joint_model._raw_payload(ctx, inputs_embeds.device)
    zero_ctx = SequenceContext.from_input_ids((torch.tensor([[1, 2, 3]]),), device="cpu")
    zero_ctx.mm_token_type_ids = torch.zeros((1, 3), dtype=torch.long)

    class _MockSPMesh:
        def size(self) -> int:
            return 2

        def get_local_rank(self) -> int:
            return 1

        def get_group(self) -> Any:
            return None

    zero_ctx.sequence_parallel_mesh = _MockSPMesh()
    orig_all_gather = dist.all_gather
    try:
        # Simulate rank 0 having all payload tokens and rank 1 (local) having 0.
        rank0_mod = torch.zeros((1, payload.shape[0]), dtype=torch.long)
        rank0_mod[0, : payload.shape[0]] = PAYLOAD_MODALITY

        def _fake_all_gather(shards: list[torch.Tensor], local_t: torch.Tensor, group: Any = None) -> None:
            shards[0] = rank0_mod
            shards[1] = local_t

        dist.all_gather = _fake_all_gather  # type: ignore[assignment]
        spliced = joint_model._write_payload(inputs_embeds.clone(), zero_ctx, payload)
    finally:
        dist.all_gather = orig_all_gather  # type: ignore[assignment]
    torch.testing.assert_close(spliced, inputs_embeds, rtol=0, atol=0)
    spliced.sum().backward()
    assert joint_model.sci_projector.layers[1].weight.grad is not None
    assert joint_model.ts_encoder.encoder.layers[0].fc1.weight.grad is not None

    # 4. Complete HF export (projector + encoder) and reload parity.
    export_dir = tmp_path / "hf-3"
    joint_model.save_hf(export_dir)
    assert (export_dir / "projector.safetensors").is_file()
    reloaded = load_encoder_package(export_dir / "encoder")
    for name, tensor in reloaded.state_dict().items():
        torch.testing.assert_close(
            tensor, whole(joint_model.ts_encoder.state_dict(keep_vars=True)[name]), rtol=0, atol=0
        )
    exported_cfg = json.loads((export_dir / "config.json").read_text(encoding="utf-8"))
    assert exported_cfg["scientific_inputs"]["input_mode"] == "raw"
    assert exported_cfg["scientific_inputs"]["encoder_package"] == "encoder"
    assert exported_cfg["training"]["encoder_trainable_parameters"] > 0

    # 5. Features-only backward compatibility: exports only projector, no encoder dir.
    feat_model = _glm_raw_model(None, tmp_path, train_encoder=False)
    feat_model.from_hf(base_dir, strict=True)
    feat_export = tmp_path / "hf-feat-1"
    feat_model.save_hf(feat_export)
    assert (feat_export / "projector.safetensors").is_file()
    assert not (feat_export / "encoder").exists()


@pytest.fixture
def glm_gloo_process_group(tmp_path: Path) -> Any:
    init_file = tmp_path / "glm-gloo-init"
    init_file.touch()
    dist.init_process_group("gloo", init_method=init_file.as_uri(), rank=0, world_size=1)
    yield
    dist.destroy_process_group()


def test_glm53_raw_fully_shard_muon_and_dcp_resume(glm_gloo_process_group: Any, tmp_path: Path) -> None:
    package = tmp_path / "encoder-package"
    write_encoder_package(package)
    base_dir = _write_tiny_glm_checkpoint(tmp_path / "glm-base")

    with torch.device("meta"):
        model = _glm_raw_model(package, tmp_path, train_encoder=True)
    assert all(p.is_meta for p in model.ts_encoder.parameters())
    fsdp_cfg = FSDPConfig(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.bfloat16,
        ep_size=1,
        recompute_ratio=0,
        torch_compile=False,
    )
    model.fully_shard(fsdp_cfg)
    model.from_hf(base_dir, strict=True)

    source = load_encoder_package(package)
    embeddings = model.ts_encoder.encoder_embed.mrqformer.transformer.embeddings
    torch.testing.assert_close(
        embeddings.position_ids,
        torch.arange(max(model.ts_encoder.config.num_query_list)).expand((1, -1)),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(embeddings.token_type_ids, torch.zeros_like(embeddings.position_ids), rtol=0, atol=0)
    for parameter in model.ts_encoder.parameters():
        assert isinstance(parameter, DTensor)
        assert parameter.dtype == torch.float32
        assert len(parameter.placements) == 1

    ctx = _raw_context(source, [torch.randn(65, 2), torch.randn(7, 1)])
    out = model(ctx, _lm_loss(ctx))
    assert out.loss is not None and torch.isfinite(out.loss)
    out.loss.backward()
    assert model.ts_encoder.encoder.layers[0].fc1.weight.grad is not None

    optimizer = SciTSMuonConfig(lr=8e-6, encoder_lr=2e-6, swap_optimizer=False).build(model)
    assert {g["component"] for g in optimizer.param_groups} == {"ts_encoder", "sci_projector"}
    assert all(g["lr"] == 2e-6 for g in optimizer.param_groups if g["component"] == "ts_encoder")
    assert all(g["lr"] == 8e-6 for g in optimizer.param_groups if g["component"] == "sci_projector")
    optimizer.step()

    options = StateDictOptions(cpu_offload=True, ignore_frozen_params=True)
    saved = {
        "model": get_model_state_dict(model, options=options),
        "optimizer": get_optimizer_state_dict(model, optimizer, options=options),
    }
    checkpoint = tmp_path / "dcp"
    dcp.save(saved, checkpoint_id=checkpoint)

    with torch.device("meta"):
        restored = _glm_raw_model(package, tmp_path, train_encoder=True)
    restored.fully_shard(fsdp_cfg)
    restored.from_hf(base_dir, strict=True)
    restored_opt = SciTSMuonConfig(lr=8e-6, encoder_lr=2e-6, swap_optimizer=False).build(restored)
    loaded = {
        "model": get_model_state_dict(restored, options=options),
        "optimizer": get_optimizer_state_dict(restored, restored_opt, options=options),
    }
    dcp.load(loaded, checkpoint_id=checkpoint)
    set_options = StateDictOptions(cpu_offload=True, strict=False)
    set_model_state_dict(restored, loaded["model"], options=set_options)
    set_optimizer_state_dict(restored, restored_opt, optim_state_dict=loaded["optimizer"], options=set_options)
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            torch.testing.assert_close(
                full_tensor(parameter), full_tensor(dict(restored.named_parameters())[name]), rtol=0, atol=0
            )


def test_glm53_raw_moe_and_mtp_meta_fsdp_strict_load(glm_gloo_process_group: Any, tmp_path: Path) -> None:
    package = tmp_path / "encoder-package"
    write_encoder_package(package)
    base_dir = _write_tiny_glm_checkpoint(tmp_path / "glm-moe-base", dense_only=False)

    with torch.device("meta"):
        model = _glm_raw_model(package, tmp_path, train_encoder=True, dense_only=False)
    assert all(p.is_meta for p in model.ts_encoder.parameters())
    fsdp_cfg = FSDPConfig(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.bfloat16,
        ep_size=1,
        recompute_ratio=0,
        torch_compile=False,
    )
    model.fully_shard(fsdp_cfg)
    model.from_hf(base_dir, strict=True)

    assert all(isinstance(p, DTensor) and p.dtype == torch.float32 for p in model.ts_encoder.parameters())
    assert all(not p.requires_grad for p in model.language_model.parameters())
    assert all(not p.requires_grad for p in model.vision_tower.parameters())
    assert all(not p.requires_grad for p in model.multi_modal_projector.parameters())
    assert any(p.requires_grad for p in model.ts_encoder.parameters())
    assert any(p.requires_grad for p in model.sci_projector.parameters())

    export_dir = tmp_path / "hf-moe-1"
    model.save_hf(export_dir)
    assert (export_dir / "projector.safetensors").is_file()
    assert (export_dir / "encoder" / "model.safetensors").is_file()


def test_glm_raw_inference_session_vllm_and_hf_batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    package = tmp_path / "encoder-package"
    write_encoder_package(package)
    base_dir = _write_tiny_glm_checkpoint(tmp_path / "glm-base")
    model = _glm_raw_model(package, tmp_path, train_encoder=True)
    model.from_hf(base_dir, strict=True)
    export_dir = tmp_path / "hf-5"
    model.save_hf(export_dir)
    # Use a prompt spec matching fixtures.PROMPT so the mock Tokenizer renders cleanly.
    cfg_path = export_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["prompt"] = PROMPT
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    signal_path = tmp_path / "sample.npy"
    raw_arr = np.arange(65 * 2, dtype=np.float32).reshape(65, 2) / 1000.0
    np.save(signal_path, raw_arr)

    session = GlmRawTimeSeriesSession(export_dir, base_model=base_dir, device="cpu")
    # Patch tokenizer loading on the inner vLLM session so CPU test needs no pretrained tokenizer files.
    monkeypatch.setattr(session._get_vllm_session(), "_load_tokenizer", lambda: Tokenizer())

    body = session.vllm_request_body(signal_path, question="Classify this segment.", max_tokens=32, temperature=0.0)
    assert body["stop_token_ids"] == [2]
    assert body["max_tokens"] == 32
    decoded_embeds = torch.load(io.BytesIO(base64.b64decode(body["prompt_embeds"])), weights_only=True)
    expected_payload, lengths = session.project_signals([torch.from_numpy(raw_arr)])
    assert decoded_embeds.shape[1] == HIDDEN_SIZE
    assert decoded_embeds.shape[0] > lengths[0]

    # Native HF batch builder: left-padded variable-length prompts + spliced payload.
    embed_layer = torch.nn.Embedding(512, HIDDEN_SIZE)
    s1 = torch.from_numpy(raw_arr)
    s2 = torch.arange(7, dtype=torch.float32).reshape(7, 1) / 1000.0
    input_ids, attn_mask, inputs_embeds, width = session.build_hf_batch(
        ["Longer question here?", "Short?"],
        [s1, s2],
        Tokenizer(),
        embed_layer,
        device=torch.device("cpu"),
    )
    assert input_ids.shape == (2, width)
    assert attn_mask.shape == (2, width)
    assert inputs_embeds.shape == (2, width, HIDDEN_SIZE)
    assert attn_mask.sum().item() > 0


def test_projector_sft_recipe_raw_and_features_modes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest, _ = write_raw(tmp_path)
    proj_dir = tmp_path / "projector_cfg"
    proj_dir.mkdir()
    (proj_dir / "config.json").write_text(
        json.dumps(
            {
                "component_type": "scientific_projector",
                "task": "timeseries/scits-understanding",
                "weights": "projector.safetensors",
                "projector": {
                    "kind": "atom",
                    "feature_dim": 16,
                    "tokens": None,
                    "hidden_dim": 8,
                    "index_dim": 2,
                    "max_atoms": 64,
                },
                "output_dim": HIDDEN_SIZE,
                "base_model": "zai-org/GLM-5.3-Flash-BF16",
                "prompt": PROMPT,
                "scientific_inputs": {"feature_dim": 16},
            }
        ),
        encoding="utf-8",
    )
    model_dir = _write_tiny_glm_checkpoint(tmp_path / "glm-model")

    # Monkeypatch SciGlm53Config.from_hf to return a 64-head tiny config (matches flash_mla_cudnn validator).
    def _fake_from_hf(cls: type[SciGlm53Config], hf_path: Any, sci_projector: Any = None) -> SciGlm53Config:
        tiny = _tiny_glm53_base_config(dense_only=False, num_attention_heads=64)
        return cls(
            **{name: getattr(tiny, name) for name in type(tiny).model_fields},
            sci_projector=sci_projector,
        )

    monkeypatch.setattr(SciGlm53Config, "from_hf", classmethod(_fake_from_hf))

    recipe = Path(__file__).parents[1] / "recipes" / "projector_sft.py"
    env = {
        "SCIP_MODEL_PATH": str(model_dir),
        "SCIP_MANIFEST": str(manifest),
        "SCIP_PROJECTOR": str(proj_dir),
        "SCIP_PROJECTOR_INIT": "random",
        "SCIP_PROJECTOR_SEED": "20261202",
        "SCIP_INPUT_MODE": "raw",
        "SCIP_TRAIN_ENCODER": "1",
        "SCIP_PACK_MAX_LENGTH": "512",
        "SCIP_GLOBAL_BATCH_SIZE": "2",
        "SCIP_SP_SIZE": "2",
        "SCIP_EP_SIZE": "2",
        "SCIP_LR": "5e-5",
        "SCIP_ENCODER_LR": "2e-5",
        "SCIP_LR_TYPE": "cosine",
        "SCIP_LR_MIN": "5e-6",
        "SCIP_WARMUP_RATIO": "0.05",
        "SCIP_CHECKPOINT_INTERVAL": "2",
        "SCIP_CHECKPOINT_MAXKEEP": "1",
        "SCIP_STOP_AFTER_CHECKPOINT": "2",
        "SCIP_HF_INTERVAL": "2",
        "SCIP_TOTAL_STEP": "4",
        "XTUNER_WORK_DIR": str(tmp_path / "work"),
    }
    for key, val in env.items():
        monkeypatch.setenv(key, val)

    ns = runpy.run_path(str(recipe))
    trainer = ns["trainer"]
    assert trainer.model_cfg.ts_encoder_package is not None
    assert trainer.model_cfg.ts_encoder_train is True
    assert trainer.model_cfg.text_config.dispatcher == "deepep"
    assert trainer.model_cfg.text_config.attention.indexer_backend == "tilelang_deepselect"
    assert trainer.model_cfg.text_config.attention.sparse_mla_backend == "flash_mla_cudnn"
    assert trainer.sp_size == 2
    assert trainer.model_cfg.text_config.ep_size == 2
    assert trainer.optim_cfg.lr == 5e-5
    assert trainer.optim_cfg.encoder_lr == 2e-5
    assert trainer.lr_cfg.lr_type == "cosine"
    assert trainer.lr_cfg.lr_min == 5e-6
    assert trainer.checkpoint_maxkeep == 1
    assert trainer.async_hf_export is False
    assert trainer.total_step == 4 and trainer.total_epoch is None
    assert trainer.hooks_config.after_save_dcp is not None

    # Backward compatibility: default features mode still works and rejects SCIP_TRAIN_ENCODER=1.
    feat_root = tmp_path / "feat_dataset"
    feat_root.mkdir()
    np.save(feat_root / "nodes.npy", np.zeros((4, 16), dtype=np.float32))
    np.save(feat_root / "offsets.npy", np.array([0, 4], dtype=np.int64))
    (feat_root / "features.json").write_text(
        json.dumps({"feature_dim": 16, "encoder": "stub", "generator": "stub"}),
        encoding="utf-8",
    )
    (feat_root / "train.jsonl").write_text(
        json.dumps({"question": "Q", "answer": "A", "array_index": [0]}) + "\n",
        encoding="utf-8",
    )
    feat_manifest = feat_root / "dataset.json"
    feat_manifest.write_text(
        json.dumps(
            {
                "schema": "sage-training-data-v1",
                "revision": "feat-test",
                "features": "features.json",
                "splits": {"train": ["train.jsonl"]},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("SCIP_MANIFEST", str(feat_manifest))
    monkeypatch.setenv("SCIP_INPUT_MODE", "features")
    with pytest.raises(ValueError, match="pure raw mode"):
        runpy.run_path(str(recipe))
    monkeypatch.setenv("SCIP_TRAIN_ENCODER", "0")
    monkeypatch.delenv("SCIP_STOP_AFTER_CHECKPOINT")
    feat_ns = runpy.run_path(str(recipe))
    feat_trainer = feat_ns["trainer"]
    assert feat_trainer.model_cfg.ts_encoder_package is None
    assert feat_trainer.model_cfg.ts_encoder_train is False
    assert feat_trainer.model_cfg.sci_projector.provenance["input_mode"] == "features"
    assert feat_trainer.hooks_config.after_save_dcp is None

    # Upstream compatibility: SCIP_FP8_EXPERTS + SCIP_INPUT_MODE=raw compose cleanly.
    fp8_dir = tmp_path / "glm-fp8-experts"
    fp8_dir.mkdir()
    monkeypatch.setenv("SCIP_MANIFEST", str(manifest))
    monkeypatch.setenv("SCIP_INPUT_MODE", "raw")
    monkeypatch.setenv("SCIP_TRAIN_ENCODER", "1")
    monkeypatch.setenv("SCIP_EP_SIZE", "8")
    monkeypatch.setenv("SCIP_FP8_EXPERTS", str(fp8_dir))
    fp8_ns = runpy.run_path(str(recipe))
    fp8_trainer = fp8_ns["trainer"]
    assert fp8_trainer.model_cfg.fp8_expert_checkpoint == fp8_dir.resolve()
    assert fp8_trainer.model_cfg.ts_encoder_package is not None
    assert fp8_trainer.model_cfg.ts_encoder_train is True
    assert fp8_trainer.model_cfg.text_config.float8_cfg is None
    assert isinstance(fp8_trainer.model_cfg.text_config.compile_cfg, dict)
    assert fp8_trainer.model_cfg.sci_projector.provenance["fp8_expert_revision"] == fp8_dir.name


@pytest.mark.parametrize("train_encoder", [False, True])
def test_glm53_raw_compatible_with_frozen_fp8_experts(tmp_path: Path, train_encoder: bool) -> None:
    from trainkit.xtuner_ext.frozen_fp8 import FrozenExperts

    package = tmp_path / "encoder-package"
    write_encoder_package(package)
    fp8_dir = tmp_path / "fp8-experts"
    fp8_dir.mkdir()

    settings = _settings(tmp_path / "unused.safetensors")
    settings.spec = {**settings.spec, "feature_dim": 16, "max_atoms": 64}
    settings.export["projector"] = settings.spec
    settings.export["base_model"] = "zai-org/GLM-5.3-Flash-BF16"
    settings.export["scientific_inputs"] = {"feature_dim": 16}

    base = _tiny_glm53_base_config(dense_only=False)
    config = SciGlm53Config(
        **{name: getattr(base, name) for name in type(base).model_fields},
        sci_projector=settings,
        ts_encoder_package=package,
        ts_encoder_train=train_encoder,
        fp8_expert_checkpoint=fp8_dir,
    )
    # Guard check: config.build() requires an initialized 8-rank EP8 group for frozen FP8 experts.
    with pytest.raises(ValueError, match="frozen FP8 experts require one EP8 group"):
        config.build()

    # Construct SciGlm53 directly to exercise real replace_experts + bf16_frozen_weights + raw ts_encoder on CPU.
    model = SciGlm53(config)
    assert model._frozen_experts and all(isinstance(exp, FrozenExperts) for exp in model._frozen_experts)
    # Frozen GLM base weights are converted to BF16 by bf16_frozen_weights.
    assert model.language_model.embed_tokens.weight.dtype == torch.bfloat16
    assert not model.language_model.embed_tokens.weight.requires_grad
    # Projector and raw TS encoder stay strictly FP32 in both frozen and joint modes.
    assert all(p.dtype == torch.float32 for p in model.sci_projector.parameters())
    assert model.ts_encoder is not None
    assert all(p.dtype == torch.float32 for p in model.ts_encoder.parameters())
    if train_encoder:
        assert any(p.requires_grad for p in model.ts_encoder.parameters())
        assert all(
            not p.requires_grad
            for name, p in model.ts_encoder.named_parameters()
            if name in UNUSED_TS_ENCODER_PARAMETERS
        )
    else:
        assert all(not p.requires_grad for p in model.ts_encoder.parameters())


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


def test_eval_scits_glm53_checkpoint_hf_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import tools.eval_scits_glm53_checkpoint as eval_mod

    package = tmp_path / "encoder-package"
    write_encoder_package(package)
    base_dir = _write_tiny_glm_checkpoint(tmp_path / "glm-base")
    model = _glm_raw_model(package, tmp_path, train_encoder=True)
    model.from_hf(base_dir, strict=True)
    export_dir = tmp_path / "hf-7"
    model.save_hf(export_dir)
    cfg_path = export_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["prompt"] = PROMPT
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    sig_path = tmp_path / "ecg.npy"
    np.save(sig_path, np.arange(65 * 2, dtype=np.float32).reshape(65, 2) / 100.0)
    data_dir = tmp_path / "bench"
    data_dir.mkdir()
    sample = {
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
    (data_dir / "STEAD.jsonl").write_text(json.dumps(sample) + "\n", encoding="utf-8")

    class _StubTokenizer(Tokenizer):
        def batch_decode(self, tokens: Any, **kwargs: Any) -> list[str]:
            return ["thinking trace</think>No event detected." for _ in range(len(tokens))]

    class _StubHFModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(512, HIDDEN_SIZE)

        def get_input_embeddings(self) -> torch.nn.Module:
            return self.emb

        def generate(self, input_ids: torch.Tensor, inputs_embeds: torch.Tensor, **kwargs: Any) -> torch.Tensor:
            assert input_ids.shape[:2] == inputs_embeds.shape[:2]
            extra = torch.full((input_ids.shape[0], 3), 2, dtype=torch.long, device=input_ids.device)
            return torch.cat([input_ids, extra], dim=1)

    monkeypatch.setattr(eval_mod, "_load_hf_model", lambda *args, **kwargs: (_StubTokenizer(), _StubHFModel(), [2]))

    out_dir = tmp_path / "preds"
    eval_mod.main(
        [
            "--checkpoint",
            str(export_dir),
            "--data-file-folder",
            str(data_dir),
            "--output-folder",
            str(out_dir),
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
    out_file = out_dir / "STEAD.jsonl"
    assert out_file.is_file()
    rows = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 1
    assert rows[0]["generated_text"] == "No event detected."
    assert rows[0]["uid"] == "uid-0"
    assert rows[0]["dataset_name"] == "STEAD"

    # Also verify --backend vllm path (using evalkit.generation.completion's `content` key + </think> stripping).
    from evalkit.glm_prompt_embeds import GlmProjectorSession

    monkeypatch.setattr(GlmProjectorSession, "_load_tokenizer", lambda self: Tokenizer())
    monkeypatch.setattr(
        eval_mod.generation,
        "completion",
        lambda api_base, body, timeout: {"status": "ok", "content": "</think>No event detected."},
    )
    vllm_out_dir = tmp_path / "preds-vllm"
    eval_mod.main(
        [
            "--checkpoint",
            str(export_dir),
            "--data-file-folder",
            str(data_dir),
            "--output-folder",
            str(vllm_out_dir),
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
        json.loads(line)
        for line in (vllm_out_dir / "STEAD.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(vllm_rows) == 1
    assert vllm_rows[0]["generated_text"] == "No event detected."
