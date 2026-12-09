#!/usr/bin/env python3
"""Build a reduced-depth, reduced-expert GLM-5.3-Flash HF checkpoint for low-GPU QA.

Zero architectural components are omitted:
- Keeps real hidden_size=4096, real attention/head/LoRA/KDA/NoPE-DSA/KPool/mHC/FFN widths,
  real GLM-5.3-Flash tokenizer files, and real weights sliced from the full BF16 checkpoint.
- Keeps vision_tower, multi_modal_projector, embed_tokens, norm, lm_head, dense+KDA layer,
  MoE+KDA layers, MoE+NoPE-DSA layer (with full KPool indexer), and the shared MTP layer.
- Reduces only layer depth (default 4 main layers + 1 MTP layer, 2 vision blocks) and
  n_routed_experts (default 16, divisible by EP=2/4/8 and >= num_experts_per_tok=8).

This checkpoint is strictly for low-GPU pipeline QA; it is not a full 320B model.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import shutil
from typing import Any

from safetensors import safe_open
from safetensors.torch import save_file
import torch

TOKENIZER_AND_META_FILES = (
    "chat_template.jinja",
    "generation_config.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
)
# Source layer indices from the real 45+1 GLM-5.3-Flash-BF16 checkpoint:
#   0  -> dense + linear_attention (KDA) + mHC
#   4  -> sparse MoE + linear_attention (KDA) + mHC
#   5  -> sparse MoE + linear_attention (KDA) + mHC
#   3  -> sparse MoE + deepseek_sparse_attention (NoPE-DSA + KPool) + mHC
#   45 -> MTP layer (sparse MoE + NoPE-DSA + KPool + eh_proj/enorm/hnorm/shared_head.norm)
DEFAULT_MAIN_SOURCE_LAYERS = (0, 4, 5, 3)
EXPERT_KEY_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(.+)$")
LAYER_KEY_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.(.+)$")
VISION_BLOCK_RE = re.compile(r"^model\.visual\.blocks\.(\d+)\.(.+)$")


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "--source-model",
        type=Path,
        required=True,
        help="full GLM-5.3-Flash-BF16 Hugging Face checkpoint directory",
    )
    result.add_argument("--output", type=Path, required=True, help="new, non-existent mini QA model directory")
    result.add_argument("--num-routed-experts", type=int, default=16)
    result.add_argument("--vision-depth", type=int, default=2)
    result.add_argument("--shard-max-bytes", type=int, default=3_500_000_000)
    return result


def build_mini_config(
    source_config: dict[str, Any],
    *,
    source_layers: tuple[int, ...] = DEFAULT_MAIN_SOURCE_LAYERS,
    num_routed_experts: int = 16,
    vision_depth: int = 2,
) -> dict[str, Any]:
    """Produce a valid Glm5Next config with zero missing components and exact kernel widths."""
    cfg = json.loads(json.dumps(source_config))
    text = cfg["text_config"]
    vision = cfg["vision_config"]

    if num_routed_experts < int(text["num_experts_per_tok"]):
        raise ValueError(
            f"num_routed_experts ({num_routed_experts}) must be >= num_experts_per_tok ({text['num_experts_per_tok']})"
        )
    if num_routed_experts > int(text["n_routed_experts"]):
        raise ValueError(f"num_routed_experts ({num_routed_experts}) exceeds source ({text['n_routed_experts']})")
    if vision_depth <= 0 or vision_depth > int(vision["depth"]):
        raise ValueError(f"vision_depth must be in 1..{vision['depth']}, got {vision_depth}")

    orig_layer_types = text["layer_types"]
    orig_mlp_types = text["mlp_layer_types"]
    orig_indexer_types = text["indexer_types"]
    new_layer_types = [orig_layer_types[idx] for idx in source_layers]
    new_mlp_types = [orig_mlp_types[idx] for idx in source_layers]
    new_indexer_types = [orig_indexer_types[idx] for idx in source_layers]

    first_dense = 0
    for kind in new_mlp_types:
        if kind == "dense":
            first_dense += 1
        else:
            break
    if first_dense == 0 or first_dense == len(new_mlp_types):
        raise ValueError("mini QA model must include both dense and sparse MoE layers")
    if "linear_attention" not in new_layer_types or "deepseek_sparse_attention" not in new_layer_types:
        raise ValueError("mini QA model must include both linear_attention (KDA) and deepseek_sparse_attention (DSA)")
    if any(kind != "sparse" for kind in new_mlp_types[first_dense:]):
        raise ValueError("dense layers must form a contiguous prefix matching first_k_dense_replace")

    text["num_hidden_layers"] = len(source_layers)
    text["first_k_dense_replace"] = first_dense
    text["layer_types"] = new_layer_types
    text["mlp_layer_types"] = new_mlp_types
    text["indexer_types"] = new_indexer_types
    text["linear_attn_config"] = {
        **text["linear_attn_config"],
        "kda_layers": [i for i, kind in enumerate(new_layer_types) if kind == "linear_attention"],
        "full_attn_layers": [i for i, kind in enumerate(new_layer_types) if kind != "linear_attention"],
    }
    text["n_routed_experts"] = num_routed_experts
    text["num_nextn_predict_layers"] = 1
    vision["depth"] = vision_depth
    return cfg


def build_mini_checkpoint(
    source_model: Path,
    output: Path,
    *,
    source_layers: tuple[int, ...] = DEFAULT_MAIN_SOURCE_LAYERS,
    num_routed_experts: int = 16,
    vision_depth: int = 2,
    shard_max_bytes: int = 3_500_000_000,
) -> dict[str, Any]:
    source_model = Path(source_model)
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {output}")

    source_config = json.loads((source_model / "config.json").read_text(encoding="utf-8"))
    source_mtp_layer = int(source_config["text_config"]["num_hidden_layers"])
    mini_config = build_mini_config(
        source_config,
        source_layers=source_layers,
        num_routed_experts=num_routed_experts,
        vision_depth=vision_depth,
    )
    target_mtp_layer = len(source_layers)

    layer_map: dict[int, int] = {src: dst for dst, src in enumerate(source_layers)}
    layer_map[source_mtp_layer] = target_mtp_layer

    index_data = json.loads((source_model / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index_data["weight_map"]

    # Plan: source_shard -> list[(source_key, target_key, slice_rows_or_none)]
    plan_by_shard: dict[str, list[tuple[str, str, int | None]]] = defaultdict(list)
    for src_key, shard_name in sorted(weight_map.items()):
        v_match = VISION_BLOCK_RE.match(src_key)
        if v_match:
            block_idx = int(v_match.group(1))
            if block_idx < vision_depth:
                plan_by_shard[shard_name].append((src_key, src_key, None))
            continue

        e_match = EXPERT_KEY_RE.match(src_key)
        if e_match:
            src_layer = int(e_match.group(1))
            expert_idx = int(e_match.group(2))
            rest = e_match.group(3)
            if src_layer in layer_map and expert_idx < num_routed_experts:
                dst_key = f"model.language_model.layers.{layer_map[src_layer]}.mlp.experts.{expert_idx}.{rest}"
                plan_by_shard[shard_name].append((src_key, dst_key, None))
            continue

        l_match = LAYER_KEY_RE.match(src_key)
        if l_match:
            src_layer = int(l_match.group(1))
            rest = l_match.group(2)
            if src_layer in layer_map:
                dst_key = f"model.language_model.layers.{layer_map[src_layer]}.{rest}"
                slice_n = (
                    num_routed_experts
                    if rest in ("mlp.gate.weight", "mlp.gate.e_score_correction_bias")
                    else None
                )
                plan_by_shard[shard_name].append((src_key, dst_key, slice_n))
            continue

        # Non-layer weights (embed_tokens, norm, lm_head, visual patch_embed/downsample/merger/post_layernorm).
        plan_by_shard[shard_name].append((src_key, src_key, None))

    output.mkdir(parents=True, exist_ok=False)
    for filename in TOKENIZER_AND_META_FILES:
        src_file = source_model / filename
        if src_file.is_file():
            shutil.copy2(src_file, output / filename)
    (output / "config.json").write_text(json.dumps(mini_config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Stream source shards into bounded output shards to keep host RAM low.
    pending: dict[str, torch.Tensor] = {}
    pending_bytes = 0
    written_shards: list[tuple[Path, list[str]]] = []
    total_bytes = 0
    total_params = 0

    def flush_shard() -> None:
        nonlocal pending, pending_bytes
        if not pending:
            return
        shard_idx = len(written_shards) + 1
        tmp_path = output / f".tmp-shard-{shard_idx:05d}.safetensors"
        save_file(pending, str(tmp_path))
        written_shards.append((tmp_path, sorted(pending)))
        pending = {}
        pending_bytes = 0

    for shard_name, items in sorted(plan_by_shard.items()):
        with safe_open(str(source_model / shard_name), framework="pt", device="cpu") as handle:
            for src_key, dst_key, slice_n in items:
                tensor = handle.get_tensor(src_key)
                if slice_n is not None:
                    tensor = tensor[:slice_n].contiguous()
                nbytes = tensor.numel() * tensor.element_size()
                if pending and pending_bytes + nbytes > shard_max_bytes:
                    flush_shard()
                pending[dst_key] = tensor
                pending_bytes += nbytes
                total_bytes += nbytes
                total_params += tensor.numel()
    flush_shard()

    num_shards = len(written_shards)
    new_weight_map: dict[str, str] = {}
    for idx, (tmp_path, keys) in enumerate(written_shards, 1):
        final_name = f"model-{idx:05d}-of-{num_shards:05d}.safetensors"
        tmp_path.rename(output / final_name)
        for key in keys:
            new_weight_map[key] = final_name

    (output / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": total_bytes},
                "weight_map": new_weight_map,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    summary = {
        "purpose": "low-gpu-qa-checkpoint-only",
        "source_model": str(source_model.resolve()),
        "output": str(output.resolve()),
        "source_layers": list(source_layers),
        "source_mtp_layer": source_mtp_layer,
        "num_hidden_layers": len(source_layers),
        "first_k_dense_replace": mini_config["text_config"]["first_k_dense_replace"],
        "layer_types": mini_config["text_config"]["layer_types"],
        "mlp_layer_types": mini_config["text_config"]["mlp_layer_types"],
        "n_routed_experts": num_routed_experts,
        "vision_depth": vision_depth,
        "hidden_size": mini_config["text_config"]["hidden_size"],
        "num_tensors": len(new_weight_map),
        "num_shards": num_shards,
        "total_parameters": total_params,
        "total_bytes": total_bytes,
    }
    (output / "qa_manifest.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    summary = build_mini_checkpoint(
        args.source_model,
        args.output,
        num_routed_experts=args.num_routed_experts,
        vision_depth=args.vision_depth,
        shard_max_bytes=args.shard_max_bytes,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
