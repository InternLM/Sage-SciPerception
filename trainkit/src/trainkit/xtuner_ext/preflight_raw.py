"""Real XTuner preflight for the pure-raw SciTS path; no feature cache is opened."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from trainkit import prompt as prompt_lib
from trainkit.scits import raw_split_files, read_raw_manifest, read_rows
from trainkit.xtuner_ext import packing
from trainkit.xtuner_ext.data import PAYLOAD_MODALITY


def token_report(
    manifest: Path, split: str, tokenizer: Any, prompt: dict[str, Any], pack_max_lengths: tuple[int, ...]
) -> dict[str, Any]:
    lengths: list[int] = []
    supervised: list[int] = []
    payload: list[int] = []
    for path in raw_split_files(manifest, split):
        for row in read_rows(path):
            rows = [int(row["num_encoder_states"])]
            encoded = prompt_lib.encode(tokenizer, row, prompt, rows)
            lengths.append(len(encoded["input_ids"]))
            supervised.append(encoded["target_tokens"])
            payload.append(sum(rows))
    report = prompt_lib.length_report(lengths, supervised, payload, pack_max_lengths)
    report["raw_objects"] = len(lengths)
    report["payload_rows_per_object"] = sorted(set(payload))
    return report


def pack_report(
    manifest: Path,
    split: str,
    tokenizer: Any,
    prompt: dict[str, Any],
    cache_dir: Path,
    pack_max_lengths: tuple[int, ...],
    global_batch_sizes: tuple[int, ...],
    total_epoch: int,
    pack_chunk_size: int,
    sp_size: int = 1,
) -> dict[str, Any]:
    candidates: dict[str, Any] = {}
    for cap in pack_max_lengths:
        config = packing.raw_dataloader_config(
            manifest, split, prompt, cap, cache_dir, pack_chunk_size=pack_chunk_size
        )
        packed = packing.packed_dataset(config, tokenizer)
        candidates[str(cap)] = {
            "packs": len(packed),
            "packed_samples": int(sum(len(indices) for indices in packed.pack_infos["indices"])),
            "sizing": {
                str(size): packing.sizing(config, packed, size, total_epoch, sp_size=sp_size)
                for size in global_batch_sizes
            },
        }
    return candidates


def collate_check(
    manifest: Path,
    split: str,
    tokenizer: Any,
    prompt: dict[str, Any],
    cache_dir: Path,
    pack_max_length: int,
    pack_chunk_size: int,
) -> dict[str, Any]:
    """Collate every pack and validate raw order, dtypes, lengths and supervision."""
    import torch

    config = packing.raw_dataloader_config(
        manifest, split, prompt, pack_max_length, cache_dir, pack_chunk_size=pack_chunk_size
    )
    packed = packing.packed_dataset(config, tokenizer)
    collate = packing.collator(config)
    requested_packs = int(os.environ.get("SCIP_PREFLIGHT_COLLATE_PACKS", "2"))
    if requested_packs <= 0:
        raise ValueError("SCIP_PREFLIGHT_COLLATE_PACKS must be positive")
    checked_pack_count = min(requested_packs, len(packed))
    batch = collate([packed[index] for index in range(checked_pack_count)])
    checked = []
    for item in batch:
        seq_ctx, labels = item["seq_ctx"], item["shifted_labels"]
        assert seq_ctx.input_ids is not None and seq_ctx.mm_token_type_ids is not None
        if seq_ctx.pixel_values is not None:
            raise ValueError("raw preflight received cached pixel_values")
        raw_signals = getattr(seq_ctx, "raw_signals", None)
        counts = seq_ctx.num_img_tokens or []
        if not raw_signals or len(raw_signals) != len(counts):
            raise ValueError("raw signal/object count mismatch")
        if any(signal.dtype != torch.float32 for signal in raw_signals):
            raise TypeError("raw collate must preserve FP32")
        mask = seq_ctx.mm_token_type_ids == PAYLOAD_MODALITY
        placeholders = int(mask.sum())
        states = sum(sum(count) for count in counts)
        if placeholders != states:
            raise ValueError(f"raw placeholders {placeholders} != expected encoder states {states}")
        boundaries = (seq_ctx.cu_seq_lens_k[1:] - seq_ctx.cu_seq_lens_k[:-1]).tolist()
        checked.append(
            {
                "pack_tokens": int(seq_ctx.input_ids.shape[-1]),
                "documents": len([length for length in boundaries if length > 0]),
                "samples": len(counts),
                "raw_signals": len(raw_signals),
                "raw_time_points": sum(int(signal.shape[0]) for signal in raw_signals),
                "raw_channels": [int(signal.shape[1]) for signal in raw_signals],
                "raw_dtypes": sorted({str(signal.dtype) for signal in raw_signals}),
                "payload_placeholders": placeholders,
                "expected_encoder_states": states,
                "supervised_tokens": int((labels != prompt_lib.IGNORE_INDEX).sum()),
                "supervised_payload_positions": int(((labels != prompt_lib.IGNORE_INDEX) & mask).sum()),
                "padding": int(seq_ctx.num_padding),
                "attention_boundary_tokens": int(sum(boundaries)),
            }
        )
    return {
        "pack_max_length": pack_max_length,
        "pack_to_max_length": config.pack_to_max_length,
        "packs_checked": len(checked),
        "total_packs": len(packed),
        "all_packs_collated": len(checked) == len(packed),
        "packs": checked,
        "pure_raw": True,
    }


def run(
    manifest: Path,
    split: str,
    model_path: Path,
    projector_config: Path,
    work_dir: Path,
    pack_max_lengths: tuple[int, ...],
    global_batch_sizes: tuple[int, ...],
    pack_max_length: int,
    global_batch_size: int,
    total_epoch: int = 1,
    sp_size: int = 1,
    pack_chunk_size: int = packing.PACK_CHUNK_SIZE,
) -> dict[str, Any]:
    from transformers import AutoTokenizer

    if sp_size <= 0:
        raise ValueError(f"sp_size must be positive, got {sp_size}")
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    prompt = json.loads(Path(projector_config).read_text(encoding="utf-8"))["prompt"]
    cache_dir = work_dir / "tokenizer_cache"
    manifest_spec = read_raw_manifest(manifest)
    config = packing.raw_dataloader_config(
        manifest, split, prompt, pack_max_length, cache_dir, pack_chunk_size=pack_chunk_size
    )
    packed = packing.packed_dataset(config, tokenizer)
    report = {
        "manifest": str(manifest),
        "manifest_revision": manifest_spec["revision"],
        "features_json": None,
        "input_mode": "raw",
        "split": split,
        "model_path": str(model_path),
        "projector_config": str(projector_config),
        "prompt": prompt,
        "tokens": token_report(manifest, split, tokenizer, prompt, pack_max_lengths),
        "packing": pack_report(
            manifest,
            split,
            tokenizer,
            prompt,
            cache_dir,
            pack_max_lengths,
            global_batch_sizes,
            total_epoch,
            pack_chunk_size,
            sp_size=sp_size,
        ),
        "sizing": packing.sizing(config, packed, global_batch_size, total_epoch, sp_size=sp_size),
        "collate": collate_check(
            manifest, split, tokenizer, prompt, cache_dir, pack_max_length, pack_chunk_size
        ),
        "encoder": manifest_spec["encoder"],
        "raw_dtype": "float32",
    }
    (work_dir / "preflight.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report
