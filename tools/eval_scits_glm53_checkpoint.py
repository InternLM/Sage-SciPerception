#!/usr/bin/env python3
"""Generate SciTS-benchmark predictions with an exported GLM-5.3-Flash raw encoder/projector checkpoint.

Supports two backends:
- `hf`: native HuggingFace `Glm5NextForConditionalGeneration` (via `AutoModelForImageTextToText`, no remote code)
  for local/mini-GLM QA and small-scale evaluation.
- `vllm`: external vLLM server launched with `--enable-prompt-embeds`, using `GlmRawTimeSeriesSession` to encode
  raw FP32 signals online and send `prompt_embeds` completions requests.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
from typing import Any

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset

from evalkit import generation
from trainkit.ts_encoder.inference import GlmRawTimeSeriesSession, resolve_stop_token_ids
from trainkit.ts_encoder.signals import load_signal


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--checkpoint", type=Path, required=True, help="TrainKit raw hf-N export")
    result.add_argument("--data-file-folder", type=Path, required=True)
    result.add_argument("--output-folder", type=Path, required=True)
    result.add_argument("--backend", choices=("hf", "vllm"), default="hf")
    result.add_argument("--model-path", type=Path, default=None, help="local GLM-5.3-Flash base directory override")
    result.add_argument("--projector-code", type=Path, default=None, help="path to modeling_projector.py (vLLM mode)")
    result.add_argument(
        "--embedding-rows", type=Path, default=None, help="optional cached embed_tokens rows (vLLM mode)"
    )
    result.add_argument("--api-base", default=None, help="vLLM OpenAI-compatible base URL (vLLM mode)")
    result.add_argument("--served-model", default=None, help="served model name for vLLM mode")
    result.add_argument("--batch-size", type=int, default=4)
    result.add_argument("--max-new-tokens", type=int, default=200)
    result.add_argument("--num-workers", type=int, default=4)
    result.add_argument("--max-time-points", type=int, default=None)
    result.add_argument("--limit", type=int, default=None, help="optional cap on samples per JSONL file (QA smoke)")
    result.add_argument("--device", default=None, help="device override, e.g. cuda:0 or cpu")
    result.add_argument("--attn-implementation", default="sdpa", help="HF attention backend (sdpa or eager)")
    result.add_argument("--timeout", type=float, default=600.0, help="HTTP timeout in seconds (vLLM mode)")
    return result


class BenchmarkDataset(Dataset):
    """Read SciTS benchmark rows and load raw FP32 signals in DataLoader workers."""

    def __init__(self, samples: list[dict[str, Any]], max_time_points: int) -> None:
        self.samples = samples
        self.max_time_points = max_time_points

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[dict[str, Any], torch.Tensor]:
        sample = self.samples[index]
        signal = load_signal(
            sample["ts_path"],
            sampling_rate=sample.get("sr"),
            max_time_points=self.max_time_points,
        )
        if signal.values.dtype != torch.float32:
            raise TypeError(f"benchmark signal is {signal.values.dtype}, expected FP32")
        return sample, signal.values


def raw_collate(items: list[tuple[dict[str, Any], torch.Tensor]]) -> tuple[list[dict[str, Any]], list[torch.Tensor]]:
    samples, signals = zip(*items, strict=True)
    return list(samples), list(signals)


def strip_think_prefix(text: str) -> str:
    """Drop GLM `<think>` reasoning prefix when `</think>` closes the thinking span."""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[-1]
    return text.strip()


def prediction_record(sample: dict[str, Any], generated_text: str) -> dict[str, Any]:
    """Keep the exact fields consumed by `tools/compute_scits_benchmark_metrics.py`."""
    return {
        "id": sample["id"],
        "uid": sample["uid"],
        "dataset_name": sample["dataset_name"],
        "ts_path": sample["ts_path"],
        "input_text": sample["conversations"][0]["value"],
        "task": sample["task"],
        "scene": sample["scene"],
        "generated_text": strip_think_prefix(generated_text),
        "ground_truth": sample["conversations"][1]["value"],
        "gt_result": sample.get("gt_result"),
        "num_tokens": sample.get("num_ts_tokens", 0),
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def data_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(item for item in path.iterdir() if item.is_file() and item.suffix == ".jsonl")
    raise FileNotFoundError(path)


def _load_hf_model(base_model: Path, device: torch.device, attn_implementation: str) -> tuple[Any, Any, list[int]]:
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(str(base_model), local_files_only=True)
    tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        str(base_model),
        dtype=dtype,
        attn_implementation=attn_implementation,
        local_files_only=True,
    ).to(device).eval()
    stop_ids = resolve_stop_token_ids(base_model, tokenizer)
    return tokenizer, model, stop_ids


def _run_hf(args: argparse.Namespace) -> None:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1 and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend)
    if args.device is not None:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(local_rank)
    else:
        device = torch.device("cpu")

    session = GlmRawTimeSeriesSession(
        args.checkpoint,
        base_model=args.model_path,
        projector_code=args.projector_code,
        embedding_rows=args.embedding_rows,
        device=device,
        max_time_points=args.max_time_points,
    )
    tokenizer, model, stop_ids = _load_hf_model(session.base_model, device, args.attn_implementation)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else stop_ids[0]
    embed_tokens = model.get_input_embeddings()

    for data_file in data_files(args.data_file_folder):
        with data_file.open(encoding="utf-8") as handle:
            samples = [json.loads(line) for line in handle if line.strip()]
        if args.limit is not None:
            samples = samples[: args.limit]
        indexed_samples = list(enumerate(samples))
        shard = indexed_samples[rank::world_size] if world_size > 1 else indexed_samples
        dataset = BenchmarkDataset([sample for _, sample in shard], session.max_time_points)
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=raw_collate,
            pin_memory=device.type == "cuda",
            persistent_workers=args.num_workers > 0,
        )
        rank_rows: list[dict[str, Any]] = []
        offset = 0
        for batch_samples, signals in loader:
            questions = [sample["conversations"][0]["value"] for sample in batch_samples]
            input_ids, attention_mask, inputs_embeds, width = session.build_hf_batch(
                questions,
                signals,
                tokenizer,
                embed_tokens,
                device=device,
            )
            with torch.inference_mode():
                generated = model.generate(
                    input_ids=input_ids,
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    eos_token_id=stop_ids,
                    pad_token_id=int(pad_id),
                    use_cache=True,
                )
            texts = tokenizer.batch_decode(
                generated[:, width:].detach().cpu(),
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            for sample, text in zip(batch_samples, texts, strict=True):
                orig_idx = shard[offset][0]
                offset += 1
                record = prediction_record(sample, text.strip())
                rank_rows.append({"_order": orig_idx, "record": record})

        final = args.output_folder / data_file.name
        partial = args.output_folder / ".partial" / data_file.stem
        write_jsonl(partial / f"rank-{rank:04d}.jsonl", rank_rows)
        if world_size > 1:
            dist.barrier()
        if rank == 0:
            if final.exists():
                raise FileExistsError(f"refusing to overwrite existing benchmark predictions: {final}")
            merged: list[tuple[int, dict[str, Any]]] = []
            for path in sorted(partial.glob("rank-*.jsonl")):
                with path.open(encoding="utf-8") as handle:
                    for line in handle:
                        if line.strip():
                            entry = json.loads(line)
                            merged.append((int(entry["_order"]), entry["record"]))
            merged.sort(key=lambda item: item[0])
            rows = [record for _, record in merged]
            write_jsonl(final, rows)
            shutil.rmtree(partial)
            print(f"Wrote {len(rows)} predictions to {final}", flush=True)
        if world_size > 1:
            dist.barrier()

    if dist.is_initialized():
        dist.destroy_process_group()


def _run_vllm(args: argparse.Namespace) -> None:
    if not args.api_base or not args.served_model:
        raise ValueError("--backend vllm requires --api-base and --served-model")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    session = GlmRawTimeSeriesSession(
        args.checkpoint,
        base_model=args.model_path,
        projector_code=args.projector_code,
        embedding_rows=args.embedding_rows,
        device=device,
        max_time_points=args.max_time_points,
    )

    def _predict_one(sample: dict[str, Any]) -> dict[str, Any]:
        body = session.vllm_request_body(
            sample["ts_path"],
            question=sample["conversations"][0]["value"],
            sampling_rate=sample.get("sr"),
            model=args.served_model,
            max_tokens=args.max_new_tokens,
            temperature=0.0,
            top_p=1.0,
        )
        reply = generation.completion(args.api_base, body, args.timeout)
        if reply.get("status") == "api_error":
            raise RuntimeError(
                f"vLLM completion failed for uid={sample.get('uid')}: "
                f"status={reply.get('http_status')} error={reply.get('error')}"
            )
        return prediction_record(sample, str(reply["content"]))

    for data_file in data_files(args.data_file_folder):
        with data_file.open(encoding="utf-8") as handle:
            samples = [json.loads(line) for line in handle if line.strip()]
        if args.limit is not None:
            samples = samples[: args.limit]
        final = args.output_folder / data_file.name
        if final.exists():
            raise FileExistsError(f"refusing to overwrite existing benchmark predictions: {final}")
        if args.num_workers > 1:
            with ThreadPoolExecutor(max_workers=args.num_workers) as pool:
                rows = list(pool.map(_predict_one, samples))
        else:
            rows = [_predict_one(sample) for sample in samples]
        write_jsonl(final, rows)
        print(f"Wrote {len(rows)} predictions to {final}", flush=True)


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    if args.batch_size <= 0 or args.num_workers < 0 or args.max_new_tokens <= 0:
        raise ValueError("batch size/max new tokens must be positive and workers non-negative")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive when specified")
    if args.backend == "hf":
        _run_hf(args)
    else:
        _run_vllm(args)


if __name__ == "__main__":
    main()
