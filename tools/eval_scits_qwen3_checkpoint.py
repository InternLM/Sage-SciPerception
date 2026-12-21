#!/usr/bin/env python3
"""Generate old-SciTS-benchmark predictions with a Qwen3 raw encoder/projector checkpoint.

This is an execution adapter, not an evaluation launcher. It intentionally uses the local native Qwen
HF model and the trained original encoder; no InternS2 remote code is loaded. The shell wrapper calls
the established metric computation only after predictions have been written.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
from typing import Any

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from evalkit.glm_prompt_embeds import tokenize_payload_prefix
from trainkit import prompt as prompt_lib
from trainkit.xtuner_ext import projector as projector_lib


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--checkpoint", type=Path, required=True, help="TrainKit hf-N export")
    result.add_argument("--data-file-folder", type=Path, required=True)
    result.add_argument("--output-folder", type=Path, required=True)
    result.add_argument("--model-path", type=Path, default=None, help="optional exact local Qwen base override")
    result.add_argument("--batch-size", type=int, default=4)
    result.add_argument("--max-new-tokens", type=int, default=200)
    result.add_argument("--num-workers", type=int, default=8)
    result.add_argument("--max-time-points", type=int, default=None)
    result.add_argument("--limit", type=int, default=None, help="optional cap on samples per JSONL file")
    return result


class BenchmarkDataset(Dataset):
    """Read old benchmark rows and load raw FP32 signals in DataLoader workers only."""

    def __init__(self, samples: list[dict[str, Any]], max_time_points: int) -> None:
        self.samples = samples
        self.max_time_points = max_time_points

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[dict[str, Any], torch.Tensor]:
        from trainkit.ts_encoder.signals import load_signal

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
    # Do not pad or concatenate variable-[T,C] signals. The original encoder accepts the list directly.
    samples, signals = zip(*items, strict=True)
    return list(samples), list(signals)


def load_components(checkpoint: Path, device: torch.device, model_override: Path | None) -> dict[str, Any]:
    """Load the exact local Qwen base plus the checkpoint's trained encoder and projector."""
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    if config.get("training", {}).get("input_mode") != "raw":
        raise ValueError(f"{checkpoint} is not a raw encoder/projector export")
    base = model_override or Path(config["training"]["base_model_path"])
    if not base.is_dir():
        raise FileNotFoundError(f"local Qwen base is unavailable: {base}")

    from trainkit.ts_encoder.encoder import load_encoder_package

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(str(base), local_files_only=True)
    tokenizer.padding_side = "left"
    qwen = AutoModelForCausalLM.from_pretrained(
        str(base),
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    ).to(device).eval()
    encoder = load_encoder_package(checkpoint / "encoder", device=device).eval()
    spec = config["projector"]
    scientific_projector = projector_lib.build(spec, int(config["output_dim"]))
    projector_lib.load_state(scientific_projector, projector_lib.read_state(checkpoint / config["weights"]))
    scientific_projector.to(device).eval()
    return {
        "config": config,
        "tokenizer": tokenizer,
        "qwen": qwen,
        "encoder": encoder,
        "projector": scientific_projector,
    }


def prepare_prompt(sample: dict[str, Any], components: dict[str, Any]) -> dict[str, Any]:
    """Reproduce the trained payload prompt without an answer or supervised suffix."""
    prompt = components["config"]["prompt"]
    tokenizer = components["tokenizer"]
    question = sample["conversations"][0]["value"]
    messages = prompt_lib.payload_messages({"question": question}, prompt, 1)
    prefix = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        **prompt["template_kwargs"],
    )
    return {"prefix": prefix, "prompt": prompt, "tokenizer": tokenizer}


def generate_batch(
    samples: list[dict[str, Any]],
    signals: list[torch.Tensor],
    components: dict[str, Any],
    device: torch.device,
    max_new_tokens: int,
) -> list[str]:
    """Left-pad text, replace each payload span, then use native Qwen generation."""
    qwen = components["qwen"]
    tokenizer = components["tokenizer"]
    encoder = components["encoder"]
    scientific_projector = components["projector"]
    encoded = [prepare_prompt(sample, components) for sample in samples]
    ids = []
    lengths = []
    prompt_spans = []
    for item, signal in zip(encoded, signals, strict=True):
        count = encoder.output_lengths([signal.shape[0]])[0]
        prompt = item["prompt"]
        input_ids, sample_spans, _ = tokenize_payload_prefix(
            tokenizer,
            item["prefix"],
            [count],
            numbering=bool(prompt.get("atom_numbering", False)),
            numbering_start=int(prompt.get("numbering_start", 0)),
        )
        if len(sample_spans) != 1:
            raise ValueError(f"evaluation expected one payload span, got {sample_spans}")
        ids.append(input_ids)
        lengths.append(count)
        prompt_spans.append(sample_spans[0])

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad_id is None:
        raise ValueError("Qwen tokenizer needs a pad token for batched evaluation")
    width = max(len(value) for value in ids)
    input_ids = torch.full((len(ids), width), pad_id, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    spans: list[tuple[int, int]] = []
    for index, values in enumerate(ids):
        offset = width - len(values)
        input_ids[index, offset:] = torch.tensor(values, dtype=torch.long)
        attention_mask[index, offset:] = 1
        spans.append((offset + prompt_spans[index][0], lengths[index]))

    with torch.inference_mode():
        output = encoder(time_series_signals=[signal.to(device=device, dtype=torch.float32) for signal in signals])
        output.validate()
        actual_lengths = [int(value) for value in output.lengths.tolist()]
        if actual_lengths != lengths:
            raise ValueError(f"evaluation encoder lengths {actual_lengths} != prompt lengths {lengths}")
        features = torch.cat(
            [output.encoder_features[index, :length] for index, length in enumerate(actual_lengths)], dim=0
        )
        positions = torch.cat([torch.arange(length, device=device) for length in actual_lengths])
        payload = scientific_projector(features, positions, None)
        inputs_embeds = qwen.get_input_embeddings()(input_ids.to(device))
        offset = 0
        for index, (start, length) in enumerate(spans):
            inputs_embeds[index, start : start + length] = payload[offset : offset + length].to(inputs_embeds.dtype)
            offset += length
        generated = qwen.generate(
            input_ids=input_ids.to(device),
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask.to(device),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=pad_id,
            use_cache=True,
        )
    text = tokenizer.batch_decode(
        generated[:, width:].detach().cpu(),
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    return [value.strip() for value in text]


def prediction_record(sample: dict[str, Any], generated_text: str) -> dict[str, Any]:
    """Keep the exact fields consumed by the established metric implementation."""
    return {
        "id": sample["id"],
        "uid": sample["uid"],
        "dataset_name": sample["dataset_name"],
        "ts_path": sample["ts_path"],
        "input_text": sample["conversations"][0]["value"],
        "task": sample["task"],
        "scene": sample["scene"],
        "generated_text": generated_text,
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


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    if args.batch_size <= 0 or args.num_workers < 0 or args.max_new_tokens <= 0:
        raise ValueError("batch size/max new tokens must be positive and workers non-negative")
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group("nccl")
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(local_rank)
    components = load_components(args.checkpoint, device, args.model_path)
    config = components["config"]
    max_time_points = args.max_time_points or int(config["scientific_inputs"]["max_time_points"])

    for data_file in data_files(args.data_file_folder):
        with data_file.open(encoding="utf-8") as handle:
            samples = [json.loads(line) for line in handle if line.strip()]
        if args.limit is not None:
            samples = samples[: args.limit]
        indexed_samples = list(enumerate(samples))
        shard = indexed_samples[rank::world_size] if world_size > 1 else indexed_samples
        dataset = BenchmarkDataset([sample for _, sample in shard], max_time_points)
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=raw_collate,
            pin_memory=True,
            persistent_workers=args.num_workers > 0,
        )
        rank_rows: list[dict[str, Any]] = []
        offset = 0
        for batch_samples, signals in loader:
            generated = generate_batch(batch_samples, signals, components, device, args.max_new_tokens)
            for sample, text in zip(batch_samples, generated, strict=True):
                orig_idx = shard[offset][0]
                offset += 1
                rank_rows.append({"_order": orig_idx, "record": prediction_record(sample, text)})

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


if __name__ == "__main__":
    main()
