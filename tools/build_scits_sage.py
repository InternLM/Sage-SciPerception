#!/usr/bin/env python3
"""Extract frozen original-encoder features and build a SciTS Sage training export."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from trainkit.scits import (
    DEFAULT_MAX_TIME_POINTS,
    select_legacy_records,
    write_export,
)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "--input", type=Path, action="append", required=True, help="legacy understanding JSONL; repeatable"
    )
    result.add_argument("--output", type=Path, required=True, help="new, non-existent export directory")
    result.add_argument("--time-series-root", type=Path, required=True)
    result.add_argument(
        "--legacy-ts-root",
        default=None,
        help="optional legacy absolute root prefix to strip from time_series_url.url",
    )
    result.add_argument("--encoder-package", type=Path, required=True)
    result.add_argument("--num-samples", type=int, default=64, help="evenly selected records per input JSONL")
    result.add_argument("--batch-size", type=int, default=8)
    result.add_argument("--device", default="cuda", help="use cuda on H200; cpu is for small tests only")
    result.add_argument("--max-time-points", type=int, default=DEFAULT_MAX_TIME_POINTS)
    return result


def extract(args: argparse.Namespace) -> dict:
    # The extraction tool explicitly imports the migrated encoder/signal package;
    # TrainKit's features-mode runtime never imports it.
    import torch

    from trainkit.ts_encoder import signals as signals_module
    from trainkit.ts_encoder.encoder import load_encoder_package
    from trainkit.ts_encoder.signals import load_signal

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in this runtime")
    if args.device.startswith("cuda"):
        # Persistent training features must not be rounded through BF16 autocast or TF32 kernels.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if args.batch_size <= 0:
        raise ValueError("batch_size must be positive")
    records_by_file = [
        (
            path,
            select_legacy_records(
                path,
                args.time_series_root,
                args.num_samples,
                legacy_ts_root=args.legacy_ts_root,
            ),
        )
        for path in args.input
    ]
    records = [record for _, group in records_by_file for record in group]
    encoder = load_encoder_package(args.encoder_package, device=args.device).eval()
    non_fp32 = [
        (name, parameter.dtype) for name, parameter in encoder.named_parameters() if parameter.dtype != torch.float32
    ]
    if non_fp32:
        raise RuntimeError(f"FP32 feature extraction requires FP32 encoder parameters, got {non_fp32}")
    feature_groups: list[np.ndarray] = []
    for start in range(0, len(records), args.batch_size):
        group = records[start : start + args.batch_size]
        signals = [
            load_signal(
                args.time_series_root / record.relative_path,
                sampling_rate=record.sampling_rate,
                max_time_points=args.max_time_points,
            )
            for record in group
        ]
        signal_values = [signal.values.to(device=args.device, dtype=torch.float32) for signal in signals]
        device_type = args.device.split(":", 1)[0]
        if device_type not in {"cpu", "cuda"}:
            raise ValueError(f"Unsupported extraction device: {args.device}")
        with torch.inference_mode():
            output = encoder(time_series_signals=signal_values)
        output.validate()
        for index, (record, signal) in enumerate(zip(group, signals, strict=True)):
            expected = encoder.output_lengths([signal.length])[0]
            actual = int(output.lengths[index].item())
            if actual != expected:
                raise ValueError(
                    f"N_ts mismatch for {record.sample_id}: predicted {expected}, encoder returned {actual}"
                )
            features = (
                output.encoder_features[index, :actual].detach().to(device="cpu", dtype=torch.float32).numpy().copy()
            )
            if features.shape != (actual, encoder.output_dim):
                raise ValueError(f"Unexpected encoder feature shape for {record.sample_id}: {features.shape}")
            feature_groups.append(features)
    generator = {
        "name": "build_scits_sage.py",
        "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "signal_loader_sha256": hashlib.sha256(
            Path(signals_module.__file__).read_bytes()
        ).hexdigest(),
        "time_series_root": str(args.time_series_root),
        "selection": f"evenly-spaced-{args.num_samples}-per-input",
        "device": args.device,
        "torch": torch.__version__,
        "precision": "fp32-no-autocast-no-tf32",
        "max_time_points": args.max_time_points,
        "xtuner_use_fa3": os.environ.get("XTUNER_USE_FA3"),
    }
    return write_export(
        args.output,
        records_by_file,
        feature_groups,
        encoder_package=args.encoder_package,
        generator=generator,
        max_time_points=args.max_time_points,
    )


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    report = extract(args)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
