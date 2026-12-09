#!/usr/bin/env python3
"""Build a pure-raw SciTS export for online original-encoder validation and training."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path
from typing import Any

from trainkit.scits import (
    DEFAULT_MAX_TIME_POINTS,
    ConvertedRecord,
    RawSignalRecord,
    select_legacy_records,
    write_raw_export,
)

_WORKER: dict[str, Any] = {}


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--input", type=Path, action="append", required=True)
    result.add_argument("--output", type=Path, required=True, help="new, non-existent raw export directory")
    result.add_argument("--time-series-root", type=Path, required=True)
    result.add_argument(
        "--legacy-ts-root",
        default=None,
        help="optional legacy absolute root prefix to strip from time_series_url.url",
    )
    result.add_argument("--encoder-package", type=Path, required=True)
    result.add_argument("--num-samples", type=int, default=64, help="evenly selected records per input JSONL")
    result.add_argument("--max-time-points", type=int, default=DEFAULT_MAX_TIME_POINTS)
    result.add_argument("--workers", type=int, default=1, help="ordered raw metadata workers; use more for full data")
    return result


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def init_worker(time_series_root: Path, encoder_package: Path, max_time_points: int) -> None:
    """Initialize one CPU-only raw loader; no CUDA state is created in workers."""
    import torch

    from trainkit.ts_encoder.encoder import TimeSeriesEncoderConfig, encoder_output_length
    from trainkit.ts_encoder.signals import load_signal

    torch.set_num_threads(1)
    _WORKER.update(
        root=time_series_root,
        max_time_points=max_time_points,
        config=TimeSeriesEncoderConfig.from_json(encoder_package / "config.json"),
        load_signal=load_signal,
        output_length=encoder_output_length,
    )


def process_record(record: ConvertedRecord) -> RawSignalRecord:
    import torch

    path = _WORKER["root"] / record.relative_path
    signal = _WORKER["load_signal"](
        path,
        sampling_rate=record.sampling_rate,
        max_time_points=_WORKER["max_time_points"],
    )
    if signal.values.dtype != torch.float32:
        raise TypeError(f"raw loader returned {signal.values.dtype}, expected FP32: {path}")
    config = _WORKER["config"]
    output_length = _WORKER["output_length"](
        signal.length,
        chunk_size=config.chunk_size,
        chunk_step=config.chunk_step,
        max_length=_WORKER["max_time_points"],
    )
    return RawSignalRecord(
        converted=record,
        length=signal.length,
        source_length=signal.raw_length,
        channels=signal.channels,
        output_length=output_length,
        effective_sampling_rate=signal.sampling_rate,
        source_sha256=file_sha256(path),
    )


def process_group(
    records: list[ConvertedRecord],
    *,
    workers: int,
    time_series_root: Path,
    encoder_package: Path,
    max_time_points: int,
    label: str,
) -> list[RawSignalRecord]:
    """Preserve source order while allowing bounded I/O parallelism and progress logs."""
    if workers <= 1:
        init_worker(time_series_root, encoder_package, max_time_points)
        results = []
        for index, record in enumerate(records, 1):
            results.append(process_record(record))
            if index % 10000 == 0:
                print(f"[{label}] processed {index}/{len(records)}", flush=True)
        return results

    context = multiprocessing.get_context("spawn")
    results = []
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=context,
        initializer=init_worker,
        initargs=(time_series_root, encoder_package, max_time_points),
    ) as executor:
        for index, result in enumerate(
            executor.map(process_record, records, chunksize=32),
            1,
        ):
            results.append(result)
            if index % 10000 == 0:
                print(f"[{label}] processed {index}/{len(records)}", flush=True)
    return results


def build(args: argparse.Namespace) -> dict:
    if args.workers <= 0:
        raise ValueError("workers must be positive")
    import torch

    from trainkit.ts_encoder import signals as signals_module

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
    raw_groups: list[tuple[Path, list[RawSignalRecord]]] = []
    for input_path, converted in records_by_file:
        group = process_group(
            converted,
            workers=args.workers,
            time_series_root=args.time_series_root,
            encoder_package=args.encoder_package,
            max_time_points=args.max_time_points,
            label=input_path.name,
        )
        raw_groups.append((input_path, group))
    generator = {
        "name": "build_scits_raw.py",
        "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "signal_loader_sha256": file_sha256(Path(signals_module.__file__)),
        "time_series_root": str(args.time_series_root),
        "selection": f"evenly-spaced-{args.num_samples}-per-input",
        "workers": args.workers,
        "torch": torch.__version__,
        "precision": "fp32-no-autocast-no-tf32",
        "max_time_points": args.max_time_points,
    }
    return write_raw_export(
        args.output,
        raw_groups,
        time_series_root=args.time_series_root,
        encoder_package=args.encoder_package,
        generator=generator,
        max_time_points=args.max_time_points,
    )


def main(argv: list[str] | None = None) -> None:
    report = build(parser().parse_args(argv))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
