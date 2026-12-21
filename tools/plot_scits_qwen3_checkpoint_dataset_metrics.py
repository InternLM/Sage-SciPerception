#!/usr/bin/env python
"""Plot per-dataset understanding Accuracy/F1 across HF checkpoints.

Supported inputs:
  <exp_dir>/hf-N_benchmark/understanding/{en,zh}-eval_results.csv
  <exp_dir>/hf-N_benchmark/understanding/{en,zh}-eval_results_suffix.csv
  <exp_dir>/hf-N_benchmark_LANG/understanding/eval_results-eval_results.csv
  <exp_dir>/hf-N_benchmark_LANG/understanding/eval_results-eval_results_suffix.csv

Each dataset gets its own accuracy.png and f1_score.png. Languages and suffix
variants are separate series; aggregate rows and forecasting results are ignored.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path
import re
import textwrap

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BENCHMARK_RE = re.compile(r"^hf-(?P<step>\d+)_benchmark(?:_(?P<lang>[^/]+))?$")
METRICS = ("accuracy", "f1_score")
AGGREGATE_NAMES = {"AVERAGE", "__OVERALL__"}
Record = dict[str, float | int | str | None]


def parse_float(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(str(value).strip())
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def dataset_name(row: dict[str, str]) -> str | None:
    name = (row.get("filename") or "").strip()
    if not name or name.upper() in AGGREGATE_NAMES:
        return None
    return name


def get_record(
    records: dict[tuple[int, str, str, str], Record],
    step: int,
    language: str,
    dataset: str,
    variant: str = "",
) -> Record:
    key = (step, language, dataset, variant)
    return records.setdefault(
        key,
        {
            "step": step,
            "language": language,
            "dataset": dataset,
            "variant": variant,
            "accuracy": None,
            "f1_score": None,
        },
    )


def read_understanding_dataset_metrics(
    benchmark_dir: Path,
    step: int,
    language: str,
    language_specific_dir: bool,
    records: dict[tuple[int, str, str, str], Record],
) -> None:
    stem = "eval_results-eval_results" if language_specific_dir else f"{language}-eval_results"
    understanding_dir = benchmark_dir / "understanding"

    for row in read_csv_rows(understanding_dir / f"{stem}.csv"):
        dataset = dataset_name(row)
        if dataset is None:
            continue
        record = get_record(records, step, language, dataset)
        for metric in METRICS:
            record[metric] = parse_float(row.get(metric))

    for row in read_csv_rows(understanding_dir / f"{stem}_suffix.csv"):
        dataset = dataset_name(row)
        if dataset is None:
            continue
        for column, value in row.items():
            for metric in METRICS:
                prefix = f"{metric}_"
                if not column.startswith(prefix):
                    continue
                variant = column.removeprefix(prefix).strip()
                if not variant:
                    raise ValueError(f"Empty suffix variant in column {column!r} for {dataset}")
                record = get_record(records, step, language, dataset, variant)
                record[metric] = parse_float(value)


def discover_records(exp_dir: Path, languages: set[str] | None) -> list[Record]:
    records: dict[tuple[int, str, str, str], Record] = {}
    for child in exp_dir.iterdir():
        if not child.is_dir():
            continue
        match = BENCHMARK_RE.fullmatch(child.name)
        if match is None:
            continue
        step = int(match.group("step"))
        dir_language = match.group("lang")
        if dir_language:
            benchmark_languages = [dir_language]
        else:
            benchmark_languages = sorted(
                path.name.removesuffix("-eval_results.csv")
                for path in (child / "understanding").glob("*-eval_results.csv")
            )
        for language in dict.fromkeys(benchmark_languages):
            if languages and language not in languages:
                continue
            read_understanding_dataset_metrics(child, step, language, bool(dir_language), records)

    return sorted(
        records.values(),
        key=lambda record: (
            int(record["step"]),
            str(record["language"]),
            str(record["dataset"]),
            str(record["variant"]),
        ),
    )


def write_summary_csv(records: list[Record], output_path: Path) -> None:
    fields = ["step", "language", "dataset", "variant", "accuracy", "f1_score"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: record[field] for field in fields} for record in records)


def dataset_slug(dataset: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", dataset).strip("._-")
    if not slug:
        raise ValueError(f"Dataset name has no filesystem-safe characters: {dataset!r}")
    return slug


def plot_dataset_metric(dataset: str, records: list[Record], metric: str, output_path: Path) -> bool:
    series: dict[str, list[tuple[int, float]]] = {}
    for record in records:
        value = record.get(metric)
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            continue
        language = str(record["language"])
        variant = str(record["variant"])
        label = language if not variant else f"{language}: {variant}"
        series.setdefault(label, []).append((int(record["step"]), float(value)))
    if not series:
        return False

    plt.figure(figsize=(9, 5.2))
    for label, points in sorted(series.items()):
        points.sort()
        plt.plot(
            [step for step, _ in points],
            [value for _, value in points],
            marker="o",
            linewidth=1.8,
            markersize=4,
            label=label,
        )
    display_name = dataset.removesuffix(".jsonl")
    metric_label = "Accuracy" if metric == "accuracy" else "F1 score"
    plt.title(f"{textwrap.fill(display_name, width=70)}\n{metric_label}", fontsize=11)
    plt.xlabel("Training step")
    plt.ylabel(metric_label)
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.legend(fontsize=8)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180)
    plt.close()
    return True


def plot_datasets(records: list[Record], output_dir: Path) -> tuple[int, int]:
    grouped: dict[str, list[Record]] = {}
    for record in records:
        grouped.setdefault(str(record["dataset"]), []).append(record)

    slugs: dict[str, str] = {}
    plot_count = 0
    for dataset, dataset_records in sorted(grouped.items()):
        slug = dataset_slug(dataset)
        if slug in slugs and slugs[slug] != dataset:
            raise ValueError(f"Dataset output name collision: {slugs[slug]!r} and {dataset!r}")
        slugs[slug] = dataset
        for metric in METRICS:
            output_path = output_dir / slug / f"{metric}.png"
            plot_count += plot_dataset_metric(dataset, dataset_records, metric, output_path)
    return len(grouped), plot_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--languages", default="en,zh")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    exp_dir = args.exp_dir.expanduser().resolve()
    output_dir = (args.output_dir or (exp_dir / "metric_plots_by_dataset")).expanduser().resolve()
    languages = {item.strip() for item in args.languages.split(",") if item.strip()}
    records = discover_records(exp_dir, languages or None)
    if not records:
        raise RuntimeError(f"No per-dataset understanding metrics found under {exp_dir}")

    summary_csv = output_dir / "checkpoint_dataset_metrics.csv"
    write_summary_csv(records, summary_csv)
    dataset_count, plot_count = plot_datasets(records, output_dir)
    print(f"[plot_dataset_metrics] records : {len(records)}")
    print(f"[plot_dataset_metrics] datasets: {dataset_count}")
    print(f"[plot_dataset_metrics] plots   : {plot_count}")
    print(f"[plot_dataset_metrics] summary : {summary_csv}")
    print(f"[plot_dataset_metrics] output  : {output_dir}")


if __name__ == "__main__":
    main()
