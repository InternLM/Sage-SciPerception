#!/usr/bin/env python
"""Plot eval metrics across intermediate HF checkpoints.

Expected experiment layout:
  <exp_dir>/hf-5000_benchmark_en/understanding/eval_results-eval_results.csv
  <exp_dir>/hf-5000_benchmark_en/forecasting/eval_results-eval_results.csv
  <exp_dir>/hf-5000_benchmark/understanding/en-eval_results.csv
  <exp_dir>/hf-5000_benchmark/forecasting/en-eval_results.csv
  <exp_dir>/hf-5000_gift_eval_results_parallel/final_mase.txt

The script auto-discovers steps from directory names and writes both a summary
CSV and line plots.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path
import re

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

STEP_RE = re.compile(r"^hf-(?P<step>\d+)")
BENCHMARK_RE = re.compile(r"^hf-(?P<step>\d+)_benchmark(?:_(?P<lang>[^/]+))?$")
GIFT_RE = re.compile(r"^hf-(?P<step>\d+)_gift_eval_results(?:_parallel)?$")


def parse_float(value: str | None) -> float | None:
    if value is None:
        return None
    value = str(value).strip()
    if not value:
        return None
    try:
        parsed = float(value)
    except ValueError:
        return None
    if math.isnan(parsed) or math.isinf(parsed):
        return None
    return parsed


def mean(values: list[float]) -> float | None:
    values = [value for value in values if value is not None]
    if not values:
        return None
    return sum(values) / len(values)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def read_understanding_metrics(benchmark_dir: Path, lang: str | None = None) -> dict[str, float | None]:
    values = {"accuracy": [], "f1_score": []}

    prefix = lang or "eval_results"
    main_csv = benchmark_dir / "understanding" / f"{prefix}-eval_results.csv"
    for row in read_csv_rows(main_csv):
        if row.get("filename") == "__overall__":
            values["accuracy"].append(parse_float(row.get("accuracy")))
            values["f1_score"].append(parse_float(row.get("f1_score")))
            continue
        values["accuracy"].append(parse_float(row.get("accuracy")))
        values["f1_score"].append(parse_float(row.get("f1_score")))

    suffix_csv = benchmark_dir / "understanding" / f"{prefix}-eval_results_suffix.csv"
    for row in read_csv_rows(suffix_csv):
        for key, value in row.items():
            if key.startswith("accuracy_"):
                values["accuracy"].append(parse_float(value))
            elif key.startswith("f1_score_"):
                values["f1_score"].append(parse_float(value))

    return {
        "understanding_accuracy": mean(values["accuracy"]),
        "understanding_f1_score": mean(values["f1_score"]),
    }


def read_forecasting_metrics(benchmark_dir: Path, lang: str | None = None) -> dict[str, float | None]:
    prefix = lang or "eval_results"
    csv_path = benchmark_dir / "forecasting" / f"{prefix}-eval_results.csv"
    rows = read_csv_rows(csv_path)
    overall = next((row for row in rows if row.get("filename") == "__overall__"), None)
    if overall is None:
        overall = rows[-1] if rows else {}
    return {
        "forecasting_mape": parse_float(overall.get("mape")),
        "forecasting_pcc": parse_float(overall.get("pcc")),
        "forecasting_horizon_accuracy": parse_float(overall.get("horizon_accuracy")),
    }


def read_gift_final_mase(gift_dir: Path) -> float | None:
    final_mase = gift_dir / "final_mase.txt"
    if not final_mase.exists():
        return None
    return parse_float(final_mase.read_text(encoding="utf-8").strip().splitlines()[-1])


def discover_records(exp_dir: Path, languages: set[str] | None) -> list[dict[str, float | str | None]]:
    by_key: dict[tuple[int, str], dict[str, float | str | None]] = {}

    for child in exp_dir.iterdir():
        if not child.is_dir():
            continue
        match = BENCHMARK_RE.match(child.name)
        if match is None:
            continue
        step = int(match.group("step"))
        dir_lang = match.group("lang")
        if dir_lang:
            benchmark_languages = [dir_lang]
        else:
            benchmark_languages = sorted(
                path.name.removesuffix("-eval_results.csv")
                for task in ("understanding", "forecasting")
                for path in (child / task).glob("*-eval_results.csv")
            )
        for lang in dict.fromkeys(benchmark_languages):
            if languages and lang not in languages:
                continue
            key = (step, lang)
            record = by_key.setdefault(key, {"step": step, "language": lang})
            record.update(read_understanding_metrics(child, None if dir_lang else lang))
            record.update(read_forecasting_metrics(child, None if dir_lang else lang))

    gift_by_step: dict[int, float | None] = {}
    for child in exp_dir.iterdir():
        if not child.is_dir():
            continue
        match = GIFT_RE.match(child.name)
        if match is None:
            continue
        gift_by_step[int(match.group("step"))] = read_gift_final_mase(child)

    for record in by_key.values():
        record["gift_final_mase"] = gift_by_step.get(int(record["step"]))

    # If only GIFT-Eval exists for a step, still include it as language="gift".
    known_steps = {int(record["step"]) for record in by_key.values()}
    if not languages or "gift" in languages:
        for step, value in gift_by_step.items():
            if step not in known_steps:
                by_key[(step, "gift")] = {
                    "step": step,
                    "language": "gift",
                    "gift_final_mase": value,
                }

    return sorted(by_key.values(), key=lambda item: (int(item["step"]), str(item["language"])))


def write_summary_csv(records: list[dict[str, float | str | None]], output_path: Path) -> None:
    fields = [
        "step",
        "language",
        "understanding_accuracy",
        "understanding_f1_score",
        "forecasting_mape",
        "forecasting_pcc",
        "forecasting_horizon_accuracy",
        "gift_final_mase",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow({field: record.get(field) for field in fields})


def plot_metric(records: list[dict[str, float | str | None]], metric: str, output_path: Path) -> None:
    series: dict[str, list[tuple[int, float]]] = {}
    seen_gift_steps: set[int] = set()
    for record in records:
        value = record.get(metric)
        if not isinstance(value, (int, float)):
            continue
        if math.isnan(float(value)):
            continue
        step = int(record["step"])
        if metric == "gift_final_mase":
            if step in seen_gift_steps:
                continue
            seen_gift_steps.add(step)
            lang = "gift"
        else:
            lang = str(record.get("language", "unknown"))
        series.setdefault(lang, []).append((int(record["step"]), float(value)))

    if not series:
        return

    plt.figure(figsize=(8, 4.8))
    for lang, points in sorted(series.items()):
        points = sorted(points)
        plt.plot(
            [step for step, _ in points],
            [value for _, value in points],
            marker="o",
            linewidth=2,
            label=lang,
        )
    plt.xlabel("Training step")
    plt.ylabel(metric)
    plt.title(metric.replace("_", " "))
    plt.grid(True, linestyle="--", alpha=0.35)
    if len(series) > 1:
        plt.legend()
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_combined(records: list[dict[str, float | str | None]], metrics: list[str], output_path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    axes = axes.flatten()
    for axis, metric in zip(axes, metrics, strict=False):
        series: dict[str, list[tuple[int, float]]] = {}
        seen_gift_steps: set[int] = set()
        for record in records:
            value = record.get(metric)
            if not isinstance(value, (int, float)):
                continue
            step = int(record["step"])
            if metric == "gift_final_mase":
                if step in seen_gift_steps:
                    continue
                seen_gift_steps.add(step)
                lang = "gift"
            else:
                lang = str(record.get("language", "unknown"))
            series.setdefault(lang, []).append((step, float(value)))
        axis.set_title(metric.replace("_", " "))
        axis.set_xlabel("Training step")
        axis.grid(True, linestyle="--", alpha=0.35)
        for lang, points in sorted(series.items()):
            points = sorted(points)
            axis.plot(
                [step for step, _ in points],
                [value for _, value in points],
                marker="o",
                linewidth=2,
                label=lang,
            )
        if len(series) > 1:
            axis.legend(fontsize=8)
    for axis in axes[len(metrics):]:
        axis.axis("off")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description="Plot checkpoint eval metrics.")
    parser.add_argument(
        "--exp-dir",
        type=Path,
        required=True,
        help="Experiment directory containing hf-<step>_* eval result directories.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for summary CSV and plots. Defaults to <exp-dir>/metric_plots.",
    )
    parser.add_argument(
        "--languages",
        default="en,zh",
        help="Comma-separated benchmark language suffixes to plot, e.g. en,zh. Use empty string for all.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    exp_dir = args.exp_dir.expanduser().resolve()
    output_dir = (args.output_dir or (exp_dir / "metric_plots")).expanduser().resolve()
    languages = {item.strip() for item in args.languages.split(",") if item.strip()}
    records = discover_records(exp_dir, languages or None)
    if not records:
        raise RuntimeError(f"No eval metrics found under {exp_dir}")

    metrics = [
        "understanding_accuracy",
        "understanding_f1_score",
        "forecasting_mape",
        "forecasting_pcc",
        "forecasting_horizon_accuracy",
        "gift_final_mase",
    ]
    summary_csv = output_dir / "checkpoint_metrics_summary.csv"
    write_summary_csv(records, summary_csv)
    for metric in metrics:
        plot_metric(records, metric, output_dir / f"{metric}.png")
    plot_combined(records, metrics, output_dir / "checkpoint_metrics_all.png")

    print(f"[plot_checkpoint_eval_metrics] records: {len(records)}")
    print(f"[plot_checkpoint_eval_metrics] summary: {summary_csv}")
    print(f"[plot_checkpoint_eval_metrics] plots  : {output_dir}")


if __name__ == "__main__":
    main()
