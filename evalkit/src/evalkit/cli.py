"""Console entry point for EvalKit."""

import argparse
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
import json
from pathlib import Path
import sys
from typing import Any

from evalkit.datasets import DATASETS
from evalkit.score import score_files, write_outputs

_OPTIONAL_MODULES = (
    "h5py",
    "numpy",
    "torch",
    "transformers",
    "safetensors",
    "huggingface_hub",
    "scipy",
    "rdkit",
    "myopic_mces",
    "pulp",
)


_PRIMARY_METRICS: dict[str, tuple[str, tuple[str, ...]]] = {
    "astro-desi": ("MAD/MAE", ("score", "mad_mae")),
    "atom3d-psr": ("Mean Spearman", ("mean_spearman",)),
    "audio-beans": ("Macro-F1", ("score", "macro_f1")),
    "beacon-ncrna": ("Acc", ("score", "exact")),
    "cat-oc20": ("MAD/MAE", ("score", "mad_mae")),
    "em-uhcsdb": ("Macro-F1", ("score", "macro_f1")),
    "eo-eurosat": ("Macro-F1", ("score", "macro_f1")),
    "epi-encode": ("Macro-F1", ("score", "macro_f1")),
    "gue-splice": ("MCC", ("mcc",)),
    "hep-jetclass": ("Macro-F1", ("score", "macro_f1")),
    "hpancreas": ("Macro-F1", ("score", "macro_f1")),
    "llm4mat-jarvis": ("MAD/MAE", ("mad_mae",)),
    "med3d-ct": ("Macro-F1", ("score", "macro_f1")),
    "micro-bbbc021": ("Macro-F1", ("score", "macro_f1")),
    "mol3d-qm9": ("MAD/MAE", ("score", "mad_mae")),
    "mol-multispectra": ("InChIKey14@1", ("score", "inchikey14_acc@1")),
    "mpbind-ba1": ("Per-protein F1", ("protein_mean_f1",)),
    "msms-massspecgym": ("Acc@1", ("score", "acc_at_1")),
    "neuro-fmri": ("Macro-F1", ("score", "macro_f1")),
    "nmr-elucidation": ("Acc@1", ("score", "acc@1")),
    "pde-well": ("Macro-F1", ("score", "macro_f1")),
    "qm9s-allspectra": ("Acc@1 (%)", ("overall", "acc@1")),
    "scits-neu06": ("Macro-F1", ("macro_f1",)),
    "scits-phu01": ("Macro-F1", ("macro_f1",)),
    "sensor-pamap2": ("Macro-F1", ("score", "macro_f1")),
    "simxrd-ol": ("Accuracy", ("accuracy",)),
    "video-livecell": ("Macro-F1", ("score", "macro_f1")),
    "weather-era5": ("Macro-F1", ("score", "macro_f1")),
    "wsi-pathology": ("Macro-F1", ("score", "macro_f1")),
}


def primary_metric(summary: dict[str, Any]) -> tuple[str, Any]:
    """Return `(metric_name, score_value)` for any EvalKit summary dict."""
    if "metric" in summary and "score" in summary:
        return str(summary["metric"]), summary["score"]
    spec = _PRIMARY_METRICS.get(str(summary.get("task", "")))
    if spec is None:
        return str(summary.get("metric", "")), summary.get("score", "")
    label, path = spec
    current: Any = summary
    for key in path:
        if not isinstance(current, dict) or key not in current:
            return label, ""
        current = current[key]
    return label, "" if current is None else current


def _format_markdown(summary: dict[str, Any]) -> str:
    metric, score = primary_metric(summary)
    score_str = f"{score:.4f}" if isinstance(score, float) else str(score)
    rows = [
        "| Task | Protocol | Metric | Score | Scope |",
        "| --- | --- | --- | ---: | --- |",
        f"| `{summary.get('task', '')}` | `{summary.get('protocol', '')}` "
        f"| {metric} | {score_str} | {summary.get('scope', '')} |",
    ]
    return "\n".join(rows)


def _package_version() -> str:
    for dist in ("evalkit", "scipkit"):
        try:
            return version(dist)
        except PackageNotFoundError:
            continue
    return "0.0.0"


def _doctor_report() -> dict[str, Any]:
    packages: dict[str, str | None] = {}
    for pkg in ("evalkit", "trainkit", "scipkit"):
        try:
            packages[pkg] = version(pkg)
        except PackageNotFoundError:
            packages[pkg] = None
    return {
        "python": sys.version.split()[0],
        "packages": packages,
        "datasets": len(DATASETS),
        "optional_modules": {name: find_spec(name) is not None for name in _OPTIONAL_MODULES},
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="scip-eval", description="Evaluate scientific projector outputs.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {_package_version()}")
    commands = parser.add_subparsers(dest="command")

    score = commands.add_parser("score", help="score saved predictions against a frozen protocol")
    score.add_argument("--task", "--dataset", required=True, choices=sorted(DATASETS))
    score.add_argument("--references", required=True, type=Path,
                       help="the dataset's frozen reference file, e.g. SciTS meta_data.jsonl")
    score.add_argument("--responses", required=True, type=Path, help="JSONL records with eval_id, content, status")
    score.add_argument("--out-dir", type=Path, help="write summary.json and scores.jsonl here")
    score.add_argument("--only-responded", action="store_true",
                       help="score only frozen IDs that have a record in --responses (any status); "
                            "default scores every frozen ID")
    score.add_argument("--workers", type=int, default=1, help="worker processes for datasets with parallel metrics")
    score.add_argument("--format", choices=("json", "markdown"), default="json", help="output format")

    ls = commands.add_parser("list", help="list registered evaluation datasets and protocols")
    ls.add_argument("--json", action="store_true", help="emit JSON list")

    doc = commands.add_parser("doctor", help="inspect installed packages and optional runtime modules")
    doc.add_argument("--json", action="store_true", help="emit JSON report")

    args = parser.parse_args(argv)
    if args.command == "list":
        entries = [{"task": name, "protocol": ds.protocol} for name, ds in sorted(DATASETS.items())]
        if args.json:
            print(json.dumps(entries, indent=2))
        else:
            for item in entries:
                print(f"{item['task']}\t{item['protocol']}")
        return
    if args.command == "doctor":
        report = _doctor_report()
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(f"Python {report['python']} | datasets={report['datasets']}")
            for pkg, ver in report["packages"].items():
                print(f"  {pkg}: {ver or 'not installed'}")
            ready = [k for k, ok in report["optional_modules"].items() if ok]
            missing = [k for k, ok in report["optional_modules"].items() if not ok]
            print(f"  optional ready: {', '.join(ready) or 'none'}")
            print(f"  optional missing: {', '.join(missing) or 'none'}")
        return
    if args.command != "score":
        parser.print_help()
        return

    result = score_files(args.task, args.references, args.responses,
                         only_responded=args.only_responded, workers=args.workers)
    if args.out_dir:
        write_outputs(result, args.out_dir)
    if args.format == "markdown":
        print(_format_markdown(result["summary"]))
    else:
        print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
