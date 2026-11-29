"""Console entry point for EvalKit."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path

from evalkit.datasets import DATASETS
from evalkit.score import score_files, write_outputs


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="scip-eval", description="Evaluate scientific projector outputs.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {version("evalkit")}")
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
    args = parser.parse_args(argv)
    if args.command != "score":
        parser.print_help()
        return
    result = score_files(args.task, args.references, args.responses,
                         only_responded=args.only_responded, workers=args.workers)
    if args.out_dir:
        write_outputs(result, args.out_dir)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
