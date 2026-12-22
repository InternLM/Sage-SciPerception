"""Community benchmark scorecard creation, validation, and Markdown rendering (`scip scorecard`)."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from datetime import date as date_cls
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

from evalkit.cli import primary_metric
from evalkit.datasets import DATASETS

SCHEMA = "scip-scorecard-v1"
FULL_SCOPE = "full frozen test set"
DEFAULT_ENTRIES_DIR = Path("scorecards/entries")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_FILE_SCHEME = "file" + "://"
_LEAK_RE = re.compile(r"(?:^|[\s\"'=])(?:/(?:Users|home|mnt)/|[A-Za-z]:\\|" + re.escape(_FILE_SCHEME) + r")")


def _require_text(entry: Mapping[str, Any], field: str, source: str, errors: list[str]) -> str:
    value = entry.get(field)
    if not isinstance(value, str) or not value.strip():
        errors.append(f"{source}: missing non-empty string field {field!r}")
        return ""
    return value.strip()


def _check_no_local_paths(value: Any, path: str, source: str, errors: list[str]) -> None:
    if isinstance(value, str):
        if _LEAK_RE.search(value):
            errors.append(f"{source}: field {path} contains a disallowed local filesystem path")
    elif isinstance(value, Mapping):
        for key, item in value.items():
            _check_no_local_paths(item, f"{path}.{key}" if path else str(key), source, errors)
    elif isinstance(value, list):
        for idx, item in enumerate(value):
            _check_no_local_paths(item, f"{path}[{idx}]", source, errors)


def validate_entry(entry: Mapping[str, Any], *, source: str = "<entry>") -> list[str]:
    """Return a list of schema/protocol/sanitization errors for one scorecard entry."""
    errors: list[str] = []
    if entry.get("schema") != SCHEMA:
        errors.append(f"{source}: expected schema {SCHEMA!r}, got {entry.get('schema')!r}")

    task = _require_text(entry, "task", source, errors)
    protocol = _require_text(entry, "protocol", source, errors)
    if task:
        dataset = DATASETS.get(task)
        if dataset is None:
            errors.append(f"{source}: unknown EvalKit task {task!r}")
        elif protocol and protocol != dataset.protocol:
            errors.append(f"{source}: protocol {protocol!r} != expected {dataset.protocol!r} for {task!r}")

    _require_text(entry, "metric", source, errors)
    score = entry.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(float(score)):
        errors.append(f"{source}: expected finite numeric 'score', got {score!r}")

    if entry.get("scope") != FULL_SCOPE:
        errors.append(f"{source}: community scorecards require scope {FULL_SCOPE!r}, got {entry.get('scope')!r}")

    _require_text(entry, "model", source, errors)
    _require_text(entry, "backbone", source, errors)
    _require_text(entry, "encoder", source, errors)

    submitted_date = _require_text(entry, "date", source, errors)
    if submitted_date and not _DATE_RE.match(submitted_date):
        errors.append(f"{source}: date {submitted_date!r} must use YYYY-MM-DD format")

    url = entry.get("url")
    if url is not None and url != "" and (not isinstance(url, str) or not url.startswith("https://")):
        errors.append(f"{source}: optional 'url' must start with 'https://'")

    _check_no_local_paths(entry, "", source, errors)
    return errors


def build_entry(
    summary: Mapping[str, Any],
    *,
    model: str,
    backbone: str,
    encoder: str,
    projector: str = "",
    url: str = "",
    submitted_by: str = "",
    date: str | None = None,
    notes: str = "",
) -> dict[str, Any]:
    """Build a sanitized community scorecard entry from an `evalkit` `summary.json` payload."""
    metric, score = primary_metric(dict(summary))
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(float(score)):
        raise ValueError(f"summary does not contain a finite primary score (metric={metric!r}, score={score!r})")
    entry: dict[str, Any] = {
        "schema": SCHEMA,
        "task": str(summary.get("task", "")),
        "protocol": str(summary.get("protocol", "")),
        "metric": metric,
        "score": round(float(score), 6),
        "scope": str(summary.get("scope", "")),
        "model": model.strip(),
        "backbone": backbone.strip(),
        "encoder": encoder.strip(),
        "date": date or date_cls.today().isoformat(),
    }
    if projector.strip():
        entry["projector"] = projector.strip()
    if url.strip():
        entry["url"] = url.strip()
    if submitted_by.strip():
        entry["submitted_by"] = submitted_by.strip()
    if notes.strip():
        entry["notes"] = notes.strip()

    errors = validate_entry(entry, source="<generated>")
    if errors:
        raise ValueError("; ".join(errors))
    return entry


def validate_directory(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Load and validate every `*.json` scorecard entry under `path` (or a single JSON file)."""
    target = Path(path)
    files = [target] if target.is_file() else sorted(target.glob("*.json")) if target.is_dir() else []
    if not files:
        return [], [f"{target}: no scorecard *.json files found"]

    entries: list[dict[str, Any]] = []
    errors: list[str] = []
    seen: set[tuple[str, str, str, str]] = set()
    for file_path in files:
        try:
            payload = json.loads(file_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"{file_path}: failed to read JSON ({exc})")
            continue
        if not isinstance(payload, dict):
            errors.append(f"{file_path}: expected JSON object")
            continue
        entry_errors = validate_entry(payload, source=str(file_path))
        if entry_errors:
            errors.extend(entry_errors)
            continue
        key = (payload["task"], payload["model"], payload["backbone"], payload["encoder"])
        if key in seen:
            errors.append(f"{file_path}: duplicate entry for {key}")
            continue
        seen.add(key)
        entries.append(payload)
    return entries, errors


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def format_eval_markdown(entry: Mapping[str, Any]) -> str:
    """Emit the 5-column Markdown snippet matching `scip eval score --format markdown`."""
    score = entry["score"]
    score_str = f"{float(score):.4f}"
    return "\n".join(
        [
            "| Task | Protocol | Metric | Score | Scope |",
            "| --- | --- | --- | ---: | --- |",
            f"| `{entry['task']}` | `{entry['protocol']}` | {_escape_cell(str(entry['metric']))} "
            f"| {score_str} | {_escape_cell(str(entry['scope']))} |",
        ]
    )


def render_markdown(entries: Sequence[Mapping[str, Any]]) -> str:
    """Render validated scorecard entries into a deterministic Markdown leaderboard table."""
    ordered = sorted(
        entries,
        key=lambda item: (str(item["task"]), -float(item["score"]), str(item["model"]).casefold()),
    )
    lines = [
        "| Task | Protocol | Metric | Score | Model | Backbone | Encoder | Date | Link |",
        "| --- | --- | --- | ---: | --- | --- | --- | --- | --- |",
    ]
    for item in ordered:
        link = f"[Artifact]({item['url']})" if item.get("url") else "—"
        lines.append(
            f"| `{item['task']}` | `{item['protocol']}` | {_escape_cell(str(item['metric']))} "
            f"| {float(item['score']):.4f} | {_escape_cell(str(item['model']))} "
            f"| {_escape_cell(str(item['backbone']))} | {_escape_cell(str(item['encoder']))} "
            f"| {item['date']} | {link} |"
        )
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scip scorecard",
        description="Build, validate, and render community benchmark scorecards from EvalKit runs.",
    )
    sub = parser.add_subparsers(dest="command")

    add = sub.add_parser("add", help="create a sanitized scorecard JSON from `scip eval score` summary.json")
    add.add_argument("--summary", required=True, type=Path, help="path to EvalKit summary.json")
    add.add_argument("--model", required=True, help="submission or checkpoint display name")
    add.add_argument("--backbone", required=True, help="LLM backbone name, e.g. zai-org/GLM-5.3-Flash-BF16")
    add.add_argument("--encoder", required=True, help="scientific encoder name, e.g. scGPT whole-human")
    add.add_argument("--projector", default="", help="optional projector ID or checkpoint path")
    add.add_argument("--url", default="", help="optional HTTPS link to weights, code, or paper")
    add.add_argument("--submitted-by", default="", help="optional GitHub handle")
    add.add_argument("--date", default=None, help="evaluation date (YYYY-MM-DD, default today)")
    add.add_argument("--notes", default="", help="optional short evaluation note")
    add.add_argument("--out", type=Path, help="write JSON entry to this file instead of stdout")
    add.add_argument("--markdown", action="store_true", help="also print the PR-ready Markdown row")

    val = sub.add_parser("validate", help="validate scorecard JSON files under a directory or file")
    val.add_argument("path", nargs="?", type=Path, default=DEFAULT_ENTRIES_DIR)

    ren = sub.add_parser("render", help="render validated scorecard entries as a Markdown table")
    ren.add_argument("path", nargs="?", type=Path, default=DEFAULT_ENTRIES_DIR)
    ren.add_argument("--out", type=Path, help="optional output Markdown file")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "add":
        summary = json.loads(args.summary.read_text(encoding="utf-8"))
        entry = build_entry(
            summary,
            model=args.model,
            backbone=args.backbone,
            encoder=args.encoder,
            projector=args.projector,
            url=args.url,
            submitted_by=args.submitted_by,
            date=args.date,
            notes=args.notes,
        )
        encoded = json.dumps(entry, indent=2, ensure_ascii=False) + "\n"
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(encoded, encoding="utf-8")
            print(args.out)
        else:
            print(encoded, end="")
        if args.markdown:
            print(format_eval_markdown(entry))
        return

    if args.command == "validate":
        entries, errors = validate_directory(args.path)
        if errors:
            for err in errors:
                print(f"ERROR: {err}", file=sys.stderr)
            raise SystemExit(1)
        print(f"Validated {len(entries)} scorecard entry(ies) under {args.path}.")
        return

    if args.command == "render":
        entries, errors = validate_directory(args.path)
        if errors:
            for err in errors:
                print(f"ERROR: {err}", file=sys.stderr)
            raise SystemExit(1)
        table = render_markdown(entries) + "\n"
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(table, encoding="utf-8")
            print(args.out)
        else:
            print(table, end="")
        return

    parser.print_help()
