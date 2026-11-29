---
title: scip-eval CLI
linkTitle: scip-eval
description: Command-line flags, output schemas, and Python scoring entry points for EvalKit.
weight: 30
icon: fa-solid fa-terminal
---

`scip-eval` is the console entry point of [EvalKit](https://github.com/InternLM/Sage-SciPerception/tree/main/evalkit). Scoring runs on CPU with Python 3.12+ and [uv](https://docs.astral.sh/uv/), and needs neither `torch`, `transformers`, nor network access.

## Global usage {#usage}

```bash
uv run --project evalkit scip-eval --version
uv run --project evalkit scip-eval score --task <TASK> --references <PATH> --responses <PATH> [--out-dir <PATH>] [--only-responded]
```

The current package version is `0.1.0`.

## `scip-eval score` options {#score}

| Option | Required | Description |
|---|---|---|
| `--task` | Yes | Registered dataset task ID from `evalkit.datasets.DATASETS` (currently `scits-neu06`). |
| `--references` | Yes | Path to the frozen dataset reference file (e.g., SciTS `meta_data.jsonl`). |
| `--responses` | Yes | Path to predictions JSONL containing `eval_id`, `content`, and optional `status` / `run_id`. |
| `--out-dir` | No | Directory where `summary.json` and `scores.jsonl` are written. |
| `--only-responded` | No | Score only frozen IDs that appear in `--responses`, marking `scope` as a subset. By default all frozen IDs are scored, with absent IDs treated as empty content. |

The command prints `summary.json` to stdout.

## Output files {#outputs}

When `--out-dir` is given, `evalkit.score.write_outputs` writes two files:

- **`summary.json`**: contains `task`, `dataset`, `protocol`, `source`, `classes`, `references_sha256`, `rules`, `scope`, `responses` (`path`, `unique_ids`, `superseded_records`, `unexpected_ids`), `run` (`bound`, `run_id`, `unbound_records`), `rows`, `macro_f1`, `accuracy`, `correct`, `invalid`, `missing`, `statuses`, and `per_class`.
- **`scores.jsonl`**: one JSON object per scored item with `eval_id`, `reference`, `prediction`, `valid`, `correct`, and `status`.

## Python API {#python}

```python
from pathlib import Path
from evalkit.score import score_files, write_outputs

result = score_files(
    "scits-neu06",
    Path("/path/to/SciTS/meta_data.jsonl"),
    Path("/path/to/run/responses.jsonl"),
    only_responded=False,
)
write_outputs(result, Path("/path/to/run/score"))
```

`evalkit.contract.read_predictions` enforces run consistency: if a JSONL file mixes records from multiple `run_id` values, or mixes bound and unbound records, scoring fails instead of aggregating across runs.

> [!TIP] Training preflight CLI
> TrainKit also exposes `scip-train preflight` for measuring token counts, XTuner packing, and collator alignment on CPU before training (`scip-train neu06-preflight` remains available as an alias). See the [Training guide](/docs/guides/training/#preflight).
