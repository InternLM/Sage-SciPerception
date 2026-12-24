---
title: scip-eval CLI
linkTitle: scip-eval
description: Command-line flags, output schemas, and Python scoring entry points for EvalKit.
weight: 30
icon: fa-solid fa-terminal
---

`scip-eval` is the console entry point of [EvalKit](https://github.com/InternLM/Sage-SciPerception/tree/main/evalkit). Scoring runs on CPU with Python 3.12+ and [uv](https://docs.astral.sh/uv/), and needs neither `torch`, `transformers`, nor network access.

## Global usage {#usage}

Install via `pip install scipkit` (providing both `scip` and `scip-eval`), or run directly from a repository checkout:

```bash
scip --version
scip list --json
scip doctor --json
scip eval score --task <TASK> --references <PATH> --responses <PATH> [--out-dir <PATH>] [--only-responded] [--workers <N>] [--format {json,markdown}]
```

`scip-eval` (or `scip eval`) exposes `list`, `doctor`, and `score`, and accepts `--dataset` as an alias for `--task` (`scip scorecard` also builds, validates, and renders community benchmark scorecards). The current `scipkit` version is `0.4.0`.

## `scip-eval score` options {#score}

| Option | Required | Description |
|---|---|---|
| `--task`, `--dataset` | Yes | Registered dataset task ID from `evalkit.datasets.DATASETS` (29 tasks): `astro-desi`, `atom3d-psr`, `audio-beans`, `beacon-ncrna`, `cat-oc20`, `em-uhcsdb`, `eo-eurosat`, `epi-encode`, `gue-splice`, `hep-jetclass`, `hpancreas`, `llm4mat-jarvis`, `med3d-ct`, `micro-bbbc021`, `mol-multispectra`, `mol3d-qm9`, `mpbind-ba1`, `msms-massspecgym`, `neuro-fmri`, `nmr-elucidation`, `pde-well`, `qm9s-allspectra`, `scits-neu06`, `scits-phu01`, `sensor-pamap2`, `simxrd-ol`, `video-livecell`, `weather-era5`, `wsi-pathology`. See [Registered datasets](/docs/guides/evaluation/#datasets). |
| `--references` | Yes | Path to the frozen dataset reference file or directory (e.g., SciTS `meta_data.jsonl`). |
| `--responses` | Yes | Path to predictions JSONL containing `eval_id`, `content`, and optional `status` / `run_id`. |
| `--out-dir` | No | Directory where `summary.json` and `scores.jsonl` are written. |
| `--only-responded` | No | Score only frozen IDs that appear in `--responses`, marking `scope` as a subset. By default all frozen IDs are scored, with absent IDs treated as empty content. |
| `--workers` | No | Worker processes for datasets with parallel metrics such as `qm9s-allspectra` (default: `1`). |
| `--format` | No | Stdout output format: `json` (default) or `markdown` summary table. |

Most datasets require only the Python 3.12 standard library on CPU; optional runtime extras apply to `atom3d-psr` (`scipy`, with `lmdb` only for raw LMDB input extraction), `hpancreas` (`h5py`), `mol-multispectra` (`rdkit`), and `qm9s-allspectra` / `nmr-elucidation` (`rdkit`, `myopic-mces`, `pulp`). The command prints `summary.json` to stdout.

## Output files {#outputs}

When `--out-dir` is given, `evalkit.score.write_outputs` writes two files. Envelope fields (`task`, `dataset`, `protocol`, `source`, `references_sha256`, `scope`, `responses`, `run`) are shared, while metric keys and per-item fields follow the selected dataset protocol (for `scits-neu06`, shown below):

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
    workers=1,
)
write_outputs(result, Path("/path/to/run/score"))
```

`evalkit.contract.read_predictions` enforces run consistency: if a JSONL file mixes records from multiple `run_id` values, or mixes bound and unbound records, scoring fails instead of aggregating across runs.

> [!TIP] Training preflight CLI
> TrainKit also exposes `scip-train preflight` for measuring token counts, XTuner packing, and collator alignment on CPU before training (`scip-train neu06-preflight` remains available as an alias). See the [Training guide](/docs/guides/training/#preflight).
