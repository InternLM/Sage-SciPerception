# Community Benchmark Scorecards

Submit reproducible benchmark results produced with frozen [EvalKit](../evalkit/) protocols (`scip eval score --format markdown`) via Pull Request.

## Current Verified Entries

| Task | Protocol | Metric | Score | Model | Backbone | Encoder | Date | Link |
| --- | --- | --- | ---: | --- | --- | --- | --- | --- |
| `hpancreas` | `scgpt-hpancreas-v1` | Macro-F1 | 0.7973 | Sage-SciPerception (sc-rna/hpancreas) | zai-org/GLM-5.3-Flash-BF16 | scGPT whole-human (B0 readout) | 2026-12-03 | [Artifact](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/sc-rna/hpancreas) |
| `scits-neu06` | `scits-neu06-v1` | Macro-F1 | 0.7201 | Sage-SciPerception (eeg/neu06) | zai-org/GLM-5.3-Flash-BF16 | REVE-Base | 2026-12-01 | [Artifact](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/eeg/neu06) |

Regenerate this table anytime with:

```bash
scip scorecard render scorecards/entries
```

## How to Submit a Scorecard PR (3 steps)

### 1. Score predictions on the full frozen test set

Run `scip eval score` without `--only-responded` so the full frozen protocol is scored and written to `summary.json`:

```bash
scip eval score --task hpancreas \
  --references /path/to/demo_test.h5ad \
  --responses /path/to/responses.jsonl \
  --out-dir ./run/score \
  --format markdown
```

Keep the printed Markdown table — paste it into your PR description under **Benchmark scorecard**.

### 2. Generate and validate a sanitized JSON entry

Convert `./run/score/summary.json` into a clean `scip-scorecard-v1` file under `scorecards/entries/` (local filesystem paths are stripped automatically):

```bash
scip scorecard add \
  --summary ./run/score/summary.json \
  --model "MyProjector (sc-rna/hpancreas)" \
  --backbone "Qwen/Qwen3-8B" \
  --encoder "scGPT whole-human" \
  --url "https://huggingface.co/org/my-projector" \
  --submitted-by "your-github-handle" \
  --out scorecards/entries/my-submission-hpancreas.json \
  --markdown

scip scorecard validate scorecards/entries
```

### 3. Open a Pull Request

1. Commit your new file under `scorecards/entries/<slug>.json` (and optionally refresh the rendered table above via `scip scorecard render scorecards/entries`).
2. Paste the `scip eval score --format markdown` output into the PR template's **Benchmark scorecard** section.
3. CI automatically validates all `scorecards/entries/*.json` files via [`tests/test_scorecard.py`](../tests/test_scorecard.py) and [`tests/test_public_sanitization.py`](../tests/test_public_sanitization.py).

## Schema (`scip-scorecard-v1`)

| Field | Required | Rule |
| --- | --- | --- |
| `schema` | yes | Must be `"scip-scorecard-v1"` |
| `task` | yes | Must be a registered EvalKit task (`scip list`) |
| `protocol` | yes | Must match the registered dataset's frozen `protocol` |
| `metric` | yes | Primary EvalKit metric label |
| `score` | yes | Finite numeric primary score from `summary.json` |
| `scope` | yes | Must be `"full frozen test set"` (no subset scores) |
| `model`, `backbone`, `encoder` | yes | Non-empty display strings |
| `date` | yes | ISO date (`YYYY-MM-DD`) |
| `projector`, `url`, `submitted_by`, `notes` | no | Optional metadata (`url` must start with `https://`; no local paths) |
