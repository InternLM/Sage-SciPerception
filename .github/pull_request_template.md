## Summary

<!-- Describe what this PR adds or fixes. -->

## Extension seam touched

- [ ] **Encoder / Data** (`sage-training-data-v1`, preprocessing, or feature export)
- [ ] **Projector** (`modeling_projector.py`, `load_projector.py`, config)
- [ ] **Backbone** (`ProjectorSession`, chat template, vLLM serving example)
- [ ] **Task / Verifier** (`EvalDataset` in `evalkit`, CLI, unit fixtures)
- [ ] **Benchmark Scorecard** (`scorecards/entries/*.json` generated from `scip eval score --format markdown`)
- [ ] **Docs / Packaging / CI**

## Benchmark scorecard (optional)

<!-- If submitting a benchmark result, paste `scip eval score --format markdown` output below and include your entry under `scorecards/entries/`. -->

## Verification checklist

- [ ] Added or updated small CPU unit tests (see `tests/test_contributor_fixtures.py`)
- [ ] Ran `scip scorecard validate` (if adding/updating `scorecards/entries/`)
- [ ] Ran `bash scripts/check.sh changed` (or full suite `bash scripts/check.sh`, covering ruff, pytest, and `tests/test_public_sanitization.py`)
