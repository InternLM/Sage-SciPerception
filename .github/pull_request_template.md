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
- [ ] Ran `ruff check src evalkit trainkit tests load_projector.py modeling_projector.py examples`
- [ ] Ran `pytest tests evalkit/tests trainkit/tests`
- [ ] Verified `tests/test_public_sanitization.py` passes (no local paths, credentials, or internal hosts)
