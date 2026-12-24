# Sage-SciPerception v0.2.1

> Unified scipkit package on PyPI, backbone-agnostic ProjectorSession, 9-modality client, and community contributor seams.

---

LLMS index: [llms.txt](/Sage-SciPerception/llms.txt)

---

**v0\.2\.1 · 2026-12-01**
- [View release](https://github.com/InternLM/Sage-SciPerception/releases/tag/v0.2.1)
- [Source · tar\.gz](https://github.com/InternLM/Sage-SciPerception/archive/refs/tags/v0.2.1.tar.gz)
- [Source · zip](https://github.com/InternLM/Sage-SciPerception/archive/refs/tags/v0.2.1.zip)
- [InternLM\/Sage\-SciPerception](https://github.com/InternLM/Sage-SciPerception)

`v0.2.1` is the first recommended PyPI release of **`scipkit`** (`pip install scipkit` or `pip install "scipkit[infer]"`), bundling `evalkit`, `trainkit`, `load_projector`, `modeling_projector`, and the unified `scip` CLI (`eval`, `train`, `list`, `doctor`, `download`). It also fixes base `scip` CLI startup when `torch` is not installed (`load_projector.py` and `src/scipkit/cli.py` defer `torch` imports until loading weights or running inference).

## Included in the release

- **PyPI package (`scipkit 0.2.1`) & Trusted Publishing**: Automated `build` + `Validate base wheel (no torch)` + OIDC publishing via [`.github/workflows/release.yml`](https://github.com/InternLM/Sage-SciPerception/blob/v0.2.1/.github/workflows/release.yml).
- **Backbone-agnostic `ProjectorSession`**: Generalized `evalkit.glm_prompt_embeds.GlmProjectorSession` (`scipkit.ProjectorSession`) to support custom `embed_key`, single-file `model.safetensors`, optional `template_kwargs`, and missing `eos_token_id`.
- **EvalKit CLI & 9-modality coverage**: Added `scip eval list [--json]`, `scip eval doctor [--json]`, and `scip eval score --format markdown`, along with all nine benchmark datasets (`llm4mat-jarvis`, `mpbind-ba1`, `qm9s-allspectra`, `scits-phu01`, `gue-splice`, `scits-neu06`, `beacon-ncrna`, `simxrd-ol`, `atom3d-psr`).
- **Unified inference client & contributor onboarding**: Added [`examples/vllm_projector.py`](https://github.com/InternLM/Sage-SciPerception/blob/v0.2.1/examples/vllm_projector.py), [`CONTRIBUTING.md`](https://github.com/InternLM/Sage-SciPerception/blob/v0.2.1/CONTRIBUTING.md), minimal fixture tests in [`tests/test_contributor_fixtures.py`](https://github.com/InternLM/Sage-SciPerception/blob/v0.2.1/tests/test_contributor_fixtures.py), and the [v0.3.0 Community Roadmap](https://github.com/InternLM/Sage-SciPerception/issues/17).
