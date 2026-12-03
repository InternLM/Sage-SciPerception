# November 2026 main branch milestone

> A post-v0.1.0 changelog of public code, tests, and accompanying documentation.

---

LLMS index: [llms.txt](/Sage-SciPerception/llms.txt)

---

This milestone records changes after [v0.1.0](/release/0.1.0/) on the public `main` branch and the accompanying homepage documentation. The linked commits and pull requests identify the source for each change.

## License and first public packages

- Added the Apache License 2.0 to the repository. [Commit 4b33078](https://github.com/InternLM/Sage-SciPerception/commit/4b3307860c9c4b6872dcaa4c27aa53a7a9c623f0)
- Published EvalKit with the initial SciTS NEU06 evaluation protocol, CPU scoring, and a generation example. [Commit 834e2da](https://github.com/InternLM/Sage-SciPerception/commit/834e2daf31342ccd0fa3bf53191ca8e84bff1219)
- Published TrainKit with an XTuner recipe for the NEU06 projector. [Commit cd136ec](https://github.com/InternLM/Sage-SciPerception/commit/cd136ec7d9f3a1bfe2cacf19cfcdceb62faa4309)

## Tests and support for nine modalities

- Added GitHub Actions CI and root projector CPU tests, then expanded CPU dependency coverage and refreshed the evaluation docs. [PR #1](https://github.com/InternLM/Sage-SciPerception/pull/1), [PR #3](https://github.com/InternLM/Sage-SciPerception/pull/3)
- Extended TrainKit and the shared projector and prompt code across all nine `atom` modalities. [PR #2](https://github.com/InternLM/Sage-SciPerception/pull/2)
- Documented the nine-modality TrainKit recipe and multi-object prompt inputs on the homepage. [PR #4](https://github.com/InternLM/Sage-SciPerception/pull/4)
- Added all nine EvalKit datasets, the variable-length prompt session, and expanded CI coverage. [PR #5](https://github.com/InternLM/Sage-SciPerception/pull/5)
- Updated the repository results table and synced the website's dataset and CLI documentation on the `homepage` branch. [PR #6](https://github.com/InternLM/Sage-SciPerception/pull/6), [PR #7](https://github.com/InternLM/Sage-SciPerception/pull/7)
