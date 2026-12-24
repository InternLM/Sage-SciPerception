# Sage-SciPerception v0.1.0

> Initial public source release and nine task-specific projector checkpoints.

---

LLMS index: [llms.txt](/Sage-SciPerception/llms.txt)

---

**v0\.1\.0 · 2026-11-06**
- [View release](https://github.com/InternLM/Sage-SciPerception/releases/tag/v0.1.0)
- [Source · tar\.gz](https://github.com/InternLM/Sage-SciPerception/archive/refs/tags/v0.1.0.tar.gz)
- [Source · zip](https://github.com/InternLM/Sage-SciPerception/archive/refs/tags/v0.1.0.zip)
- [InternLM\/Sage\-SciPerception](https://github.com/InternLM/Sage-SciPerception)

The initial public release pairs the Git tag `v0.1.0` with the [Hugging Face snapshot `7c228fc03394027fed19bda1ff26388394b0031a`](https://huggingface.co/internlm/Sage-SciPerception/tree/7c228fc03394027fed19bda1ff26388394b0031a). Use the tag for source and the snapshot for the component index, configurations, and weights.

## Included in the release

- Nine task-specific projectors for GLM-5.3-Flash. Each component provides a `config.json` and `projector.safetensors`. The [published results](/blog/introducing-sage-sciperception/#published-results) list the score for each checkpoint.
- The projector architecture and loader, a CIF inference example using vLLM `prompt_embeds`, bilingual project documentation, and citation metadata.

Apache 2.0 license metadata and the EvalKit and TrainKit packages landed on `main` after the tag. See the [November milestone](/release/2026-11-main/) for those changes.
