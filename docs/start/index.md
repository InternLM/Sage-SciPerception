# Get started

> Download a task-specific projector and verify it on CPU.

---

LLMS index: [llms.txt](/Sage-SciPerception/llms.txt)

---

This first step needs no language-model download or GPU.

1. Download a projector by its task ID.
1. Load it on CPU.
1. Compare the printed values with the expected output.
{.steps}

## Download a projector {#download}

```bash
pip install "scipkit[infer]"   # or CPU-only scoring/download: pip install scipkit
scip doctor
scip download glm-5.3-flash/cif/jarvis --local-dir ./checkpoints
```

The selected checkpoint, task configuration, and repository index are saved under `checkpoints/`. If you are working from a local git checkout instead of PyPI, run `pip install -e ".[infer]"` inside the repository root.

> [!TIP] Another task or language-model version
> List registered tasks with `scip list`, or browse all checkpoint IDs in the [HF component index](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/README.md). `load_projector.download_projector(...)` is also exposed for Python workflows.

## Verify on CPU {#verify}

Run this from the directory containing `./checkpoints`:

```python
from load_projector import load_projector

projector, config = load_projector(
    "checkpoints/projectors/glm-5.3-flash/cif/jarvis", device="cpu"
)
print(config["task"])
print(sum(p.numel() for p in projector.parameters()))
print(config["output_dim"])
```

Expected output:

```text
cif/jarvis
4314304
4096
```

## Next steps {#next}

- [Tasks](/docs/tasks/) — Released projectors with metrics, scores, and checkpoint files.
- [Inference with vLLM](/docs/guides/inference/) — Send projected scientific vectors to a language-model service.
{.cards}

> [!NOTE]
> Scientific feature extraction and task-adapted scientific models are separate dependencies; some adapted scientific weights are not yet included in the release. Match each task's `scientific_inputs` before preparing predictions.
