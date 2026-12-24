# audio/audio-beans (BEANS ENAbirds Bioacoustics)

> Checkpoint interface and evaluation parameters for glm-5.3-flash/audio/audio-beans.

---

LLMS index: [llms.txt](/Sage-SciPerception/llms.txt)

---

Technical interface and evaluation parameters for `glm-5.3-flash/audio/audio-beans`; see [Modality overview](/modalities/biology/bioacoustics/) for background and datasets.

| Field | Value |
|---|---|
| Task ID | `glm-5.3-flash/audio/audio-beans` |
| Backbone revision | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| Frozen encoder | `MIT/ast-finetuned-audioset-10-10-0.4593` |
| Architecture | `atom` (`feature_dim=768`, `hidden_dim=1024`, `max_atoms=65`, `side_dim=33`, `output_dim=4096`) |
| EvalKit dataset | [`audio-beans`](/docs/guides/evaluation/#datasets) (`beans-enabirds-v1`, 2,250 recording-disjoint 2s windows, stdlib CPU) |
| Published score | Macro-F1 **33.54%** · Micro-F1 **62.68%** · Sample-F1 **66.39%** (step 980; beats Gate 1 on Micro/Sample/EM) |
| Checkpoint | [Projector (`internlm/Sage-SciPerception`)](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/audio/audio-beans) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/audio/audio-beans/config.json) |
| Training sample | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/audio/audio-beans) (`samples/audio/audio-beans`, config `audio-beans`) |

## Download & CPU verification

```bash
pip install "scipkit[infer]"
scip download glm-5.3-flash/audio/audio-beans --local-dir ./checkpoints
scip eval score --task audio-beans \
  --references /path/to/test_references.jsonl \
  --responses /path/to/responses.jsonl --out-dir /path/to/score
```
