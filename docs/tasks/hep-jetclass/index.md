# hep/hep-jetclass (CERN JetClass-II Particle Jets)

> Checkpoint interface and evaluation parameters for glm-5.3-flash/hep/hep-jetclass.

---

LLMS index: [llms.txt](/Sage-SciPerception/llms.txt)

---

Technical interface and evaluation parameters for `glm-5.3-flash/hep/hep-jetclass`; see [Modality overview](/modalities/engineering/radar/) for background and datasets.

| Field | Value |
|---|---|
| Task ID | `glm-5.3-flash/hep/hep-jetclass` |
| Backbone revision | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| Frozen encoder | `ParT_full.pt (Particle Transformer)` |
| Architecture | `atom` (`feature_dim=128`, `hidden_dim=1024`, `max_atoms=65`, `side_dim=10`, `output_dim=4096`) |
| EvalKit dataset | [`hep-jetclass`](/docs/guides/evaluation/#datasets) (`jetclass2-10class-v1`, 2,500 shard-disjoint LHC jets, stdlib CPU) |
| Published score | Macro-F1 **66.97%** · Accuracy **66.92%** (step 2394; +47.73 pp vs text baseline `19.24%`) |
| Checkpoint | [Projector (`internlm/Sage-SciPerception`)](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/hep/hep-jetclass) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/hep/hep-jetclass/config.json) |
| Training sample | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/hep/hep-jetclass) (`samples/hep/hep-jetclass`, config `hep-jetclass`) |

## Download & CPU verification

```bash
pip install "scipkit[infer]"
scip download glm-5.3-flash/hep/hep-jetclass --local-dir ./checkpoints
scip eval score --task hep-jetclass \
  --references /path/to/test_references.jsonl \
  --responses /path/to/responses.jsonl --out-dir /path/to/score
```
