# em/em-uhcsdb (UHCSDB SEM Microscopy)

> Checkpoint interface and evaluation parameters for glm-5.3-flash/em/em-uhcsdb.

---

LLMS index: [llms.txt](/Sage-SciPerception/llms.txt)

---

Technical interface and evaluation parameters for `glm-5.3-flash/em/em-uhcsdb`; see [Modality overview](/modalities/materials/xrd/) for background and datasets.

| Field | Value |
|---|---|
| Task ID | `glm-5.3-flash/em/em-uhcsdb` |
| Backbone revision | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| Frozen encoder | `facebook/dinov2-base` |
| Architecture | `atom` (`feature_dim=768`, `hidden_dim=1024`, `max_atoms=48`, `side_dim=7`, `output_dim=4096`) |
| EvalKit dataset | [`em-uhcsdb`](/docs/guides/evaluation/#datasets) (`uhcsdb-microconstituent-v1`, 231 specimen-disjoint SEM micrographs, stdlib CPU) |
| Published score | Macro-F1 **61.38%** · Accuracy **81.39%** (step 897; +54.36 pp vs text baseline `7.02%`) |
| Checkpoint | [Projector (`internlm/Sage-SciPerception`)](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/em/em-uhcsdb) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/em/em-uhcsdb/config.json) |
| Training sample | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/em/em-uhcsdb) (`samples/em/em-uhcsdb`, config `em-uhcsdb`) |

## Download & CPU verification

```bash
pip install "scipkit[infer]"
scip download glm-5.3-flash/em/em-uhcsdb --local-dir ./checkpoints
scip eval score --task em-uhcsdb \
  --references /path/to/test_references.jsonl \
  --responses /path/to/responses.jsonl --out-dir /path/to/score
```
