# eo/eo-eurosat (EuroSAT 13-Band Satellite EO)

> Checkpoint interface and evaluation parameters for glm-5.3-flash/eo/eo-eurosat.

---

LLMS index: [llms.txt](/Sage-SciPerception/llms.txt)

---

Technical interface and evaluation parameters for `glm-5.3-flash/eo/eo-eurosat`; see [Modality overview](/modalities/earth/weather/) for background and datasets.

| Field | Value |
|---|---|
| Task ID | `glm-5.3-flash/eo/eo-eurosat` |
| Backbone revision | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| Frozen encoder | `Clay-v1.5-Large` |
| Architecture | `atom` (`feature_dim=1024`, `hidden_dim=1024`, `max_atoms=65`, `side_dim=10`, `output_dim=4096`) |
| EvalKit dataset | [`eo-eurosat`](/docs/guides/evaluation/#datasets) (`eurosat-ms-spatial-v1`, 5,400 longitude-disjoint Sentinel-2 tiles, stdlib CPU) |
| Published score | Macro-F1 **94.69%** · Accuracy **96.41%** (step 854; beats text baseline `26.16%` and Gate 1 `94.41%`) |
| Checkpoint | [Projector (`internlm/Sage-SciPerception`)](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/eo/eo-eurosat) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/eo/eo-eurosat/config.json) |
| Training sample | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/eo/eo-eurosat) (`samples/eo/eo-eurosat`, config `eo-eurosat`) |

## Download & CPU verification

```bash
pip install "scipkit[infer]"
scip download glm-5.3-flash/eo/eo-eurosat --local-dir ./checkpoints
scip eval score --task eo-eurosat \
  --references /path/to/test_references.jsonl \
  --responses /path/to/responses.jsonl --out-dir /path/to/score
```
