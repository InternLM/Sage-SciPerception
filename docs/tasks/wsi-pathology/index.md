# wsi/wsi-pathology (PatchCamelyon WSI Histopathology)

> Checkpoint interface and evaluation parameters for glm-5.3-flash/wsi/wsi-pathology.

---

LLMS index: [llms.txt](/Sage-SciPerception/llms.txt)

---

Technical interface and evaluation parameters for `glm-5.3-flash/wsi/wsi-pathology`; see [Modality overview](/modalities/biology/microscopy/) for background and datasets.

| Field | Value |
|---|---|
| Task ID | `glm-5.3-flash/wsi/wsi-pathology` |
| Backbone revision | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| Frozen encoder | `owkin/phikon` |
| Architecture | `atom` (`feature_dim=768`, `hidden_dim=1024`, `max_atoms=22`, `side_dim=2`, `output_dim=4096`) |
| EvalKit dataset | [`wsi-pathology`](/docs/guides/evaluation/#datasets) (`pcam-camelyon16-v1`, 2,048 WSI-disjoint patches across 129 slides, stdlib CPU) |
| Published score | Macro-F1 **90.77%** · Accuracy **90.82%** (step 1200; +36.16 pp vs text baseline `54.61%`) |
| Checkpoint | [Projector (`internlm/Sage-SciPerception`)](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/wsi/wsi-pathology) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/wsi/wsi-pathology/config.json) |
| Training sample | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/wsi/wsi-pathology) (`samples/wsi/wsi-pathology`, config `wsi-pathology`) |

## Download & CPU verification

```bash
pip install "scipkit[infer]"
scip download glm-5.3-flash/wsi/wsi-pathology --local-dir ./checkpoints
scip eval score --task wsi-pathology \
  --references /path/to/test_references.jsonl \
  --responses /path/to/responses.jsonl --out-dir /path/to/score
```
