# med3d/med3d-ct (OrganMNIST3D 64³ CT)

> Checkpoint interface and evaluation parameters for glm-5.3-flash/med3d/med3d-ct.

---

LLMS index: [llms.txt](/Sage-SciPerception/llms.txt)

---

Technical interface and evaluation parameters for `glm-5.3-flash/med3d/med3d-ct`; see [Modality overview](/modalities/medicine/eeg/) for background and datasets.

| Field | Value |
|---|---|
| Task ID | `glm-5.3-flash/med3d/med3d-ct` |
| Backbone revision | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| Frozen encoder | `GoodBaiBai88/M3D-CLIP` |
| Architecture | `atom` (`feature_dim=768`, `hidden_dim=1024`, `max_atoms=66`, `side_dim=11`, `output_dim=4096`) |
| EvalKit dataset | [`med3d-ct`](/docs/guides/evaluation/#datasets) (`medmnist3d-organ-v1`, 610 frozen 3D CT volumes, stdlib CPU) |
| Published score | Macro-F1 **90.05%** · Accuracy **89.34%** (step 1110; +80.86 pp vs text baseline `9.19%`) |
| Checkpoint | [Projector (`internlm/Sage-SciPerception`)](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/med3d/med3d-ct) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/med3d/med3d-ct/config.json) |
| Training sample | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/med3d/med3d-ct) (`samples/med3d/med3d-ct`, config `med3d-ct`) |

## Download & CPU verification

```bash
pip install "scipkit[infer]"
scip download glm-5.3-flash/med3d/med3d-ct --local-dir ./checkpoints
scip eval score --task med3d-ct \
  --references /path/to/test_references.jsonl \
  --responses /path/to/responses.jsonl --out-dir /path/to/score
```
