---
title: sensor/sensor-pamap2 (PAMAP2 100 Hz IMU)
linkTitle: sensor/sensor-pamap2
description: Checkpoint interface and evaluation parameters for glm-5.3-flash/sensor/sensor-pamap2.
weight: 180
---

Technical interface and evaluation parameters for `glm-5.3-flash/sensor/sensor-pamap2`; see [Modality overview](/modalities/medicine/ecg/) for background and datasets.

| Field | Value |
|---|---|
| Task ID | `glm-5.3-flash/sensor/sensor-pamap2` |
| Backbone revision | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| Frozen encoder | `AutonLab/MOMENT-1-base` |
| Architecture | `atom` (`feature_dim=776`, `hidden_dim=1024`, `max_atoms=40`, `side_dim=12`, `output_dim=4096`) |
| EvalKit dataset | [`sensor-pamap2`](/docs/guides/evaluation/#datasets) (`pamap2-har-subject-disjoint-v1`, 1,003 unseen-subject windows, stdlib CPU) |
| Published score | Macro-F1 **88.32%** · Accuracy **90.93%** (step 624; beats text baseline `22.24%` and Gate 1 `87.98%`) |
| Checkpoint | [Projector (`internlm/Sage-SciPerception`)](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/sensor/sensor-pamap2) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/sensor/sensor-pamap2/config.json) |
| Training sample | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/sensor/sensor-pamap2) (`samples/sensor/sensor-pamap2`, config `sensor-pamap2`) |

## Download & CPU verification

```bash
pip install "scipkit[infer]"
scip download glm-5.3-flash/sensor/sensor-pamap2 --local-dir ./checkpoints
scip eval score --task sensor-pamap2 \
  --references /path/to/test_references.jsonl \
  --responses /path/to/responses.jsonl --out-dir /path/to/score
```
