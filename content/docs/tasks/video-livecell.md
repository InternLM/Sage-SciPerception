---
title: video/video-livecell (LIVECell Time-Lapse Microscopy Video)
linkTitle: video/video-livecell
description: Checkpoint interface and evaluation parameters for glm-5.3-flash/video/video-livecell.
weight: 280
---

Technical interface and evaluation parameters for `glm-5.3-flash/video/video-livecell`; see [Modality overview](/modalities/biology/microscopy/) for background and datasets.

| Field | Value |
|---|---|
| Task ID | `glm-5.3-flash/video/video-livecell` |
| Backbone revision | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| Frozen encoder | `facebook/vjepa2-vitl-fpc64-256` |
| Architecture | `atom` (`feature_dim=1024`, `hidden_dim=1024`, `max_atoms=40`, `side_dim=8`, `output_dim=4096`) |
| EvalKit dataset | [`video-livecell`](/docs/guides/evaluation/#datasets) (`livecell-timelapse-v1`, 1,008 unseen-well 8-frame clips, stdlib CPU) |
| Published score | Macro-F1 **100.00%** · Accuracy **100.00%** (step 500; +91.75 pp vs text baseline `8.25%`) |
| Checkpoint | [Projector (`internlm/Sage-SciPerception`)](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/video/video-livecell) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/video/video-livecell/config.json) |
| Training sample | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/video/video-livecell) (`samples/video/video-livecell`, config `video-livecell`) |

## Download & CPU verification

```bash
pip install "scipkit[infer]"
scip download glm-5.3-flash/video/video-livecell --local-dir ./checkpoints
scip eval score --task video-livecell \
  --references /path/to/test_references.jsonl \
  --responses /path/to/responses.jsonl --out-dir /path/to/score
```
