---
title: msms/msms-massspecgym (MassSpecGym Tandem MS/MS Retrieval)
linkTitle: msms/msms-massspecgym
description: Checkpoint interface and evaluation parameters for glm-5.3-flash/msms/msms-massspecgym.
weight: 170
---

Technical interface and evaluation parameters for `glm-5.3-flash/msms/msms-massspecgym`; see [Mass Spectrometry](/modalities/chemistry/ms/) for modality background and datasets.

| Field | Value |
|---|---|
| Task ID | `glm-5.3-flash/msms/msms-massspecgym` |
| Backbone revision | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` (`frozen-fp8-single-node-ep8`) |
| Architecture | `atom` (`feature_dim=1024`, `hidden_dim=1024`, `index_dim=32`, `max_atoms=65`, `side_dim=8`, `side_hidden_dim=128`, `output_dim=4096`) |
| Input channels | Up to 65 standardized 1,024-dim frozen DreaMS SSL peak tokens (`[<=65, 1024]`, `float16`, precursor + up to 64 peaks) + calibrated 8-choice isomer retrieval `side` vector (`[8]`, `float32`, `temperature=1.4379`); `atom_numbering=false` |
| EvalKit dataset | [`msms-massspecgym`](/docs/guides/evaluation/#datasets) (`massspecgym-v1`, 2,819 official MCES-disjoint test molecules, stdlib CPU) |
| Published score | Acc@1 **36.08%** · Macro-F1 **36.09%** (`1,017 / 2,819`, step 3,198; beating `12.06%` peak-list text baseline and `35.93%` standalone readout) |
| Checkpoint & readout | [Projector (`internlm/Sage-SciPerception`)](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/msms/msms-massspecgym) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/msms/msms-massspecgym/config.json) · [Calibrated DreaMS readout](https://huggingface.co/internlm/Sage-SciPerception/tree/main/encoders/msms/msms-massspecgym) |
| Training sample | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/msms/msms-massspecgym) (`samples/msms/msms-massspecgym`, config `msms-massspecgym`) |

## Quick CPU dry-run & evaluation

[`examples/msms_massspecgym/infer_msms_massspecgym.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/msms_massspecgym/infer_msms_massspecgym.py) verifies the standalone MS/MS projector on the 2-row public slice in pure PyTorch:

```bash
pip install "scipkit[infer]"
scip download glm-5.3-flash/msms/msms-massspecgym --local-dir ./checkpoints
hf download internlm/Sage-SciPerception --include "encoders/msms/msms-massspecgym/*" --local-dir ./checkpoints
hf download internlm/Sage-SciPerception-Training --repo-type dataset \
  --include "samples/msms/msms-massspecgym/*" --local-dir ./training-samples

python examples/msms_massspecgym/infer_msms_massspecgym.py \
  --sample-features ./training-samples/samples/msms/msms-massspecgym/features \
  --row 0 \
  --projector-dir ./checkpoints/projectors/glm-5.3-flash/msms/msms-massspecgym \
  --dry-run

scip eval score --task msms-massspecgym \
  --references /path/to/test_references.jsonl \
  --responses /path/to/responses.jsonl --out-dir /path/to/score
```
