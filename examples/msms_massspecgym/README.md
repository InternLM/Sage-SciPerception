# MassSpecGym Tandem Mass Spectrometry (`msms-massspecgym`)

This example runs the released `glm-5.3-flash/msms/msms-massspecgym` projector together with the calibrated DreaMS readout (`encoders/msms/msms-massspecgym/`) for 8-way isomeric molecular structure retrieval from tandem mass spectra (**MassSpecGym** official MCES-disjoint holdout, 2D RDKit-canonicalized candidate SMILES). [`infer_msms_massspecgym.py`](infer_msms_massspecgym.py) projects variable-length standardized DreaMS peak tokens (`[<=65, 1024]`) plus the calibrated 8-choice readout side channel into `[<=65, 4096]` `GLM-5.3-Flash-BF16` embeddings in pure PyTorch.

## Benchmark results (frozen 2,819-molecule MCES-disjoint test set)

Evaluated under EvalKit protocol `massspecgym-v1` (0 InChIKey14 / 2D-SMILES overlap, `REFERENCES_SHA256 = 88195655…17fb`, 12.5% uniform random chance):

| Method | Acc@1 (%) ↑ | Macro-F1 (%) ↑ | Correct / N | Invalid / Missing |
| --- | ---: | ---: | ---: | ---: |
| `GLM-5.3-Flash-BF16` peak-list text baseline | 12.06 | 15.22 | 340 / 2,819 | 0 / 0 |
| Frozen DreaMS SSL + calibrated readout (Gate 1) | 35.93 | 35.93 | 1,013 / 2,819 | 0 / 0 |
| **DreaMS Projector (`hf-3198`) → `GLM-5.3-Flash-BF16`** | **36.08** | **36.09** | **1,017 / 2,819** | **0 / 0** |

## Inputs

| Input | Source | Revision / Digest | License |
| --- | --- | --- | --- |
| MassSpecGym MS/MS benchmark | [`roman-bushuiev/MassSpecGym`](https://huggingface.co/datasets/roman-bushuiev/MassSpecGym) | `018a9542…dd8c` (`REFERENCES_SHA256 = 88195655…17fb`) | MIT |
| Frozen MS/MS encoder | DreaMS SSL (`ssl_model.ckpt`) | SHA-256 `4b73da58…6fef` | MIT |
| Calibrated MS/MS readout | [`internlm/Sage-SciPerception`](https://huggingface.co/internlm/Sage-SciPerception/tree/main/encoders/msms/msms-massspecgym) (`readout.pt`) | SHA-256 `0a744343…6931` | Apache-2.0 |
| GLM-5.3-Flash-BF16 | [`zai-org/GLM-5.3-Flash-BF16`](https://huggingface.co/zai-org/GLM-5.3-Flash-BF16) | `f9fed3bbc82291073373d67452e9f25317ef7577` | See upstream |
| MS/MS projector (`hf-3198`) | [`internlm/Sage-SciPerception`](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/msms/msms-massspecgym) | `projector.safetensors` SHA-256 `805e6774…f9eb` | Apache-2.0 |
| 2-row training sample (`sage-training-data-v1`) | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/msms/msms-massspecgym) | `scip-msms-massspecgym-dreams-v1` | MIT |

## Quickstart

### 1. Dry-run projector verification from the 2-row sample slice (CPU)

```bash
pip install "scipkit[infer]"

scip download glm-5.3-flash/msms/msms-massspecgym --local-dir ./checkpoints
hf download internlm/Sage-SciPerception-Training --repo-type dataset \
  --include "samples/msms/msms-massspecgym/*" --local-dir ./training-samples

python examples/msms_massspecgym/infer_msms_massspecgym.py \
  --sample-features ./training-samples/samples/msms/msms-massspecgym/features \
  --row 0 \
  --projector-dir ./checkpoints/projectors/glm-5.3-flash/msms/msms-massspecgym \
  --dry-run
```

### 2. Score predictions on CPU with EvalKit

```bash
scip eval score --task msms-massspecgym \
  --references /path/to/test_references.jsonl \
  --responses /path/to/responses.jsonl \
  --out-dir /path/to/score
```
