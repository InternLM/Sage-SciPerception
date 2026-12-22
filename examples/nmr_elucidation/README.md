# 1H + 13C NMR Structure Elucidation (`nmr-elucidation`)

This example runs the released `glm-5.3-flash/nmr/nmr-elucidation` projector together with the frozen 1D ResNet-Transformer NMR encoder (`encoders/nmr/nmr-elucidation/`) for de novo molecular structure elucidation from pure 1H-NMR and 13C-NMR spectra (derived from Alberts et al. 2024 / Zenodo `14770232` via `fedeotto/nmiracle-datasets`). [`infer_nmr_projector.py`](infer_nmr_projector.py) projects 64 standardized spectral tokens (`[64, 256]`) with discrete spectrum-type IDs (`0 = 1H-NMR`, `1 = 13C-NMR`) and 64-dim calibrated functional-group side probabilities into `[64, 4096]` `GLM-5.3-Flash-BF16` embeddings in pure PyTorch.

## Benchmark results (frozen 2,000-molecule test set)

Evaluated under EvalKit protocol `alberts-nmr-v1` (0 canonical SMILES/InChIKey overlap with train/val, `REFERENCES_SHA256 = 8c7d5436…98f7`):

| Method | Acc@1 (%) ↑ | Valid SMILES | Morgan Tanimoto ↑ | MACCS ↑ | FGSim ↑ | MCES ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `GLM-5.3-Flash-BF16` peak-table text baseline | 0.10 | 897 / 2,000 | 0.0489 | 0.1450 | 0.1962 | 10.8463 |
| Frozen NMR encoder + readout (Gate 1) | 70.80 | 2,000 / 2,000 | 0.8314 | — | — | 1.3768 |
| **NMR Projector (`hf-1914`) → `GLM-5.3-Flash-BF16`** | **56.75** | **1,900 / 2,000** | **0.7372** | **0.8618** | **0.9046** | **2.2545** |

## Inputs

| Input | Source | Revision / Digest | License |
| --- | --- | --- | --- |
| 1H + 13C NMR spectra | [`fedeotto/nmiracle-datasets`](https://huggingface.co/datasets/fedeotto/nmiracle-datasets) (Zenodo `14770232`) | `c7df22b9…cb34` (`REFERENCES_SHA256 = 8c7d5436…98f7`) | CDLA-Sharing-1.0 |
| Frozen NMR encoder & readout | [`internlm/Sage-SciPerception`](https://huggingface.co/internlm/Sage-SciPerception/tree/main/encoders/nmr/nmr-elucidation) | `encoder.pt` SHA-256 `82eabe3d…490e` | Apache-2.0 |
| GLM-5.3-Flash-BF16 | [`zai-org/GLM-5.3-Flash-BF16`](https://huggingface.co/zai-org/GLM-5.3-Flash-BF16) | `f9fed3bbc82291073373d67452e9f25317ef7577` | See upstream |
| NMR projector (`hf-1914`) | [`internlm/Sage-SciPerception`](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/nmr/nmr-elucidation) | `projector.safetensors` SHA-256 `e6ccd977…b592` | Apache-2.0 |
| 2-row training sample (`sage-training-data-v1`) | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/nmr/nmr-elucidation) | `scip-nmr-alberts-1h13c-v1` | CDLA-Sharing-1.0 |

## Quickstart

### 1. Dry-run projector verification from the 2-row sample slice (CPU)

```bash
pip install "scipkit[infer]"

scip download glm-5.3-flash/nmr/nmr-elucidation --local-dir ./checkpoints
hf download internlm/Sage-SciPerception-Training --repo-type dataset \
  --include "samples/nmr/nmr-elucidation/*" --local-dir ./training-samples

python examples/nmr_elucidation/infer_nmr_projector.py \
  --sample-features ./training-samples/samples/nmr/nmr-elucidation/features \
  --row 0 \
  --projector-dir ./checkpoints/projectors/glm-5.3-flash/nmr/nmr-elucidation \
  --device cpu
```

### 2. Score predictions on CPU with EvalKit

```bash
scip eval score --task nmr-elucidation \
  --references /path/to/test_references.jsonl \
  --responses /path/to/responses.jsonl \
  --out-dir /path/to/score
```
