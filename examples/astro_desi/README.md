# DESI Optical Spectrum Redshift Estimation (`astro-desi`)

This example runs the released `glm-5.3-flash/astro-spectra/astro-desi` projector together with the calibrated SpecFormer redshift readout (`encoders/astro-spectra/astro-desi/readout.pt`) on extragalactic optical spectra from the **DESI EDR SV3** survey (`MultimodalUniverse/desi`, 7,781 wavelength pixels spanning 3600–9824 Å). [`infer_astro_desi.py`](infer_astro_desi.py) implements `SpecFormer` and `SpectralRedshiftReadout` in pure PyTorch (no PyTorch Lightning dependency), supports zero-download CPU projection checks from the 2-row `sage-training-data-v1` slice (`--sample-features`), and can optionally query a vLLM `--enable-prompt-embeds` server (`--api-base`).

## Benchmark results (frozen 2,048-galaxy DESI EDR SV3 test set)

Evaluated under EvalKit protocol `astroclip-desi-v1` (`REFERENCES_SHA256 = 02e9692e…d4d1`):

| Method | MAD/MAE ↑ | MAE ↓ | σ_NMAD ↓ | R² ↑ | Outlier Rate (0.15) ↓ | Coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `GLM-5.3-Flash-BF16` photometry text baseline | 0.66 | 0.5963 | 0.2331 | -4.0663 | 51.08% | 2,042 / 2,048 |
| Frozen SpecFormer + calibrated readout (Gate 1) | 16.77 | 0.0233 | 0.00480 | 0.9448 | 2.15% | 2,048 / 2,048 |
| **SpecFormer Projector (`hf-692`) → `GLM-5.3-Flash-BF16`** | **19.94** | **0.01959** | **0.000751** | **0.9352** | **2.15%** | **2,048 / 2,048** |

## Inputs

| Input | Source | Revision / Digest | License |
| --- | --- | --- | --- |
| DESI EDR SV3 optical spectra | [`MultimodalUniverse/desi`](https://huggingface.co/datasets/MultimodalUniverse/desi) | Frozen test `REFERENCES_SHA256 = 02e9692e…d4d1` | CC BY 4.0 |
| Frozen spectral encoder | [`polymathic-ai/specformer`](https://huggingface.co/polymathic-ai/specformer) | SHA-256 `712c5c1f…93f8` | MIT |
| Calibrated redshift readout | [`internlm/Sage-SciPerception`](https://huggingface.co/internlm/Sage-SciPerception/tree/main/encoders/astro-spectra/astro-desi) (`readout.pt`) | SHA-256 `756e8e84…eda9` | Apache-2.0 |
| GLM-5.3-Flash-BF16 | [`zai-org/GLM-5.3-Flash-BF16`](https://huggingface.co/zai-org/GLM-5.3-Flash-BF16) | `f9fed3bbc82291073373d67452e9f25317ef7577` | See upstream |
| Astronomy projector (`hf-692`) | [`internlm/Sage-SciPerception`](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/astro-spectra/astro-desi) | `projector.safetensors` SHA-256 `a6d5fad1…17d3` | Apache-2.0 |
| 2-row training sample (`sage-training-data-v1`) | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/astro-spectra/astro-desi) | `scip-astro-desi-specformer-v1` | CC BY 4.0 |

## Quickstart

### 1. Dry-run projector verification from the 2-row sample slice (CPU)

```bash
pip install "scipkit[infer]"

scip download glm-5.3-flash/astro-spectra/astro-desi --local-dir ./checkpoints
hf download internlm/Sage-SciPerception-Training --repo-type dataset \
  --include "samples/astro-spectra/astro-desi/*" --local-dir ./training-samples

python examples/astro_desi/infer_astro_desi.py \
  --sample-features ./training-samples/samples/astro-spectra/astro-desi/features \
  --row 0 \
  --projector-dir ./checkpoints/projectors/glm-5.3-flash/astro-spectra/astro-desi \
  --device cpu
```

### 2. End-to-end raw DESI optical spectrum inference (SpecFormer → Readout → Projector → vLLM)

```bash
hf download internlm/Sage-SciPerception --include "encoders/astro-spectra/astro-desi/*" --local-dir ./checkpoints

python examples/astro_desi/infer_astro_desi.py \
  --flux-npy /path/to/desi_spectrum.npy \
  --specformer-ckpt /path/to/specformer.ckpt \
  --readout-pt ./checkpoints/encoders/astro-spectra/astro-desi/readout.pt \
  --projector-dir ./checkpoints/projectors/glm-5.3-flash/astro-spectra/astro-desi \
  --api-base http://127.0.0.1:8000/v1 \
  --base-model /path/to/GLM-5.3-Flash-BF16 \
  --model sage-sciperception
```

### 3. Score predictions on CPU with EvalKit

```bash
scip eval score --task astro-desi \
  --references /path/to/test_references.jsonl \
  --responses /path/to/responses.jsonl \
  --out-dir /path/to/score
```
