# WeatherBench2 ERA5 3D Atmospheric Grid Forecasting (`weather-era5`)

This example runs the released `glm-5.3-flash/weather/weather-era5` projector on global 5.625° 3D gridded atmospheric fields (`32 × 64` equiangular grid, 34 ERA5 channels across surface and 7 pressure levels) encoded by frozen **ClimaX-5.625°** for +72h Euro-Atlantic 500 hPa synoptic circulation regime forecasting (`NAO+`, `NAO-`, `Atlantic Ridge`, `Scandinavian Blocking`). [`infer_weather_era5.py`](infer_weather_era5.py) loads the standalone `sage-projector-v1` checkpoint in pure PyTorch, projects 65 ClimaX tokens (`[65, 1024]`) plus the calibrated 4-class readout side channel into `[65, 4096]` `GLM-5.3-Flash-BF16` embeddings, and supports both CPU `--dry-run` verification and full pure-PyTorch generation.

## Benchmark results (frozen 2019–2020 test set, N = 1,448 states)

Evaluated under EvalKit protocol `weatherbench2-synoptic-v1` (strictly year-disjoint train ≤2017 / val 2018 / test 2019–2020 with 14-day boundary buffers, `REFERENCES_SHA256 = 28d7c592…71af`):

| Method | Macro-F1 (%) ↑ | Accuracy (%) ↑ | Correct / N | Invalid / Missing |
| --- | ---: | ---: | ---: | ---: |
| `GLM-5.3-Flash-BF16` atmospheric-index text baseline | 41.97 | 41.92 | 607 / 1,448 | 0 / 0 |
| +72h persistence baseline | — | 55.59 | 805 / 1,448 | 0 / 0 |
| Frozen ClimaX + calibrated readout (Gate 1) | 67.75 | 69.41 | 1,005 / 1,448 | 0 / 0 |
| **ClimaX Projector (`hf-812`) → `GLM-5.3-Flash-BF16`** | **71.11** | **73.76** | **1,068 / 1,448** | **0 / 0** |

Per-regime F1 of the projector model: `NAO+` **66.92%**, `NAO-` **69.41%**, `Atlantic Ridge` **81.15%**, `Scandinavian Blocking` **66.97%** (improving over standalone ClimaX readout on all four regimes).

## Inputs

| Input | Source | Revision / Digest | License |
| --- | --- | --- | --- |
| WeatherBench2 ERA5 5.625° | Google Research WeatherBench2 / ECMWF ERA5 | Frozen test `REFERENCES_SHA256 = 28d7c592…71af` | CC BY 4.0 |
| Frozen 3D atmospheric encoder | ClimaX (`5.625deg.ckpt`) | SHA-256 `63938769…7c43` | MIT |
| GLM-5.3-Flash-BF16 | [`zai-org/GLM-5.3-Flash-BF16`](https://huggingface.co/zai-org/GLM-5.3-Flash-BF16) | `f9fed3bbc82291073373d67452e9f25317ef7577` | See upstream |
| Weather projector (`hf-812`) | [`internlm/Sage-SciPerception`](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/weather/weather-era5) | `projector.safetensors` SHA-256 `210c21f0…6073` | Apache-2.0 |
| 2-row training sample (`sage-training-data-v1`) | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/weather/weather-era5) | `scip-weather-era5-climax-readout-v1` | CC BY 4.0 |

## Quickstart

### 1. Dry-run projector verification on CPU (no LLM download required)

```bash
pip install "scipkit[infer]"

scip download glm-5.3-flash/weather/weather-era5 --local-dir ./checkpoints
hf download internlm/Sage-SciPerception-Training --repo-type dataset \
  --include "samples/weather/weather-era5/*" --local-dir ./training-samples

python examples/weather_era5/infer_weather_era5.py \
  --projector ./checkpoints/projectors/glm-5.3-flash/weather/weather-era5 \
  --features ./training-samples/samples/weather/weather-era5/features \
  --index 0 \
  --dry-run
```

### 2. Score predictions on CPU with EvalKit

```bash
scip eval score --task weather-era5 \
  --references /path/to/test_references.jsonl \
  --responses /path/to/responses.jsonl \
  --out-dir /path/to/score
```
