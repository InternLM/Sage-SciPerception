---
title: weather/weather-era5 (WeatherBench2 ERA5 3D Synoptic Forecast)
linkTitle: weather/weather-era5
description: Checkpoint interface and evaluation parameters for glm-5.3-flash/weather/weather-era5.
weight: 160
---

Technical interface and evaluation parameters for `glm-5.3-flash/weather/weather-era5`; see [Meteorology & Weather](/modalities/earth/weather/) for modality background and datasets.

| Field | Value |
|---|---|
| Task ID | `glm-5.3-flash/weather/weather-era5` |
| Backbone revision | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| Architecture | `atom` (`feature_dim=1024`, `hidden_dim=1024`, `index_dim=32`, `max_atoms=65`, `side_dim=4`, `side_hidden_dim=128`, `output_dim=4096`) |
| Input channels | 65 standardized 1,024-dim frozen ClimaX-5.625° tokens (`[65, 1024]`, `float16`: 1 global mean + 8×8 spatial pooled patches across 34 ERA5 channels on a `32 × 64` grid) + calibrated 4-regime `side` vector (`[4]`, `float32`, `NAO+` / `NAO-` / `Atlantic Ridge` / `Scandinavian Blocking`, `temperature=1.6999`); `atom_numbering=false` |
| EvalKit dataset | [`weather-era5`](/docs/guides/evaluation/#datasets) (`weatherbench2-synoptic-v1`, 1,448 year-disjoint 2019–2020 test states, stdlib CPU) |
| Published score | 4-regime Macro-F1 **71.11%** · Accuracy **73.76%** (`1,068 / 1,448`, step 812; beating `41.97%` text baseline, `55.59%` +72h persistence, and `67.75%` standalone ClimaX readout across all 4 regimes) |
| Checkpoint | [Projector (`internlm/Sage-SciPerception`)](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/weather/weather-era5) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/weather/weather-era5/config.json) |
| Training sample | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/weather/weather-era5) (`samples/weather/weather-era5`, config `weather-era5`) |

## Quick CPU dry-run & evaluation

[`examples/weather_era5/infer_weather_era5.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/weather_era5/infer_weather_era5.py) verifies the standalone projector on the 2-row public slice in pure PyTorch:

```bash
pip install "scipkit[infer]"
scip download glm-5.3-flash/weather/weather-era5 --local-dir ./checkpoints
hf download internlm/Sage-SciPerception-Training --repo-type dataset \
  --include "samples/weather/weather-era5/*" --local-dir ./training-samples

python examples/weather_era5/infer_weather_era5.py \
  --projector ./checkpoints/projectors/glm-5.3-flash/weather/weather-era5 \
  --features ./training-samples/samples/weather/weather-era5/features \
  --index 0 --dry-run

scip eval score --task weather-era5 \
  --references /path/to/test_references.jsonl \
  --responses /path/to/responses.jsonl --out-dir /path/to/score
```
