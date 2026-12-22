---
title: Meteorology
linkTitle: Meteorology
description: Temperature, rainfall, and weather station time-series analysis supported by the unified SciTS checkpoint.
weight: 30
url: /modalities/weather/
---

## Overview

Meteorological station records track continuous atmospheric variables—temperature, precipitation, wind, and pressure—over hourly and daily scales. Interpreting seasonal trends, extreme rainfall anomalies, and weather regime shifts directly from raw sensor series enables natural-language environmental diagnostics.

Sage-SciPerception ingests raw meteorological time series directly through the jointly trained **TimeSeriesEncoder** and unified `glm-5.3-flash/timeseries/scits` projector.

## Common datasets

| Dataset | Scope and characteristics | Usage in Sage-SciPerception |
| --- | --- | --- |
| **MT-bench Temperature** | Station temperature time-series question answering | Evaluated in `timeseries/scits` (413 test samples, EN & ZH) |
| **TIMECAP Rainfall** | Precipitation time-series anomaly detection | Evaluated in `timeseries/scits` (1,131 test samples, EN & ZH) |
| **TS-MQA Weather** | Multi-variable weather anomaly detection | Evaluated in `timeseries/scits` (1,256 test samples, EN & ZH) |

## Sage-SciPerception capabilities & results

| Dimension | Details |
| --- | --- |
| Supported tasks | **Temperature QA** (`MT_bench Temp`), **rainfall anomaly detection** (`TIMECAP`), & **weather anomaly detection** (`TS_MQA Weather`) |
| Benchmark results (`hf-6130`) | **MT-bench Temp**: EN Acc **78.69%** / ZH **67.80%** · **TIMECAP Rainfall**: EN Acc **72.33%** / ZH **71.62%** · **TS-MQA Weather**: EN Acc **80.73%** (F1 80.17%) / ZH **81.13%** (F1 80.72%) |
| Shared checkpoint | [`glm-5.3-flash/timeseries/scits`](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/timeseries/scits) |

- Evaluation script: [`tools/eval_scits_glm53_checkpoint.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/tools/eval_scits_glm53_checkpoint.py)
- Public raw training slice: [`samples/timeseries/scits/`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/timeseries/scits)
