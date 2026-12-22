---
title: Astronomy
linkTitle: Astronomy
description: Gravitational-wave strain waveforms and stellar light curves supported by the unified SciTS checkpoint.
weight: 10
url: /modalities/astronomy/
---

## Overview

Astronomical time-series observations capture transient astrophysical events and periodic stellar variability—from sub-second interferometer strain chirps produced by compact binary coalescences to unevenly sampled multi-band stellar light curves.

Sage-SciPerception encodes raw 1D and multi-channel astronomical waveforms online with the jointly trained **TimeSeriesEncoder** (`trainkit.ts_encoder`, 1,024-dim states) and projects them into GLM-5.3-Flash via the unified `glm-5.3-flash/timeseries/scits` checkpoint.

## Common datasets

| Dataset | Scope and characteristics | Usage in Sage-SciPerception |
| --- | --- | --- |
| **GWOSC GW Event** | LIGO/Virgo gravitational-wave interferometer strain waveforms for transient event detection and arrival-time localization | Evaluated in `timeseries/scits` (1,024 test samples, EN & ZH) |
| **LEAVES** | Stellar light curves spanning Cepheid, Delta Scuti, Eclipsing Binary, Long-Period Variable, Non-variable, Rotational Variable, and RR Lyrae classes | Evaluated in `timeseries/scits` (1,024 test samples, EN & ZH) |
| **DESI EDR SV3 (`MultimodalUniverse/desi`)** | 7,781-pixel extragalactic optical flux spectra (3600–9824 Å) with spectroscopic redshifts `z` | `astro-desi` (`astroclip-desi-v1`, 2,048 frozen test galaxies) |

## Sage-SciPerception capabilities & results

| Dimension | Details |
| --- | --- |
| Supported tasks | **Gravitational-wave event detection** (`GWOSC_GW_Event`) & **stellar light-curve classification** (`LEAVES`) |
| Benchmark results (`hf-6130`) | **GWOSC**: EN Acc **95.61%** (F1 95.64%, MedRE 0.25) / ZH Acc **95.31%** · **LEAVES**: EN Acc **93.75%** (F1 91.73%, UAR 90.24%) / ZH Acc **93.75%** |
| Shared checkpoint | [`glm-5.3-flash/timeseries/scits`](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/timeseries/scits) (bundled pure-raw encoder + projector) |
| Optical spectra (`astro-desi`, `hf-692`) | Frozen **SpecFormer** + calibrated readout → GLM-5.3-Flash: **MAD/MAE 19.94**, **MAE 0.01959**, **σ_NMAD 0.000751**, **R² 0.9352** (100% coverage; beats `0.66` text baseline and `16.77` standalone readout) · [`glm-5.3-flash/astro-spectra/astro-desi`](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/astro-spectra/astro-desi) |

- Evaluation script: [`tools/eval_scits_glm53_checkpoint.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/tools/eval_scits_glm53_checkpoint.py)
- Public raw training slice: [`samples/timeseries/scits/`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/timeseries/scits)
