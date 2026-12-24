# Sage-SciPerception v0.3.0

> Six frontier scientific modalities shipped end-to-end (3D molecules, 1H/13C NMR, MS/MS, fluorescence microscopy, DESI optical spectra, and WeatherBench2 ERA5 3D grids), expanding coverage to 21 modalities / 37 benchmarks / 17 checkpoints alongside scip scorecard.

---

LLMS index: [llms.txt](/Sage-SciPerception/llms.txt)

---

**v0\.3\.0 · 2026-12-22**
- [View release](https://github.com/InternLM/Sage-SciPerception/releases/tag/v0.3.0)
- [Source · tar\.gz](https://github.com/InternLM/Sage-SciPerception/archive/refs/tags/v0.3.0.tar.gz)
- [Source · zip](https://github.com/InternLM/Sage-SciPerception/archive/refs/tags/v0.3.0.zip)
- [InternLM\/Sage\-SciPerception](https://github.com/InternLM/Sage-SciPerception)

`v0.3.0` ships **six new frontier scientific modalities** end-to-end—each with a versioned leakage-audited `EvalKit` protocol, frozen scientific encoder, trained `sage-projector-v1` checkpoint on `GLM-5.3-Flash-BF16`, pure-PyTorch inference example, 2-row `sage-training-data-v1` slice, and community scorecard entry—expanding Sage-SciPerception to **21 representation modalities (19 disciplines), 37 benchmarks, and 17 released checkpoints**.

## Included in the release

- **3D Molecules (`mol3d/mol3d-qm9`)**: Frozen Uni-Mol + 5-fold calibrated readout + AtomProjector reaches **8.58 MAD/MAE** (**0.1245 eV MAE**, **R² 0.9803**) on 10,000 frozen QM9 test molecules, beating the SMILES text baseline (`0.92`) by **9.35×** and the standalone 5-fold readout (`6.27`) by **+36.8%**.
- **1H + 13C NMR (`nmr/nmr-elucidation`)**: Frozen 1D ResNet-Transformer NMR encoder + projector reaches **56.75% Acc@1** (**0.7372** Morgan Tanimoto, **2.25** MCES) on 2,000 frozen zero-overlap test molecules (vs `0.10%` text baseline).
- **Tandem Mass Spectrometry (`msms/msms-massspecgym`)**: Frozen DreaMS SSL + calibrated readout + projector reaches **36.08% Acc@1 / 36.09% Macro-F1** on 2,819 frozen MCES-disjoint test molecules, beating both the peak-list text baseline (`12.06%`) and standalone readout (`35.93%`).
- **Fluorescence Microscopy (`microscopy/micro-bbbc021`)**: Frozen OpenPhenom + projector reaches **65.33% Macro-F1 / 68.62% Accuracy** on 392 compound- and plate-disjoint BBBC021 test FOVs (vs `4.57%` text baseline).
- **Astronomy Optical Spectra (`astro-spectra/astro-desi`)**: Frozen SpecFormer + calibrated redshift readout + projector reaches **19.94 MAD/MAE** (**0.01959 MAE**, **σ_NMAD 0.000751**, **R² 0.9352**) on 2,048 DESI EDR SV3 galaxies, beating both the photometry text baseline (`0.66`) and standalone readout (`16.77`).
- **Weather 3D Grids (`weather/weather-era5`)**: Frozen ClimaX-5.625° + projector reaches **71.11% Macro-F1 / 73.76% Accuracy** on 1,448 year-disjoint 2019–2020 WeatherBench2 ERA5 states, beating the text baseline (`41.97%`), +72h persistence (`55.59%`), and standalone ClimaX readout (`67.75%`) across all four synoptic regimes.
- **Community Benchmark Scorecards (`scip scorecard`)**: Added `scip scorecard add/validate/render`, `scip-scorecard-v1`, `scorecards/`, and `scip eval score --format markdown` covering all 16 registered `EvalKit` datasets.
- **34-row training sample dataset**: Added 2-row slices for all six new modalities under [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training) (`samples/overview.jsonl` expanded to 34 rows).
