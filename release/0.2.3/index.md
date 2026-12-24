# Sage-SciPerception v0.2.3

> Unified pure-raw scientific time-series checkpoint (SciTS), 6 newly unlocked modalities (15 total), and full migration back to internlm/Sage-SciPerception.

---

LLMS index: [llms.txt](/Sage-SciPerception/llms.txt)

---

**v0\.2\.3 · 2026-12-22**
- [View release](https://github.com/InternLM/Sage-SciPerception/releases/tag/v0.2.3)
- [Source · tar\.gz](https://github.com/InternLM/Sage-SciPerception/archive/refs/tags/v0.2.3.tar.gz)
- [Source · zip](https://github.com/InternLM/Sage-SciPerception/archive/refs/tags/v0.2.3.zip)
- [InternLM\/Sage\-SciPerception](https://github.com/InternLM/Sage-SciPerception)

`v0.2.3` releases the unified pure-raw scientific time-series checkpoint **`timeseries/scits`** (`glm-5.3-flash/timeseries/scits`, step 6130), expanding Sage-SciPerception from **9 to 15 supported modalities (31 benchmarks)** by adding **Astronomy**, **Seismology**, **Meteorology**, **Bioacoustics**, **Radar Signals**, and **Industrial Vibration**. All checkpoints and training samples (including `sc-rna/hpancreas` and `timeseries/scits`) are now hosted directly under [`internlm/Sage-SciPerception`](https://huggingface.co/internlm/Sage-SciPerception) and [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training).

## Included in the release

- **Unified pure-raw SciTS checkpoint (`hf-6130`)**: Jointly trained `TimeSeriesEncoder` (126.7M) + `atom` projector (5.3M) on 2.52M bilingual raw signals, reaching **82.77%** EN / **79.70%** ZH average accuracy across 20 benchmarks (F1 **68.87% / 67.46%**, UAR **69.03% / 66.32%**) and **98.75% / 100.00%** on CWRU bearing fault diameter/position.
- **6 new modalities on the showcase**: Graduated **Astronomy** (GWOSC gravitational waves + LEAVES light curves) and **Meteorology** (MT-bench Temp / TIMECAP / TS-MQA Weather) from Community Wanted, and added **Seismology** (STEAD), **Bioacoustics** (MarmAudio / iNaturalist / Powdermill), **Radar Signals** (RadSeg / RadarCom), and **Industrial Vibration** (CWRU).
- **End-to-end pure-raw training & evaluation (`trainkit` + `tools/`)**: Added `TimeSeriesEncoder` pytree registration for PyTorch 2.9 FSDP2 compatibility, optional `SCIP_ENCODER_GRAD_CKPT=1` activation checkpointing for 8K-pack training, and exact index-preserving multi-GPU evaluation scripts for GLM-5.3-Flash and Qwen3-8B.
- **22-row training sample dataset**: Added 2 pure-raw `sage-training-raw-v1` samples under `samples/timeseries/scits/` (CWRU `.npy` + LEAVES `.csv`) and expanded `samples/overview.jsonl` to 22 rows under `internlm/Sage-SciPerception-Training`.
