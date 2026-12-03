# Sage-SciPerception v0.2.2

> Single-cell hPancreas modality, pure-PyTorch scGPT readout encoder, and single-node EP8 frozen-FP8 training.

---

LLMS index: [llms.txt](/Sage-SciPerception/llms.txt)

---

**v0\.2\.2 · 2026-12-03**
- [View release](https://github.com/InternLM/Sage-SciPerception/releases/tag/v0.2.2)
- [Source · tar\.gz](https://github.com/InternLM/Sage-SciPerception/archive/refs/tags/v0.2.2.tar.gz)
- [Source · zip](https://github.com/InternLM/Sage-SciPerception/archive/refs/tags/v0.2.2.zip)
- [InternLM\/Sage\-SciPerception](https://github.com/InternLM/Sage-SciPerception)

`v0.2.2` adds **`sc-rna/hpancreas`** as the 10th published task and graduates **Single-Cell Transcriptomics** as the 9th released modality on Sage-SciPerception (`scipkit 0.2.2`). It also ships the fine-tuned B0 whole-human scGPT readout weights, a pure-PyTorch feature extraction and vLLM inference example (`examples/hpancreas/`), the `hpancreas` EvalKit benchmark (`scgpt-hpancreas-v1`), and single-node EP8 frozen-FP8 expert training in TrainKit.

> [!NOTE] Temporary Hugging Face mirror (`yuhangzang/Sage-SciPerception`)
> While the `internlm` organization HF PRO LFS quota is pending renewal, all 10 checkpoints (including `glm-5.3-flash/sc-rna/hpancreas`, `encoders/sc-rna/hpancreas/`, and the 2-row training slice `samples/sc-rna/hpancreas/`) are hosted on [`yuhangzang/Sage-SciPerception`](https://huggingface.co/yuhangzang/Sage-SciPerception) and [`yuhangzang/Sage-SciPerception-Training`](https://huggingface.co/datasets/yuhangzang/Sage-SciPerception-Training) (pass `--repo-id yuhangzang/Sage-SciPerception`). They will migrate back once the organization quota is restored.

## Included in the release

- **Single-cell hPancreas projector & B0 scGPT encoder**: Side-only Wave 2 checkpoint (`hf-858`) paired with `encoders/sc-rna/hpancreas/`, achieving **79.73%** 11-class Macro-F1, **87.70%** 10-seen Macro-F1, and **94.93%** accuracy on the frozen 4,218-cell query split.
- **Pure-PyTorch example & `scgpt-hpancreas-v1` protocol**: Added [`examples/hpancreas/`](https://github.com/InternLM/Sage-SciPerception/blob/v0.2.2/examples/hpancreas/README.md) (`scgpt_features.py`, `generate_hpancreas.py` with zero `scgpt` dependency), `evalkit.datasets.hpancreas` (`scip-eval score --task hpancreas`), and `h5py>=3.10` under `scipkit[bio]` / `scipkit[all]`.
- **Single-node EP8 frozen-FP8 training (`trainkit`)**: Added `frozen_fp8.py` and `SCIP_FP8_EXPERTS` / `SCIP_EP_SIZE=8` / `SCIP_TRAIN_SIDE_ONLY=1` support in `recipes/projector_sft.py` for training projectors on one 8×H200 node against frozen GLM-5.3-Flash FP8 routed experts.
- **20-row 10-task overview training dataset**: Added 2 distinct-class hPancreas rows to `samples/sc-rna/hpancreas/` and expanded `samples/overview.jsonl` to 20 rows across all 10 tasks.
