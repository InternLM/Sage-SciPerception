# Sage-SciPerception v0.3.0

> 一次性端到端发布 6 大前沿科学模态（3D 分子、1H/13C NMR、串联质谱 MS/MS、荧光显微成像、DESI 天文光学光谱与 WeatherBench2 ERA5 三维大气网格），总覆盖拓展至 21 类表征模态 / 37 项基准 / 17 组权重，并推出社区榜单工具 scip scorecard。

---

LLMS 索引： [llms.txt](/Sage-SciPerception/zh/llms.txt)

---

**v0\.3\.0 · 2026-12-22**
- [查看版本](https://github.com/InternLM/Sage-SciPerception/releases/tag/v0.3.0)
- [源码 · tar\.gz](https://github.com/InternLM/Sage-SciPerception/archive/refs/tags/v0.3.0.tar.gz)
- [源码 · zip](https://github.com/InternLM/Sage-SciPerception/archive/refs/tags/v0.3.0.zip)
- [InternLM\/Sage\-SciPerception](https://github.com/InternLM/Sage-SciPerception)

`v0.3.0` 一次性端到端交付 **6 大前沿科学模态**——每个模态均包含严格防泄漏的 `EvalKit` 冻结评测协议、冻结科学编码器、`GLM-5.3-Flash-BF16` 实训 `sage-projector-v1` 权重、纯 PyTorch 推理示例、2 行 `sage-training-data-v1` 公开切片与社区 Scorecard 记录——使书生·元征覆盖拓展至 **21 类表征模态（19 学科）、37 项基准、17 组已发布权重**。

## 本次更新内容

- **3D 分子（`mol3d/mol3d-qm9`）**：冻结 Uni-Mol + 5-fold 校准读出 + Projector 在 10,000 冻结 QM9 测试分子上取得 **8.58 MAD/MAE**（**0.1245 eV MAE**、**R² 0.9803**），较 SMILES 文本基线（`0.92`）提升 **9.35×**，并超越独立 5-fold 读出头（`6.27`）**+36.8%**。
- **1H + 13C 核磁共振（`nmr/nmr-elucidation`）**：冻结 1D ResNet-Transformer NMR 编码器 + Projector 在 2,000 零重叠测试分子上取得 **56.75% Acc@1**（**0.7372** Morgan Tanimoto、**2.25** MCES，对比文本基线 `0.10%`）。
- **串联质谱（`msms/msms-massspecgym`）**：冻结 DreaMS SSL + 校准读出 + Projector 在 2,819 官方 MCES 隔离测试分子上取得 **36.08% Acc@1 / 36.09% Macro-F1**，同时超越峰列表文本基线（`12.06%`）与独立读出头（`35.93%`）。
- **荧光显微成像（`microscopy/micro-bbbc021`）**：冻结 OpenPhenom + Projector 在 392 个化合物与孔板双隔离 BBBC021 测试视野上取得 **65.33% Macro-F1 / 68.62% 准确率**（对比文本基线 `4.57%`）。
- **天文光学光谱（`astro-spectra/astro-desi`）**：冻结 SpecFormer + 校准红移读出 + Projector 在 2,048 个 DESI EDR SV3 星系上取得 **19.94 MAD/MAE**（**0.01959 MAE**、**σ_NMAD 0.000751**、**R² 0.9352**），同时超越测光文本基线（`0.66`）与独立读出头（`16.77`）。
- **气象三维网格（`weather/weather-era5`）**：冻结 ClimaX-5.625° + Projector 在 1,448 个 2019–2020 跨年 WeatherBench2 ERA5 网格上取得 **71.11% Macro-F1 / 73.76% 准确率**，全面超越文本基线（`41.97%`）、+72h 持续性基线（`55.59%`）及独立 ClimaX 读出头（`67.75%`）。
- **社区评测榜单工具（`scip scorecard`）**：新增 `scip scorecard add/validate/render`、`scip-scorecard-v1`、`scorecards/` 目录与全 16 项 `EvalKit` 任务的 `--format markdown` 汇总输出。
- **34 行公开训练样例集**：在 [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training) 补齐全部 6 个新模态的 2-row 训练切片，`samples/overview.jsonl` 扩充至 34 行。
