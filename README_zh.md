<h1 align="center">书生·元征</h1>
<p align="center"><strong>Sage-SciPerception · 让大模型感知科学数据</strong></p>
<p align="center">标准化科学表征、轻量投影模块、语言底座注入与可复现评测，将晶体、谱图、生物序列与生理信号接入语言模型。</p>

<p align="center">
  <a href="https://pypi.org/project/scipkit/"><img src="https://img.shields.io/pypi/v/scipkit?style=flat&amp;labelColor=4B5563&amp;color=00866F" alt="PyPI scipkit"></a>
<!-- BEGIN:CATALOG:public-modalities-badge-zh -->
  <a href="https://internlm.github.io/Sage-SciPerception/zh/modalities/"><img src="https://img.shields.io/badge/%E6%A8%A1%E6%80%81-33%20%E7%B1%BB%20(50%20%E5%9F%BA%E5%87%86)-00866F?style=flat&amp;labelColor=4B5563" alt="支持模态"></a>
<!-- END:CATALOG:public-modalities-badge-zh -->
  <a href="https://internlm.github.io/Sage-SciPerception/zh/"><img src="https://img.shields.io/badge/%E6%96%87%E6%A1%A3-%E5%AE%98%E7%BD%91-00866F?style=flat&amp;labelColor=4B5563" alt="文档站"></a>
  <a href="https://huggingface.co/internlm/Sage-SciPerception"><img src="https://img.shields.io/badge/%F0%9F%A4%97-%E6%A8%A1%E5%9E%8B%E6%9D%83%E9%87%8D-00866F?style=flat&amp;labelColor=4B5563" alt="Hugging Face 权重"></a>
  <a href="https://huggingface.co/datasets/internlm/Sage-SciPerception-Training"><img src="https://img.shields.io/badge/%F0%9F%A4%97-%E8%AE%AD%E7%BB%83%E6%A0%B7%E4%BE%8B-00866F?style=flat&amp;labelColor=4B5563" alt="训练样例"></a>
  <a href="https://github.com/InternLM/Sage-SciPerception/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/InternLM/Sage-SciPerception/ci.yml?branch=main&amp;style=flat&amp;labelColor=4B5563&amp;label=CI" alt="CI 状态"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-6B7280?style=flat&amp;labelColor=4B5563" alt="Apache 2.0 许可证"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.12%2B-6B7280?style=flat&amp;logo=python&amp;logoColor=FFD43B&amp;labelColor=4B5563" alt="Python 3.12+"></a>
</p>

<p align="center">
  <a href="https://internlm.github.io/Sage-SciPerception/zh/modalities/">支持模态</a> ·
  <a href="https://internlm.github.io/Sage-SciPerception/zh/">文档站</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#评测结果">评测结果</a> ·
  <a href="CONTRIBUTING.md">参与贡献</a> ·
  <a href="https://github.com/InternLM/Sage-SciPerception/issues">Roadmap 与 Issue</a> ·
  <a href="README.md">English</a>
</p>

<p align="center">
  <img src="assets/branding/sage-sciprojector-hero-zh.png" alt="书生在科学花园中探索分子、核酸、晶格与谱图表征。" width="640">
</p>

书生·元征（Sage-SciPerception）将“科学模态接入大模型”抽象并标准化为四个正交接缝：

| 接缝 | 接口与规范 | 标准化内容 |
| --- | --- | --- |
| **1. `Encoder`（科学输入）** | `sage-training-data-v1` / `FeatureCache` | 统一变长状态（`nodes`、`offsets`）、离散通道（`modality.npy`）与科学读出侧通道（`side.npy`） |
| **2. `Projector`（跨模态桥）** | `sage-projector-v1`（`modeling_projector.py`） | 轻量化 `.safetensors` + `config.json` 组件规范，支持热插拔、严格加载与共享导出 |
| **3. `Backbone`（底座注入）** | `ProjectorSession` / `prompt_embeds` | 不改推理与训练引擎源码，经 `/v1/completions` `prompt_embeds` 与 XTuner 注入科学向量 |
| **4. `Task / Verifier`（评测与奖励）** | `EvalKit`（`EvalDataset`、`scip eval`） | 版本化冻结保留集协议、可断点续跑的 `run_id` 日志与纯 CPU 确定性打分 / RL 奖励 |

## 最新动态

- **2026-12（`v0.4.0`）**：全面完成 `v0.4.0` 路线图（**18 / 18 issue 全部清零**，总覆盖 **33 类表征模态 / 50 项基准 / 31 组公开权重**）：发布 **生物学跨模态迁移与无读出消融**（`hPancreas` `no-side` **81.06%** Macro-F1 / 联合 **97.27%** 准确率；`BBBC021` `no-side` **68.29%** Macro-F1；`pair_group_id` 融合在细胞与蛋白双视角均取得一致正增益）与 **6 轴机理与 `N=1→20` 规模化消融协议**（`AdaptiveGate` 防止 `-57.3 pp` 少数模态崩塌、划清三类 `side.npy` 依赖机制、Verifier 迭代推理全四域超越 greedy `K=1`）。
- **2026-12（`v0.4.0-batch4`）**：补齐全部 12 个 `v0.4.0` 新增科学模态——发布 **活细胞显微延时视频**（`video-livecell`，Macro-F1 / 准确率 **100.00%**）、**2D 流体动力学 PDE 场视频**（`pde-well`，Macro-F1 **74.11%** / `log10` MAE **0.0672**，超越 Gate 1）、**表观基因组染色质轨迹**（`epi-encode`，Macro-F1 **62.63%** / 准确率 **62.76%**）与 **静息态 fMRI 脑连接组**（`neuro-fmri`，Macro-F1 **55.94%** / 准确率 **57.98%**）。
- **2026-12（`v0.4.0-flagship`）**：发布 **旗舰多谱分子跨仪器对齐、补全、de novo 结构解析与物理 Verifier / RLVR**（`mol-multispectra`，27,271 唯一分子、0 Murcko 骨架泄漏：1/2/3+ 模态单调增益 Tanimoto **0.2083 → 0.2443 → 0.2490**、无 `side.npy` 纯编码器 **0.2618**、2 轮 RDKit 物理 Verifier 迭代达 **7.08%** InChIKey14@1 / **72.92%** 分子式合法率 / **0.8468** 奖励，4 模态交集达 **23.53%** InChIKey14@1），总计 **46 项基准 / 27 组公开权重**。
- **2026-12（`v0.4.0-batch2`）**：补齐 Wave 1 全部 8 个前沿模态——新增 **生物声学谱图**（`audio-beans`，Macro-F1 **33.54%** / Sample-F1 **66.39%**）、**卫星多光谱遥感**（`eo-eurosat`，Macro-F1 **94.69%** / 准确率 **96.41%**）与 **催化表面 3D 原子系统**（`cat-oc20`，MAD/MAE **2.60** / MAE **0.6283 eV**），总覆盖拓展至 **29 类表征模态 / 45 项基准 / 25 组公开权重**。
- **2026-12（`v0.4.0-batch1`）**：端到端新增 **5 大前沿科学模态**——**可穿戴 IMU 传感**（`sensor-pamap2`，Macro-F1 **88.32%** / 准确率 **90.93%**）、**3D 体积 CT**（`med3d-ct`，Macro-F1 **90.05%** / 准确率 **89.34%**）、**材料 SEM 电镜**（`em-uhcsdb`，Macro-F1 **61.38%** / 准确率 **81.39%**）、**高能物理粒子喷注**（`hep-jetclass`，Macro-F1 **66.97%** / 准确率 **66.92%**）与 **全切片病理 WSI**（`wsi-pathology`，Macro-F1 **90.77%** / 准确率 **90.82%**），并合入统一协同投影器 **`SynergisticProjector`**（`kind: "synergistic"`）、多模态温度混合调度（`trainkit.mixture`）与迁移/干扰诊断框架（`evalkit.transfer`），总覆盖拓展至 **26 类表征模态 / 42 项基准 / 22 组公开权重**。
- **2026-12（`v0.3.0`）**：端到端新增 **6 大前沿科学模态**——**3D 分子**（`mol3d-qm9`，MAD/MAE **8.58** / MAE **0.1245 eV**）、**1H+13C 核磁共振**（`nmr-elucidation`，Acc@1 **56.75%** / Tanimoto **0.7372**）、**串联质谱 MS/MS**（`msms-massspecgym`，Acc@1 **36.08%**）、**多通道荧光显微成像**（`micro-bbbc021`，Macro-F1 **65.33%** / 准确率 **68.62%**）、**天文光学光谱**（`astro-desi`，MAD/MAE **19.94** / MAE **0.0196**）与 **气象 3D 大气网格**（`weather-era5`，Macro-F1 **71.11%** / 准确率 **73.76%**），总覆盖拓展至 **21 类表征模态（19 学科）/ 37 项基准 / 17 组权重**，并推出社区评测榜单工具 `scip scorecard`。
- **2026-12（`v0.2.3`）**：发布纯原始信号联合训练的科学时序权重 **`timeseries/scits`**（252 万中英文原始波形联合微调编码器 + Projector：20 项主评测集平均准确率 **EN 82.77% / ZH 79.70%**，CWRU 轴承故障 **98.75% / 100.00%**），新增 **天文信号、地震波、气象时序、生物声学、雷达信号、工业振动** 6 类模态，总覆盖拓展至 **15 类模态 / 31 项基准**，并支持 `SCIP_ENCODER_GRAD_CKPT=1` 编码器重计算省显存。全部权重（含 `sc-rna/hpancreas` 与 `timeseries/scits`）均已直接托管至 [`internlm/Sage-SciPerception`](https://huggingface.co/internlm/Sage-SciPerception)。
- **2026-12（`v0.2.2`）**：新增第 10 项任务 / 第 9 类模态 **`sc-rna/hpancreas`**（B0 scGPT 读出与 side-only 投影模块：11 类 Macro-F1 **79.73%**、准确率 **94.93%**）、纯 PyTorch 客户端 [`examples/hpancreas/`](examples/hpancreas/README.md) 及单节点 EP8 冻结 FP8 训练配方（`trainkit`）。
- **2026-12（`v0.2.1`）**：发布 PyPI 包 **`scipkit`**（`pip install scipkit`、统一 `scip` 命令入口）、泛化支持非 GLM 底座的 **`ProjectorSession`**、全九模态通用示例 [`examples/vllm_projector.py`](examples/vllm_projector.py) 与官网[支持模态总览](https://internlm.github.io/Sage-SciPerception/zh/modalities/)。
- **2026-11**：公开全部 9 项 `EvalKit` 基准评测、统一 `TrainKit` 配方及 [Hugging Face 训练样例切片](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training)。

## 示例展示

<table width="100%">
  <tr>
    <td width="50%" align="center">
      <img src="assets/spectra-zh.gif" alt="三谱联合输入、流式解析与预测的分子结构。" width="100%"><br>
      <b>三谱联合 → 分子结构</b><br>
      <sub>红外、拉曼与紫外—可见光谱，配合流式解析和历史预测回放。</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/protein-zh.gif" alt="蛋白质序列位置与界面参考标注。" width="100%"><br>
      <b>蛋白质界面位点</b><br>
      <sub>序列位置与逐残基界面参考标注。</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="assets/crystal-zh.gif" alt="晶体几何结构及其形成能参考值。" width="100%"><br>
      <b>晶体结构与形成能</b><br>
      <sub>原子几何结构与材料性质参考值。</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/rna-iterations-zh.gif" alt="RNA 接入方案实验与评测反馈回放。" width="100%"><br>
      <b>RNA 接入方案迭代</b><br>
      <sub>根据实验反馈修订接入方案。</sub>
    </td>
  </tr>
</table>

## 快速开始

通过 PyPI 安装 `scipkit`（或从源码执行 `pip install -e ".[infer]"`），检查本地环境并下载验证任务权重：

```bash
pip install "scipkit[infer]"   # 若仅做 CPU 评分与排查：pip install scipkit

scip doctor
scip list
scip download glm-5.3-flash/cif/jarvis --local-dir ./checkpoints
```

```python
from load_projector import load_projector

projector, config = load_projector(
    "checkpoints/projectors/glm-5.3-flash/cif/jarvis", device="cpu"
)
print(config["task"], sum(p.numel() for p in projector.parameters()), config["output_dim"])
# cif/jarvis 4314304 4096
```

## 文档与指南

| 主题 | 文档站页面 | 仓库入口 |
|---|---|---|
| 支持模态 | [模态总览](https://internlm.github.io/Sage-SciPerception/zh/modalities/) | 按学科浏览 33 类表征模态介绍、常见数据与实测效果（50 项基准） |
| 快速开始 | [快速开始](https://internlm.github.io/Sage-SciPerception/zh/docs/start/) | [`load_projector.py`](load_projector.py)、[`modeling_projector.py`](modeling_projector.py) |
| 通过 vLLM 推理 | [推理指南](https://internlm.github.io/Sage-SciPerception/zh/docs/guides/inference/) | [`examples/README.md`](examples/README.md)、[`examples/vllm_projector.py`](examples/vllm_projector.py)、[`examples/vllm_cif.py`](examples/vllm_cif.py) |
| 训练投影模块 | [训练指南](https://internlm.github.io/Sage-SciPerception/zh/docs/guides/training/) | [`trainkit/README.md`](trainkit/README.md) · [训练样例](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training) |
| 评测 | [评测指南](https://internlm.github.io/Sage-SciPerception/zh/docs/guides/evaluation/) | [`evalkit/`](evalkit/)、[`examples/neu06/README.md`](examples/neu06/README.md) |
| 教程 | [完整教程](https://internlm.github.io/Sage-SciPerception/zh/book/) | 端到端实操与[全模态推理示例章节](https://internlm.github.io/Sage-SciPerception/zh/book/06-inference-examples/) |

## 评测结果

得分来自各任务选定 checkpoint 的生成答案。每个任务页列出对应的科学编码器、`scientific_inputs` 与训练步数。

<!-- BEGIN:CATALOG:public-results-zh -->
| 榜单 / 任务 | 指标 ↑ | 得分 | 权重 | 评测 |
|---|---|---:|---|---|
| [JARVIS-DFT](https://internlm.github.io/Sage-SciPerception/zh/docs/tasks/cif-jarvis/)<br>形成能预测 | MAD/MAE | **15.03** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/cif/jarvis) | [`llm4mat-jarvis`](evalkit/README.md#registered-datasets) |
| [MPBind](https://internlm.github.io/Sage-SciPerception/zh/docs/tasks/protein-seq-mpbind/)<br>PPI 界面位点 | 逐蛋白 F1（%） | **61.12** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/protein-seq/mpbind) | [`mpbind-ba1`](evalkit/README.md#registered-datasets) |
| [QM9S](https://internlm.github.io/Sage-SciPerception/zh/docs/tasks/spectra-qm9s/)<br>分子结构识别 | Acc@1（%） | **49.75** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/spectra/qm9s) | [`qm9s-allspectra`](evalkit/README.md#registered-datasets) |
| [SciTS PHU01](https://internlm.github.io/Sage-SciPerception/zh/docs/tasks/ecg-phu01/)<br>心电分类 | 宏平均 F1（%） | **71.53** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/ecg/phu01) | [`scits-phu01`](evalkit/README.md#registered-datasets) |
| [GUE splice](https://internlm.github.io/Sage-SciPerception/zh/docs/tasks/dna-splice/)<br>剪接位点分类 | MCC（%） | **87.87** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/dna/splice) | [`gue-splice`](evalkit/README.md#registered-datasets) |
| [SciTS NEU06](https://internlm.github.io/Sage-SciPerception/zh/docs/tasks/eeg-neu06/)<br>睡眠分期 | 宏平均 F1（%） | **72.01** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/eeg/neu06) | [`scits-neu06`](evalkit/README.md#registered-datasets) · [NEU06 指南](examples/neu06/README.md) |
| [BEACON ncRNA](https://internlm.github.io/Sage-SciPerception/zh/docs/tasks/rna-ncrna/)<br>RNA 家族分类 | 准确率（%） | **97.35** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/rna/ncrna) | [`beacon-ncrna`](evalkit/README.md#registered-datasets) |
| [SimXRD OL](https://internlm.github.io/Sage-SciPerception/zh/docs/tasks/xrd-simxrd/)<br>晶系分类 | 准确率（%） | **63.60** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/xrd/simxrd) | [`simxrd-ol`](evalkit/README.md#registered-datasets) |
| [ATOM3D PSR](https://internlm.github.io/Sage-SciPerception/zh/docs/tasks/protein-struct-psr/)<br>蛋白质结构排序 | Spearman（%） | **35.36** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/protein-struct/psr) | [`atom3d-psr`](evalkit/README.md#registered-datasets) |
| [hPancreas](https://internlm.github.io/Sage-SciPerception/zh/docs/tasks/sc-rna-hpancreas/)<br>单细胞注释 | 宏平均 F1（%） | **79.73** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/sc-rna/hpancreas) | [`hpancreas`](evalkit/README.md#registered-datasets) · [hPancreas 指南](examples/hpancreas/README.md) |
| [SciTS 联合时序（20+1 集）](https://internlm.github.io/Sage-SciPerception/zh/docs/tasks/timeseries-scits/)<br>天文 · 地震 · 气象 · 生物声学 · 雷达 · 工业振动 · 心电/脑电 | EN / ZH 平均准确率（%） | **82.77 / 79.70** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/timeseries/scits) | [`tools/eval_scits_glm53_checkpoint.py`](tools/eval_scits_glm53_checkpoint.py) · CWRU **98.75 / 100.00** |
| [BBBC021](https://internlm.github.io/Sage-SciPerception/zh/docs/tasks/micro-bbbc021/)<br>多通道荧光显微成像 MoA | 宏平均 F1（%） | **65.33** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/microscopy/micro-bbbc021) | [`micro-bbbc021`](evalkit/README.md#registered-datasets) · [BBBC021 指南](examples/micro_bbbc021/README.md) |
| [DESI EDR SV3](https://internlm.github.io/Sage-SciPerception/zh/docs/tasks/astro-desi/)<br>天文光学光谱红移估计 | MAD/MAE | **19.94** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/astro-spectra/astro-desi) | [`astro-desi`](evalkit/README.md#registered-datasets) · [DESI 指南](examples/astro_desi/README.md) |
| [QM9 3D](https://internlm.github.io/Sage-SciPerception/zh/docs/tasks/mol3d-qm9/)<br>3D 分子 HOMO-LUMO 能隙 | MAD/MAE | **8.58** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/mol3d/mol3d-qm9) | [`mol3d-qm9`](evalkit/README.md#registered-datasets) · [QM9 3D 指南](examples/mol3d_qm9/README.md) |
| [Alberts 1H/13C NMR](https://internlm.github.io/Sage-SciPerception/zh/docs/tasks/nmr-elucidation/)<br>核磁共振结构解析 | Acc@1（%） | **56.75** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/nmr/nmr-elucidation) | [`nmr-elucidation`](evalkit/README.md#registered-datasets) · [NMR 指南](examples/nmr_elucidation/README.md) |
| [WeatherBench2 ERA5](https://internlm.github.io/Sage-SciPerception/zh/docs/tasks/weather-era5/)<br>3D 大气环流分型预报 | 宏平均 F1（%） | **71.11** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/weather/weather-era5) | [`weather-era5`](evalkit/README.md#registered-datasets) · [ERA5 指南](examples/weather_era5/README.md) |
| [MassSpecGym MS/MS](https://internlm.github.io/Sage-SciPerception/zh/docs/tasks/msms-massspecgym/)<br>串联质谱结构检索 | Acc@1（%） | **36.08** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/msms/msms-massspecgym) | [`msms-massspecgym`](evalkit/README.md#registered-datasets) · [MS/MS 指南](examples/msms_massspecgym/README.md) |
| [PAMAP2 100 Hz IMU](https://internlm.github.io/Sage-SciPerception/zh/docs/tasks/sensor-pamap2/)<br>多轴可穿戴传感活动识别（`MOMENT-1-base`） | 宏平均 F1（%） | **88.32** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/sensor/sensor-pamap2) | [`sensor-pamap2`](evalkit/README.md#registered-datasets) · Acc **90.93** |
| [OrganMNIST3D 64³ CT](https://internlm.github.io/Sage-SciPerception/zh/docs/tasks/med3d-ct/)<br>3D 腹部医学体积 CT 分类（`M3D-CLIP`） | 宏平均 F1（%） | **90.05** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/med3d/med3d-ct) | [`med3d-ct`](evalkit/README.md#registered-datasets) · Acc **89.34** |
| [UHCSDB SEM](https://internlm.github.io/Sage-SciPerception/zh/docs/tasks/em-uhcsdb/)<br>材料扫描电镜微观组织分类（`DINOv2-base`） | 宏平均 F1（%） | **61.38** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/em/em-uhcsdb) | [`em-uhcsdb`](evalkit/README.md#registered-datasets) · Acc **81.39** |
| [CERN JetClass-II](https://internlm.github.io/Sage-SciPerception/zh/docs/tasks/hep-jetclass/)<br>10 类高能物理粒子喷注分类（`ParT`） | 宏平均 F1（%） | **66.97** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/hep/hep-jetclass) | [`hep-jetclass`](evalkit/README.md#registered-datasets) · Acc **66.92** |
| [PatchCamelyon (Camelyon16)](https://internlm.github.io/Sage-SciPerception/zh/docs/tasks/wsi-pathology/)<br>全切片病理组织癌转移识别（`Phikon`） | 宏平均 F1（%） | **90.77** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/wsi/wsi-pathology) | [`wsi-pathology`](evalkit/README.md#registered-datasets) · Acc **90.82** |
| [BEANS ENAbirds](https://internlm.github.io/Sage-SciPerception/zh/docs/tasks/audio-beans/)<br>26 类生物声学谱图多标签（`AST`） | 宏平均 F1（%） | **33.54** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/audio/audio-beans) | [`audio-beans`](evalkit/README.md#registered-datasets) · Sample-F1 **66.39** |
| [EuroSAT 13 波段](https://internlm.github.io/Sage-SciPerception/zh/docs/tasks/eo-eurosat/)<br>卫星多光谱对地观测（`Clay v1.5`） | 宏平均 F1（%） | **94.69** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/eo/eo-eurosat) | [`eo-eurosat`](evalkit/README.md#registered-datasets) · Acc **96.41** |
| [OC20 IS2RE OOD](https://internlm.github.io/Sage-SciPerception/zh/docs/tasks/cat-oc20/)<br>催化表面 3D 吸附能回归（`EquiformerV2-31M`） | MAD/MAE | **2.60** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/catalysis/cat-oc20) | [`cat-oc20`](evalkit/README.md#registered-datasets) · MAE **0.6283 eV** |
| [多谱分子跨仪器旗舰（3D+IR/Raman/UV+NMR+MS/MS）](https://internlm.github.io/Sage-SciPerception/zh/docs/tasks/mol-multispectra-noside/)<br>跨仪器 de novo 结构解析 + 物理 Verifier / RLVR | Tanimoto / InChIKey14@1 | **0.2790 / 7.08%** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/mol-multispectra/mol-multispectra-noside) | [`mol-multispectra`](evalkit/README.md#registered-datasets) · 4 模态 **23.53%** |
| [LIVECell 显微延时视频](https://internlm.github.io/Sage-SciPerception/zh/docs/tasks/video-livecell/)<br>8 细胞系活细胞动态识别（`V-JEPA 2`） | 宏平均 F1（%） | **100.00** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/video/video-livecell) | [`video-livecell`](evalkit/README.md#registered-datasets) · Acc **100.00** |
| [The Well 2D 湍流辐射 PDE](https://internlm.github.io/Sage-SciPerception/zh/docs/tasks/pde-well/)<br>流体辐射冷却时间场分类（`Poseidon-B`） | 宏平均 F1（%） | **74.11** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/pde/pde-well) | [`pde-well`](evalkit/README.md#registered-datasets) · `log10` MAE **0.0672** |
| [ENCODE GRCh38 K562 染色质](https://internlm.github.io/Sage-SciPerception/zh/docs/tasks/epi-encode/)<br>5 类表观基因组调控态轨迹（`Enformer`） | 宏平均 F1（%） | **62.63** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/epi/epi-encode) | [`epi-encode`](evalkit/README.md#registered-datasets) · Acc **62.76** |
| [ABIDE-I CC400 静息态 fMRI](https://internlm.github.io/Sage-SciPerception/zh/docs/tasks/neuro-fmri/)<br>跨 20 中心脑功能连接组（`BrainLM-111M`） | 宏平均 F1（%） | **55.94** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/neuro/neuro-fmri) | [`neuro-fmri`](evalkit/README.md#registered-datasets) · Acc **57.98** |
<!-- END:CATALOG:public-results-zh -->

不同任务的指标不能直接比较：**MAD/MAE 是越高越好的比值。** MPBind 使用 assembly-1 重建评测集及逐蛋白平均 F1；PSR 使用平均 Spearman。`SciTS 联合时序` 为单个纯原始信号端到端联合训练权重（覆盖 20 项中英主评测集 + CWRU 轴承诊断）；其余 29 行为独立任务模块（其中 `mol-multispectra` 含 with-side 与无读出两版，共 31 组公开权重）。

## 参与贡献与 Roadmap

我们正在持续扩展更多语言模型底座（Qwen、InternLM、Llama）、端到端开源科学编码器、统一多模态协同投影器（`SynergisticProjector`）与物理可验证推理（RLVR Verifier）：

- 阅读 [`CONTRIBUTING.md`](CONTRIBUTING.md) 与最小示例 [`tests/test_contributor_fixtures.py`](tests/test_contributor_fixtures.py)，几行代码即可接入新评测集、编码器或底座。
- 通过 PR 提交可复现 EvalKit 评测成绩：使用 `scip eval score --format markdown` 与 `scip scorecard` 参与 [`scorecards/README.md`](scorecards/README.md) 社区榜单。
- 欢迎认领 [`good first issue`](https://github.com/InternLM/Sage-SciPerception/issues?q=is%3Aopen+label%3A%22good+first+issue%22) 或在 [Issues](https://github.com/InternLM/Sage-SciPerception/issues) 中留言参与共建。

## Contributors

<table>
  <tr>
    <td align="center">
      <a href="https://github.com/yuhangzang"><img src="https://github.com/yuhangzang.png?size=128" width="64" height="64" alt="yuhangzang"><br><sub><b>yuhangzang</b></sub></a>
    </td>
    <td align="center">
      <a href="https://github.com/zxzx818"><img src="https://github.com/zxzx818.png?size=128" width="64" height="64" alt="zxzx818"><br><sub><b>zxzx818</b></sub></a>
    </td>
    <td align="center">
      <a href="https://github.com/sushu0"><img src="https://github.com/sushu0.png?size=128" width="64" height="64" alt="sushu0"><br><sub><b>sushu0</b></sub></a>
    </td>
  </tr>
</table>

## 许可证

本仓库代码与文档采用 [Apache License 2.0](LICENSE) 开源。上游数据集、底座语言模型与科学编码器分别遵循各自的原许可证。

## 引用

如果你在研究或项目中使用了书生·元征（Sage-SciPerception / `scipkit`），请引用：

<!-- BEGIN:CATALOG:public-citation -->
```bibtex
@misc{sage_sciperception,
  author       = {{InternLM}},
  title        = {{Sage-SciPerception}},
  version      = {0.4.0},
  note         = {GitHub repository},
  year         = {2026},
  url          = {https://github.com/InternLM/Sage-SciPerception}
}
```
<!-- END:CATALOG:public-citation -->
