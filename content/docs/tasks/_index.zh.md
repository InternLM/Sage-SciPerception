---
title: 任务
description: 已发布 projector 的指标、得分与 checkpoint 文件。
weight: 20
icon: fa-solid fa-table
---

得分来自各任务选定 checkpoint 的生成答案。每个 checkpoint 对应各自任务和科学输入表示。如果想按学科了解各模态的科学背景、常见数据集与效果展示，请访问[模态总览](/modalities/)；本页汇总各 checkpoint 的技术接口与评测参数。

| 基准 / 任务 | 指标 ↑ | 得分 | 权重 | EvalKit |
|---|---|---:|---|---|
| [JARVIS-DFT](/docs/tasks/cif-jarvis/)<br>形成能预测 | MAD/MAE | **15.03** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/cif/jarvis) | [`llm4mat-jarvis`](/docs/guides/evaluation/#datasets) |
| [MPBind](/docs/tasks/protein-seq-mpbind/)<br>PPI 界面位点 | 逐蛋白 F1（%） | **61.12** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/protein-seq/mpbind) | [`mpbind-ba1`](/docs/guides/evaluation/#datasets) |
| [QM9S](/docs/tasks/spectra-qm9s/)<br>分子结构识别 | Acc@1（%） | **49.75** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/spectra/qm9s) | [`qm9s-allspectra`](/docs/guides/evaluation/#datasets) |
| [SciTS PHU01](/docs/tasks/ecg-phu01/)<br>心电分类 | 宏平均 F1（%） | **71.53** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/ecg/phu01) | [`scits-phu01`](/docs/guides/evaluation/#datasets) |
| [GUE splice](/docs/tasks/dna-splice/)<br>剪接位点分类 | MCC（%） | **87.87** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/dna/splice) | [`gue-splice`](/docs/guides/evaluation/#datasets) |
| [SciTS NEU06](/docs/tasks/eeg-neu06/)<br>睡眠分期 | 宏平均 F1（%） | **72.01** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/eeg/neu06) | [`scits-neu06`](/docs/guides/evaluation/#datasets) |
| [BEACON ncRNA](/docs/tasks/rna-ncrna/)<br>RNA 家族分类 | 准确率（%） | **97.35** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/rna/ncrna) | [`beacon-ncrna`](/docs/guides/evaluation/#datasets) |
| [SimXRD OL](/docs/tasks/xrd-simxrd/)<br>晶系分类 | 准确率（%） | **63.60** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/xrd/simxrd) | [`simxrd-ol`](/docs/guides/evaluation/#datasets) |
| [ATOM3D PSR](/docs/tasks/protein-struct-psr/)<br>蛋白质结构排序 | Spearman（%） | **35.36** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/protein-struct/psr) | [`atom3d-psr`](/docs/guides/evaluation/#datasets) |
| [hPancreas](/docs/tasks/sc-rna-hpancreas/)<br>单细胞注释 | 宏平均 F1（%） | **79.73** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/sc-rna/hpancreas) | [`hpancreas`](/docs/guides/evaluation/#datasets) |
| [SciTS 联合时序（20+1 集）](/docs/tasks/timeseries-scits/)<br>天文 · 地震 · 气象 · 生物声学 · 雷达 · 工业振动 · 心电/脑电 | EN / ZH 平均准确率（%） | **82.77 / 79.70** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/timeseries/scits) | [`eval_scits_glm53_checkpoint.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/tools/eval_scits_glm53_checkpoint.py) · CWRU **98.75 / 100.00** |
| [BBBC021](/docs/tasks/micro-bbbc021/)<br>多通道荧光显微成像 MoA | 宏平均 F1（%） | **65.33** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/microscopy/micro-bbbc021) | [`micro-bbbc021`](/docs/guides/evaluation/#datasets) |
| [DESI EDR SV3](/docs/tasks/astro-desi/)<br>天文光学光谱红移估计 | MAD/MAE | **19.94** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/astro-spectra/astro-desi) | [`astro-desi`](/docs/guides/evaluation/#datasets) |
| [QM9 3D](/docs/tasks/mol3d-qm9/)<br>3D 分子 HOMO-LUMO 能隙 | MAD/MAE | **8.58** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/mol3d/mol3d-qm9) | [`mol3d-qm9`](/docs/guides/evaluation/#datasets) |
| [Alberts 1H/13C NMR](/docs/tasks/nmr-elucidation/)<br>核磁共振结构解析 | Acc@1（%） | **56.75** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/nmr/nmr-elucidation) | [`nmr-elucidation`](/docs/guides/evaluation/#datasets) |
| [WeatherBench2 ERA5](/docs/tasks/weather-era5/)<br>3D 大气环流分型预报 | 宏平均 F1（%） | **71.11** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/weather/weather-era5) | [`weather-era5`](/docs/guides/evaluation/#datasets) |
| [MassSpecGym MS/MS](/docs/tasks/msms-massspecgym/)<br>串联质谱结构检索 | Acc@1（%） | **36.08** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/msms/msms-massspecgym) | [`msms-massspecgym`](/docs/guides/evaluation/#datasets) |
| [PAMAP2 100 Hz IMU](/docs/tasks/sensor-pamap2/)<br>可穿戴多轴传感（`MOMENT-1-base`） | 宏平均 F1（%） | **88.32** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/sensor/sensor-pamap2) | [`sensor-pamap2`](/docs/guides/evaluation/#datasets) |
| [OrganMNIST3D 64³ CT](/docs/tasks/med3d-ct/)<br>3D 体积 CT 器官分类（`M3D-CLIP`） | 宏平均 F1（%） | **90.05** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/med3d/med3d-ct) | [`med3d-ct`](/docs/guides/evaluation/#datasets) |
| [UHCSDB SEM](/docs/tasks/em-uhcsdb/)<br>材料扫描电镜微观组织（`DINOv2-base`） | 宏平均 F1（%） | **61.38** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/em/em-uhcsdb) | [`em-uhcsdb`](/docs/guides/evaluation/#datasets) |
| [CERN JetClass-II](/docs/tasks/hep-jetclass/)<br>高能物理粒子喷注（`ParT`） | 宏平均 F1（%） | **66.97** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/hep/hep-jetclass) | [`hep-jetclass`](/docs/guides/evaluation/#datasets) |
| [PatchCamelyon WSI](/docs/tasks/wsi-pathology/)<br>全切片病理癌转移识别（`Phikon`） | 宏平均 F1（%） | **90.77** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/wsi/wsi-pathology) | [`wsi-pathology`](/docs/guides/evaluation/#datasets) |
| [BEANS ENAbirds](/docs/tasks/audio-beans/)<br>生物声学谱图多标签（`AST`） | 宏平均 / Sample-F1（%） | **33.54 / 66.39** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/audio/audio-beans) | [`audio-beans`](/docs/guides/evaluation/#datasets) |
| [EuroSAT 13 波段](/docs/tasks/eo-eurosat/)<br>卫星多光谱遥感（`Clay v1.5`） | 宏平均 F1（%） | **94.69** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/eo/eo-eurosat) | [`eo-eurosat`](/docs/guides/evaluation/#datasets) |
| [OC20 IS2RE OOD](/docs/tasks/cat-oc20/)<br>催化表面 3D 吸附能（`EquiformerV2-31M`） | MAD/MAE | **2.60** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/catalysis/cat-oc20) | [`cat-oc20`](/docs/guides/evaluation/#datasets) |
| [多谱分子跨仪器（with-side）](/docs/tasks/mol-multispectra/)<br>3D+IR/Raman/UV+NMR+MS/MS 解析 | Tanimoto | **0.2490** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/mol-multispectra/mol-multispectra) | [`mol-multispectra`](/docs/guides/evaluation/#datasets) |
| [多谱分子跨仪器（no-side + RLVR）](/docs/tasks/mol-multispectra-noside/)<br>无读出 de novo 结构解析 + RDKit Verifier | Tanimoto / InChIKey14@1 | **0.2790 / 7.08%** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/mol-multispectra/mol-multispectra-noside) | [`mol-multispectra`](/docs/guides/evaluation/#datasets) |
| [LIVECell 显微延时视频](/docs/tasks/video-livecell/)<br>活细胞动态分类（`V-JEPA 2`） | 宏平均 F1（%） | **100.00** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/video/video-livecell) | [`video-livecell`](/docs/guides/evaluation/#datasets) |
| [The Well 2D PDE](/docs/tasks/pde-well/)<br>流体辐射冷却时间场（`Poseidon-B`） | 宏平均 F1（%） | **74.11** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/pde/pde-well) | [`pde-well`](/docs/guides/evaluation/#datasets) |
| [ENCODE GRCh38 K562](/docs/tasks/epi-encode/)<br>表观基因组染色质轨迹（`Enformer`） | 宏平均 F1（%） | **62.63** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/epi/epi-encode) | [`epi-encode`](/docs/guides/evaluation/#datasets) |
| [ABIDE-I CC400 fMRI](/docs/tasks/neuro-fmri/)<br>静息态脑功能连接组（`BrainLM-111M`） | 宏平均 F1（%） | **55.94** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/neuro/neuro-fmri) | [`neuro-fmri`](/docs/guides/evaluation/#datasets) |

> [!IMPORTANT] 不同任务的指标不能直接比较
> **MAD/MAE 是越高越好的比值。** MPBind 使用 assembly-1 重建评测集及逐蛋白平均 F1；PSR 使用平均 Spearman。`SciTS 联合时序` 为单个端到端联合训练的纯原始编码器 + 投影模块权重（覆盖 20 项中英主评测集与 CWRU 轴承故障诊断）；其余 {{% stat "cached_checkpoints" %}} 行为独立任务模块（合计覆盖 {{% stat "modalities" %}} 类表征模态 / {{% stat "benchmarks" %}} 项基准）。

每个任务页列出科学编码器、所需科学输入与训练步数。已发布组件见 [HF 模型卡](https://huggingface.co/internlm/Sage-SciPerception/blob/main/README_zh.md#已发布权重)及各权重配置。
