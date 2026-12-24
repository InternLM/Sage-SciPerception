---
title: 科学感知与投影模块架构
description: 了解科学表征如何成为 GLM-5.3-Flash 的提示词嵌入。
book_kind: chapter
book_number: 1
weight: 10
outputs: [HTML, print, markdown]
linkTitle: 感知与投影架构
icon: fa-solid fa-diagram-project
---


每个 Sage-SciPerception 检查点将一项科学任务接入冻结的 GLM-5.3-Flash 主干模型。冻结的科学编码器或固定的预处理流程生成任务所需的特征行，训练得到的 `atom` 投影模块再将特征行及其位置映射到主干模型的嵌入维度。客户端把投影结果插入按对话模板生成的提示词中，GLM 便能将它们与文本一起处理。

{{< fig num="1-1" id="fig-framework" src="https://raw.githubusercontent.com/InternLM/Sage-SciPerception/main/assets/framework-zh.gif" alt="科学表征经过投影模块后进入语言模型" caption="从科学输入到语言模型嵌入。" />}}

## 检查点的内容 {#checkpoint}

Hugging Face 仓库根目录的 `config.json` 将组件 ID 映射到相应目录。每个组件目录也有一个 `config.json`，用来描述 `sage-projector-v1` 组件并指定 `projector.safetensors` 权重文件。准备输入前先查阅以下字段：

- `scientific_inputs` 指定编码器、预处理、特征宽度，以及可能用到的科学读出或侧输入。
- `projector` 指定模块结构和可选输入，`output_dim` 指定目标嵌入维度。
- `base_model` 固定语言模型的仓库及修订号，`prompt` 描述科学载荷在对话模板中的布局。
- `task` 标识任务，`training_step` 记录导出时的训练步数。TrainKit 导出还可以包含记录训练来源的 `training` 字段。

字段含义详见[配置参考](/docs/reference/config-json/)。

## 已发布检查点（{{% stat "modalities" %}} 类模态） {#modalities}

下表的组件后缀均与前缀 `glm-5.3-flash/` 一起使用。每行特征可以对应一个原子、残基、分块或任务定义的其他单位。

{{< tbl num="1-1" id="tbl-modalities" caption="各已发布检查点所需的科学输入。" >}}
| 组件后缀 | 科学表征 | 任务 |
| --- | --- | --- |
| `cif/jarvis` | CHGNet 0.3.0 原子状态 | [形成能预测](/docs/tasks/cif-jarvis/) |
| `protein-seq/mpbind` | ESM-2 残基状态及经任务适配的 ESMC 读出 | [界面位点预测](/docs/tasks/protein-seq-mpbind/) |
| `spectra/qm9s` | 红外、拉曼和紫外—可见光谱分块及类型索引 | [分子结构识别](/docs/tasks/spectra-qm9s/) |
| `ecg/phu01` | 缓存的心电位置特征 | [心电分类](/docs/tasks/ecg-phu01/) |
| `dna/splice` | 经任务适配的 DNABERT-2 概率读出 | [剪接位点分类](/docs/tasks/dna-splice/) |
| `eeg/neu06` | REVE-base 分块状态及对应位置 | [睡眠分期](/docs/tasks/eeg-neu06/) |
| `rna/ncrna` | RNA-FM 状态及经任务适配的 RiNALMo 集成读出 | [RNA 家族分类](/docs/tasks/rna-ncrna/) |
| `xrd/simxrd` | XRD CNN 卷积状态 | [晶系分类](/docs/tasks/xrd-simxrd/) |
| `protein-struct/psr` | ProteinMPNN 残基状态或连续区间均值 | [蛋白质结构排序](/docs/tasks/protein-struct-psr/) |
| `sc-rna/hpancreas` | 微调 scGPT 状态及温度校准 10 类读出 | [单细胞注释](/docs/tasks/sc-rna-hpancreas/) |
| `timeseries/scits` | 随附 `TimeSeriesEncoder` 在线编码的纯原始波形 | [纯原始联合科学时序（20+1 集）](/docs/tasks/timeseries-scits/) |
| `microscopy/micro-bbbc021` | OpenPhenom 多尺度视野表征及校准 12 类 MoA 读出 | [荧光显微成像 MoA 分类](/docs/tasks/micro-bbbc021/) |
| `astro-spectra/astro-desi` | SpecFormer 光学光谱表征及校准红移读出 | [天文光学光谱红移估计](/docs/tasks/astro-desi/) |
| `mol3d/mol3d-qm9` | Uni-Mol 三维原子表征及 5-fold 校准能隙读出 | [3D 分子 HOMO-LUMO 能隙](/docs/tasks/mol3d-qm9/) |
| `nmr/nmr-elucidation` | 1D ResNet-Transformer 1H+13C 核磁表征、谱型索引及子结构读出 | [核磁共振结构解析](/docs/tasks/nmr-elucidation/) |
| `weather/weather-era5` | ClimaX-5.625° 三维全球大气表征及校准 4 类环流读出 | [气象三维环流分型预报](/docs/tasks/weather-era5/) |
| `msms/msms-massspecgym` | DreaMS SSL 碎片峰表征及校准 8 选 1 异构体检索读出 | [串联质谱结构检索](/docs/tasks/msms-massspecgym/) |
| `sensor/sensor-pamap2` | MOMENT-1-base 100 Hz 传感表征、模态索引及校准 12 类 HAR 读出 | [可穿戴传感活动识别](/docs/tasks/sensor-pamap2/) |
| `med3d/med3d-ct` | M3D-CLIP 64³ 体积 CT 表征及校准 11 类器官读出 | [3D 腹部医学体积 CT](/docs/tasks/med3d-ct/) |
| `em/em-uhcsdb` | DINOv2-base 多尺度 SEM 表征及校准 7 类微观组织读出 | [材料扫描电镜微观组织](/docs/tasks/em-uhcsdb/) |
| `hep/hep-jetclass` | ParT 变长粒子点云表征及校准 10 类喷注读出 | [高能物理粒子喷注分类](/docs/tasks/hep-jetclass/) |
| `wsi/wsi-pathology` | Phikon ViT-B/16 病理切片表征及校准癌转移读出 | [全切片组织病理](/docs/tasks/wsi-pathology/) |
| `audio/audio-beans` | AST 二维声谱表征及校准 26 类多标签读出 | [生物声学谱图多标签](/docs/tasks/audio-beans/) |
| `eo/eo-eurosat` | Clay v1.5 13 波段哨兵二号表征及校准 10 类地物读出 | [卫星多光谱对地观测](/docs/tasks/eo-eurosat/) |
| `catalysis/cat-oc20` | EquiformerV2-31M 三维原子表征、基底/吸附物索引及校准能量读出 | [催化表面 3D 吸附能](/docs/tasks/cat-oc20/) |
| `mol-multispectra/mol-multispectra` | MultiSpectraAligner 3D/红外/拉曼/紫外/核磁/质谱对齐表征、仪器索引及子结构读出 | [多谱分子跨仪器解析（with-side）](/docs/tasks/mol-multispectra/) |
| `mol-multispectra/mol-multispectra-noside` | MultiSpectraAligner 跨仪器表征与仪器索引（无读出 + RDKit 物理 Verifier） | [多谱分子跨仪器解析（no-side + RLVR）](/docs/tasks/mol-multispectra-noside/) |
| `video/video-livecell` | V-JEPA 2 双尺度时空 tubelet 表征及校准 8 细胞系读出 | [活细胞显微延时视频](/docs/tasks/video-livecell/) |
| `pde/pde-well` | Poseidon-B 时空流体 PDE 表征及校准冷却时间读出 | [2D 湍流辐射 PDE 场视频](/docs/tasks/pde-well/) |
| `epi/epi-encode` | Enformer 链等变染色质表征及校准 5 类调控态读出 | [表观基因组染色质轨迹](/docs/tasks/epi-encode/) |
| `neuro/neuro-fmri` | BrainLM-111M + CC400 脑连接组表征及校准诊断读出 | [静息态 fMRI 脑连接组](/docs/tasks/neuro-fmri/) |
{{< /tbl >}}

生成预测前，请在[任务页面](/docs/tasks/)核对具体表征。部分检查点还依赖需要另行获取的科学编码器或经任务适配的权重。
