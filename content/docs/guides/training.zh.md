---
title: 训练投影模块
linkTitle: 训练
description: 用 XTuner 训练任务专用投影模块，科学编码器与语言模型全程冻结。
weight: 20
icon: fa-solid fa-graduation-cap
---

[TrainKit](https://github.com/InternLM/Sage-SciPerception/blob/main/trainkit/README.md) 基于 [XTuner](https://github.com/InternLM/xtuner) 训练科学投影模块。XTuner 负责训练器、FSDP、打包、调度器、损失与优化器；TrainKit 增加投影模块、提示词与监督掩码、打包序列中的载荷注入，以及推理示例和 [EvalKit](/docs/guides/evaluation/) 可直接读取的导出格式。

TrainKit 通过 `scip-train preflight`（`neu06-preflight` 作为向后兼容别名保留）与 [`recipes/projector_sft.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/trainkit/recipes/projector_sft.py) 支持全部 {{% stat "checkpoints" %}} 组已发布的 `atom` 与统一协同 `synergistic`（`trainkit.modalities.synergistic`）投影模块（{{% stat "modalities" %}} 类模态），涵盖可选的 `discrete`、`side`、`readout`、`task_head`、`output_scale`、`depth` 组件、多对象与 `atom_numbering` 提示词、多模态温度混合调度（`trainkit.mixture`）、纯原始波形联合 `TimeSeriesEncoder` + Projector 训练（`sage-training-raw-v1`、`SCIP_ENCODER_GRAD_CKPT=1`），以及单节点 EP8 冻结 FP8 专家训练（`SCIP_FP8_EXPERTS`、`SCIP_TRAIN_SIDE_ONLY=1`）。[`recipes/neu06_projector.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/trainkit/recipes/neu06_projector.py) 仍然保留，用于 NEU06 的严格校验。

下文的完整示例是 [SciTS NEU06 睡眠分期](/docs/tasks/eeg-neu06/)，也是首个公开配方。全部 {{% stat "checkpoints" %}} 组已发布任务的 2-row 训练样例均托管于 [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training)。

> [!NOTE] 数据准备不在本仓库范围内
> 训练读取已准备好的 `sage-training-data-v1` 导出：清单、某个切分的数据行，以及行内 `array_index` 指向的冻结编码器状态。数据准备、信号处理与特征编码不属于本仓库。

## 训练数据 {#training-data}

各任务的训练集均整理自对应公开科学数据集，并按受试者、蛋白 target、晶体几何或组分、或年份与 [EvalKit](/docs/guides/evaluation/) 官方保留评测集严格隔离。训练不直接输入原始信号或生物序列文本，而是读取冻结科学编码器输出（或谱图片段表征）与多轮对话行；计算语言监督损失时仅监督助手回复 token，科学载荷占位部分不参与 loss。

目前已通过验证的全部 {{% stat "checkpoints" %}} 组发布（{{% stat "modalities" %}} 类模态，总览 {{% stat "training_overview_rows" %}} 行）2-row 可运行训练样例托管于 [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training)，其中 {{% stat "cached_checkpoints" %}} 个单任务采用 `sage-training-data-v1` 缓存特征契约，`timeseries/scits` 采用 `sage-training-raw-v1` 纯原始波形契约：

```text
<export>/
  dataset.json          # 切分索引与清单元数据
  train.jsonl           # 多轮对话与 array_index 索引（不含原始信号或序列文本）
  features/
    features.json       # 特征宽度、dtype 与冻结编码器元信息
    index.jsonl         # 逐科学对象索引
    offsets.npy         # 逐对象特征切片偏移
    nodes.npy           # 冻结编码器状态或谱图片段数组
    modality.npy        # 可选离散通道（spectra/qm9s、nmr-elucidation、sensor-pamap2、cat-oc20、mol-multispectra）
    side.npy            # 可选科学读出侧通道（rna/ncrna、mpbind、hpancreas 及 v0.3.0/v0.4.0 各模态）
```

| 模态 / 任务 | 样例路径与 HF 配置 | 上游数据集 | 特征表示（`nodes.npy` / 附加通道） |
| --- | --- | --- | --- |
| [DNA（`dna/splice`）](/docs/tasks/dna-splice/) | `samples/dna/splice`（`splice`） | MAGICS-LAB DNABERT-2 GUE（`splice/reconstructed`） | `[2, 3]` DNABERT-2 剪接读出 |
| [RNA（`rna/ncrna`）](/docs/tasks/rna-ncrna/) | `samples/rna/ncrna`（`ncrna`） | BEACON（`NoncodingRNAFamily`） | `[238, 640]` RNA-FM 状态 + `side.npy`（`[2, 13]`） |
| [脑电（`eeg/neu06`）](/docs/tasks/eeg-neu06/) | `samples/eeg/neu06`（`neu06`） | PhysioNet Sleep-EDF（`sleep-cassette`） | `[68, 512]` REVE-Base 片段状态 |
| [晶体（`cif/jarvis`）](/docs/tasks/cif-jarvis/) | `samples/cif/jarvis`（`jarvis`） | JARVIS-DFT（`jdft-3d-20221212`） | `[22, 64]` CHGNet 0.3.0 原子状态 |
| [心电（`ecg/phu01`）](/docs/tasks/ecg-phu01/) | `samples/ecg/phu01`（`phu01`） | PTB-XL（`1.0.3`） | `[720, 768]` ST-MEM 片段状态 |
| [光谱（`spectra/qm9s`）](/docs/tasks/spectra-qm9s/) | `samples/spectra/qm9s`（`qm9s`） | QM9S（`DiffSpectra`） | `[694, 50]` 红外/拉曼/紫外片段 + `modality.npy` |
| [蛋白质结构（`protein-struct/psr`）](/docs/tasks/protein-struct-psr/) | `samples/protein-struct/psr`（`psr`） | ATOM3D PSR（`PSR-split-by-year`） | `[451, 384]` ProteinMPNN `v48-020` 状态 |
| [蛋白质序列（`protein-seq/mpbind`）](/docs/tasks/protein-seq-mpbind/) | `samples/protein-seq/mpbind`（`mpbind`） | MPBind BA1 | `[136, 1280]` ESM-2 状态 + `side.npy`（`[136, 2]`） |
| [X 射线衍射（`xrd/simxrd`）](/docs/tasks/xrd-simxrd/) | `samples/xrd/simxrd`（`simxrd`） | SimXRD-4M（`OLtrain`/`OLval`） | `[220, 512]` SimXRD 残差 CNN 状态 |
| [单细胞转录组（`sc-rna/hpancreas`）](/docs/tasks/sc-rna-hpancreas/) | `samples/sc-rna/hpancreas`（`hpancreas`） | hPancreas + 精选 CELLxGENE | `[66, 512]` scGPT 状态 + `side.npy`（`[2, 10]`） |
| [科学时序（`timeseries/scits`）](/docs/tasks/timeseries-scits/) | `samples/timeseries/scits`（`scits`） | SciTS 中英双语原始波形（CWRU + LEAVES） | 纯原始 `sage-training-raw-v1`（`raw_signals/` + 在线 `TimeSeriesEncoder`） |
| [荧光显微成像（`microscopy/micro-bbbc021`）](/docs/tasks/micro-bbbc021/) | `samples/microscopy/micro-bbbc021`（`micro-bbbc021`） | Broad Institute BBBC021 v1 | `[104, 384]` OpenPhenom 状态 + `side.npy`（`[2, 12]`） |
| [天文光学光谱（`astro-spectra/astro-desi`）](/docs/tasks/astro-desi/) | `samples/astro-spectra/astro-desi`（`astro-desi`） | DESI EDR SV3（`MultimodalUniverse/desi`） | `[128, 768]` SpecFormer 状态 + `side.npy`（`[2, 68]`） |
| [3D 分子（`mol3d/mol3d-qm9`）](/docs/tasks/mol3d-qm9/) | `samples/mol3d/mol3d-qm9`（`mol3d-qm9`） | QM9 3D 构象（`qm9_v3`） | `[32, 512]` Uni-Mol 原子状态 + `side.npy`（`[2, 32]`） |
| [核磁共振（`nmr/nmr-elucidation`）](/docs/tasks/nmr-elucidation/) | `samples/nmr/nmr-elucidation`（`nmr-elucidation`） | Alberts 1H+13C NMR（`nmiracle-datasets`） | `[128, 256]` 1D ResNet-Transformer + `modality.npy` + `side.npy`（`[2, 64]`） |
| [气象三维网格（`weather/weather-era5`）](/docs/tasks/weather-era5/) | `samples/weather/weather-era5`（`weather-era5`） | WeatherBench2 ERA5 5.625° | `[130, 1024]` ClimaX 状态 + `side.npy`（`[2, 4]`） |
| [串联质谱（`msms/msms-massspecgym`）](/docs/tasks/msms-massspecgym/) | `samples/msms/msms-massspecgym`（`msms-massspecgym`） | MassSpecGym（MCES 隔离） | `[100, 1024]` DreaMS SSL 状态 + `side.npy`（`[2, 8]`） |
| [可穿戴多轴传感（`sensor/sensor-pamap2`）](/docs/tasks/sensor-pamap2/) | `samples/sensor/sensor-pamap2`（`sensor-pamap2`） | PAMAP2 100 Hz IMU | `[80, 776]` MOMENT-1-base 状态 + `modality.npy` + `side.npy`（`[2, 12]`） |
| [3D 医学体积 CT（`med3d/med3d-ct`）](/docs/tasks/med3d-ct/) | `samples/med3d/med3d-ct`（`med3d-ct`） | MedMNIST3D OrganMNIST3D | `[132, 768]` M3D-CLIP 状态 + `side.npy`（`[2, 11]`） |
| [材料扫描电镜（`em/em-uhcsdb`）](/docs/tasks/em-uhcsdb/) | `samples/em/em-uhcsdb`（`em-uhcsdb`） | UHCSDB 钢材电镜图 | `[96, 768]` DINOv2-base 状态 + `side.npy`（`[2, 7]`） |
| [高能物理粒子喷注（`hep/hep-jetclass`）](/docs/tasks/hep-jetclass/) | `samples/hep/hep-jetclass`（`hep-jetclass`） | CERN JetClass-II | `[92, 128]` ParT 粒子点云状态 + `side.npy`（`[2, 10]`） |
| [全切片病理（`wsi/wsi-pathology`）](/docs/tasks/wsi-pathology/) | `samples/wsi/wsi-pathology`（`wsi-pathology`） | PatchCamelyon（Camelyon16） | `[44, 768]` Phikon ViT-B/16 状态 + `side.npy`（`[2, 2]`） |
| [生物声学谱图（`audio/audio-beans`）](/docs/tasks/audio-beans/) | `samples/audio/audio-beans`（`audio-beans`） | BEANS ENAbirds | `[130, 768]` AST 声谱状态 + `side.npy`（`[2, 33]`） |
| [卫星多光谱遥感（`eo/eo-eurosat`）](/docs/tasks/eo-eurosat/) | `samples/eo/eo-eurosat`（`eo-eurosat`） | EuroSAT 13 波段 Sentinel-2 | `[130, 1024]` Clay v1.5 状态 + `side.npy`（`[2, 10]`） |
| [催化表面 3D 原子系统（`catalysis/cat-oc20`）](/docs/tasks/cat-oc20/) | `samples/catalysis/cat-oc20`（`cat-oc20`） | OC20 IS2RE OOD | `[139, 512]` EquiformerV2-31M 状态 + `modality.npy` + `side.npy`（`[2, 32]`） |
| [多谱分子跨仪器（`mol-multispectra/mol-multispectra`）](/docs/tasks/mol-multispectra/) | `samples/mol-multispectra/mol-multispectra`（`mol-multispectra`） | QM9 / Multi-Spectra / MassSpecGym | `[64, 256]` MultiSpectraAligner 状态 + `modality.npy` + `side.npy`（`[2, 64]`） |
| [多谱分子无读出（`mol-multispectra/mol-multispectra-noside`）](/docs/tasks/mol-multispectra-noside/) | `samples/mol-multispectra/mol-multispectra-noside`（`mol-multispectra-noside`） | QM9 / Multi-Spectra / MassSpecGym | `[64, 256]` MultiSpectraAligner 状态 + `modality.npy`（无读出） |
| [活细胞显微延时视频（`video/video-livecell`）](/docs/tasks/video-livecell/) | `samples/video/video-livecell`（`video-livecell`） | LIVECell 8 细胞系视频 | `[80, 1024]` V-JEPA 2 tubelet 状态 + `side.npy`（`[2, 8]`） |
| [2D 流体 PDE 场视频（`pde/pde-well`）](/docs/tasks/pde-well/) | `samples/pde/pde-well`（`pde-well`） | The Well `turbulent_radiative_layer_2D` | `[130, 768]` Poseidon-B 状态 + `side.npy`（`[2, 9]`） |
| [表观基因组染色质轨迹（`epi/epi-encode`）](/docs/tasks/epi-encode/) | `samples/epi/epi-encode`（`epi-encode`） | ENCODE GRCh38 K562 | `[130, 3072]` Enformer 染色质状态 + `side.npy`（`[2, 5]`） |
| [静息态 fMRI 脑连接组（`neuro/neuro-fmri`）](/docs/tasks/neuro-fmri/) | `samples/neuro/neuro-fmri`（`neuro-fmri`） | ABIDE-I PCP CC400 | `[132, 768]` BrainLM-111M 状态 + `side.npy`（`[2, 2]`） |

每份两行切片均保留真实的 `array_index` 与重映射后的偏移，可直接跑通 `scip-train preflight`。需要完整训练切分时，可按[完整数据集申请说明](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training#full-training-data)或[仓库 Issue](https://github.com/InternLM/Sage-SciPerception/issues/new)联系。

## 安装 {#install}

Python 3.12。XTuner 锁定到固定 commit 并从源码检出加载，因此配方不依赖环境中已安装的 XTuner 版本：

```bash
WORK=/path/to/work
XTUNER=$WORK/xtuner
git clone https://github.com/InternLM/xtuner.git "$XTUNER"
git -C "$XTUNER" checkout 79b9615c53e1b23e11d4dc37fd7eb66bbcefb3df
```

按同一 commit 的[安装指南](https://github.com/InternLM/xtuner/blob/79b9615c53e1b23e11d4dc37fd7eb66bbcefb3df/docs/en/get_started/installation.md)安装 XTuner 自身的训练依赖。配方以 tilewise FP8 训练冻结的 MoE 底座，因此该指南中的 *Install GroupedGEMM* 与 *Install AdaptiveGEMM* 两步都适用，其 flash-attn 建议同样适用。然后安装本仓库的包：

```bash
pip install scipkit   # 或从源码目录安装：python -m pip install ./evalkit ./trainkit
```

纯 CPU 测试既不需要 XTuner 也不需要 GPU：

```bash
uv run --no-project --with pytest --with ./evalkit --with ./trainkit --python 3.12 pytest trainkit/tests -q
```

## 输入 {#inputs}

默认运行**不读取投影模块权重**，只读取组件的 `config.json`，用于确定架构、输出宽度与提示词布局。

```bash
WORK=/path/to/work
GLM=$WORK/GLM-5.3-Flash-BF16
PROJECTOR=$WORK/component/projectors/glm-5.3-flash/eeg/neu06
DATA=$WORK/training-samples/samples/eeg/neu06

hf download zai-org/GLM-5.3-Flash-BF16 \
  --revision f9fed3bbc82291073373d67452e9f25317ef7577 --local-dir "$GLM"
hf download internlm/Sage-SciPerception projectors/glm-5.3-flash/eeg/neu06/config.json \
  --revision 7c228fc03394027fed19bda1ff26388394b0031a --local-dir "$WORK/component"
hf download internlm/Sage-SciPerception-Training --repo-type dataset \
  --include "samples/eeg/neu06/*" --local-dir "$WORK/training-samples"
```

在自有数据上训练时，把 `$DATA` 换成你自己的导出。

## 预检 {#preflight}

预检使用配方自身的 `DataloaderConfig`，向 XTuner 索取数据集、采样器与整理器，因此给出的数字就是实际运行时的配置。预检不需要 GPU：

```bash
RUN=${RUN:-$WORK/runs/trial}
SCIP_PACK_MAX_LENGTH=${SCIP_PACK_MAX_LENGTH:-2048}
SCIP_GLOBAL_BATCH_SIZE=${SCIP_GLOBAL_BATCH_SIZE:-2}
SCIP_PACK_CHUNK_SIZE=${SCIP_PACK_CHUNK_SIZE:-1}
SCIP_TOTAL_EPOCH=${SCIP_TOTAL_EPOCH:-1}
PYTHONPATH="$XTUNER" scip-train preflight \
  --manifest "$DATA/dataset.json" --model "$GLM" \
  --projector-config "$PROJECTOR/config.json" --work-dir "$RUN/preflight" \
  --pack-max-length "$SCIP_PACK_MAX_LENGTH" --global-batch-size "$SCIP_GLOBAL_BATCH_SIZE" \
  --total-epoch "$SCIP_TOTAL_EPOCH" --sp-size 8 --pack-chunk-size "$SCIP_PACK_CHUNK_SIZE"
```

`sizing` 报告打包数、每轮步数、总步数、warmup 步数和被丢弃的尾包；完整报告写入 `$RUN/preflight/preflight.json`。`scip-train neu06-preflight` 作为 `scip-train preflight` 的别名保留，参数完全相同。

> [!IMPORTANT] 尺寸约束
> `global_batch_size` 必须能被数据并行规模整除，后者为 `world_size / sp_size` —— 16 卡在 SP8 下得到 DP2，因此全局 batch 必须为偶数，最小为 2。`pack_max_length` 必须能被 `sp_size` 整除。`round_up=False` 会丢弃尾包而不是补齐，因此每轮消耗 `packs // global_batch_size` 个包：如果某个切分打包后的数量少于全局 batch，步数会降为零。

打包按行的分块独立进行。示例设置 `--pack-chunk-size 1`，使其两行形成两个包，正好填满一个全局 batch。完整配方使用的分块大小为 100000。

## 训练 {#train}

完整配方在两台八卡节点上运行。公开样例用 XTuner 的 CPU 预检做过检查。每个节点各运行一次命令，两端使用相同的输入路径，且两端 `$RUN` 下都要有预检报告。

```bash
REPO=/path/to/Sage-SciPerception
RUN=${RUN:-$WORK/runs/trial}
export PYTHONPATH="$XTUNER"

export SCIP_MODEL_PATH="$GLM"
export SCIP_MANIFEST="$DATA/dataset.json"
export SCIP_PROJECTOR="$PROJECTOR"
export SCIP_PROJECTOR_SEED=20261129
read -r SCIP_PACK_MAX_LENGTH SCIP_GLOBAL_BATCH_SIZE SCIP_PACK_CHUNK_SIZE \
  SCIP_TOTAL_EPOCH SCIP_SP_SIZE SCIP_HF_INTERVAL < <(
  python -c 'import json,sys; s=json.load(open(sys.argv[1]))["sizing"]; print(*(s[k] for k in sys.argv[2:]))' \
    "$RUN/preflight/preflight.json" pack_max_length global_batch_size pack_chunk_size total_epoch sp_size steps_per_epoch
)
export SCIP_PACK_MAX_LENGTH SCIP_GLOBAL_BATCH_SIZE SCIP_PACK_CHUNK_SIZE SCIP_TOTAL_EPOCH SCIP_SP_SIZE SCIP_HF_INTERVAL
export SCIP_EXPERIMENT=${SCIP_EXPERIMENT:-neu06-projector-trial}
export XTUNER_WORK_DIR="$RUN/work_dir"

python -m torch.distributed.run \
  --nnodes 2 --nproc_per_node 8 \
  --node_rank "${NODE_RANK:?set by your launcher}" \
  --master_addr "${MASTER_ADDR:?set to the rank-0 host}" \
  --master_port "${MASTER_PORT:?pick one free port, the same on both replicas}" \
  "$XTUNER/xtuner/v1/train/cli/sft.py" \
  --config "$REPO/trainkit/recipes/projector_sft.py"
```

`recipes/projector_sft.py` 是通用配方，适用于全部已发布模态；若需要 NEU06 的严格校验，改用 `recipes/neu06_projector.py`。

在完整数据上训练时，在训练 shell 中设置以下值，然后重新运行上面的预检与训练命令：

```bash
DATA=/path/to/training-export
RUN=$WORK/runs/full
SCIP_PACK_MAX_LENGTH=16384
SCIP_GLOBAL_BATCH_SIZE=2
SCIP_PACK_CHUNK_SIZE=100000
SCIP_EXPERIMENT=neu06-projector-muon-8e-6
```

配方由 GLM 多模态 SFT 配置缩放而来：SP8/EP8 配 deepep dispatcher、tilewise FP8 GEMM、`torch.compile`、NoPE-MLA 后端、分块主 CE（1024，按 token 归约）、七个共享 MTP 深度（0.1）、Muon（lr 8e-6、`weight_decay` 0.1、`swap_optimizer`）、10% warmup 后恒定学习率、训练一轮。打包长度与全局 batch 来自预检。`SCIP_LR` 是唯一预期的调参开关，并会写入每次导出。

## 导出与热启动 {#export}

每个保存的步骤会写出 `projector.safetensors` 和一个 `config.json`，其 `training` 字段记录学习率、尺寸、初始化方式及其随机种子、清单版本、运行读取的 `dataset.json` 与 `features.json`，以及这些文件携带的编码器版本。按[评测指南](/docs/guides/evaluation/)为导出评分。

若要从已发布的投影模块继续训练而不是重新初始化，把其权重下载到上述 `config.json` 旁边，并指定模式：

```bash
hf download internlm/Sage-SciPerception projectors/glm-5.3-flash/eeg/neu06/projector.safetensors \
  --revision 7c228fc03394027fed19bda1ff26388394b0031a --local-dir "$WORK/component"

export SCIP_PROJECTOR_INIT=warm-start
export SCIP_PROJECTOR_SHA256=3abbf3868cc6977b4a062bdd8938c045b65182a1b094e9cb3a2029394cf00f7e
unset SCIP_PROJECTOR_SEED
```

`SCIP_PROJECTOR_SHA256` 为可选项，会与即将加载的文件做校验；上面的值是该组件在 Hugging Face 上列出的值。

## 单节点 EP8 冻结 FP8 训练 {#ep8-fp8}

除双机 16 卡 BF16 外，`recipes/projector_sft.py` 也支持在单机 8 卡上通过 `SCIP_FP8_EXPERTS` 加载匹配的官方 FP8 路由专家权重并设置 `SCIP_EP_SIZE=8`、`SCIP_SP_SIZE=8`、`SCIP_GLOBAL_BATCH_SIZE=1`。若配置 `SCIP_TRAIN_SIDE_ONLY=1`（如 `sc-rna/hpancreas`），核心状态/位置权重保持严格零更新，仅微调 `side` 通道与输出投影头。
