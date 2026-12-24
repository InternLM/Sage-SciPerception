---
title: 训练投影模块并扩展评测
description: 准备特征导出数据，检查 XTuner 打包，并注册新的评测数据集。
book_kind: chapter
book_number: 5
weight: 50
outputs: [HTML, print, markdown]
linkTitle: 训练与模态扩展
icon: fa-solid fa-sliders
---

TrainKit 在冻结的语言模型主干（GLM-5.3-Flash 或 Qwen3）上训练科学投影模块，同时支持冻结特征缓存（`sage-training-data-v1`）与纯原始时序编码器联合训练（`sage-training-raw-v1`）。XTuner 提供训练器、FSDP、样本打包、优化器和损失计算；TrainKit 负责投影模块（`atom` 或统一 `synergistic`）、提示词与监督掩码，以及将投影后的载荷插入打包序列。

## 读取训练导出数据 {#data}

[公开样本数据集](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training)覆盖全部 {{% stat "checkpoints" %}} 组发布（30 份 `sage-training-data-v1` 两行切片与纯原始 `samples/timeseries/scits/`），其中 `samples/eeg/neu06/` 提供了 NEU06 示例。`sage-training-data-v1` 导出包含以下内容：

- `dataset.json` 声明格式、各划分的 JSONL 文件和 `features.json` 路径。路径相对于清单文件解析。
- 划分文件中的每一行描述一个训练样本。`array_index` 按提示词中的对象顺序索引冻结特征缓存。
- `features.json` 描述缓存，`offsets.npy` 指出每个对象在 `nodes.npy` 特征数组中的区间。部分组件还需要离散特征列（`modality.npy`）或侧输入（`side.npy`）。

根据组件的 `scientific_inputs` 和 `prompt` 确定导出内容。[TrainKit 读取器](https://github.com/InternLM/Sage-SciPerception/blob/main/trainkit/src/trainkit/dataset.py)展示了清单和缓存的读取方式。

## 训练前检查打包结果 {#preflight}

从公开仓库根目录开始。先安装[固定版本的 XTuner 及其依赖](/docs/guides/training/#install)，将 `XTUNER` 设为该源码目录，将 `GLM` 设为匹配的本地主干模型目录。下列命令还需要 `huggingface_hub` 提供的 `hf`，以及 [CPU 快速校验章节](/book/02-quickstart-cpu/)安装的根目录依赖。预检读取投影模块配置（遇到 `sage-training-raw-v1` 清单时会自动路由到 raw 预检），下载的组件权重可用于可选的热启动。

```bash
WORK=./training-work
DATA=$WORK/training-samples/samples/eeg/neu06
COMPONENT=./checkpoints/projectors/glm-5.3-flash/eeg/neu06

pip install scipkit   # 或在源码根目录：pip install -e .
hf download internlm/Sage-SciPerception-Training --repo-type dataset \
  --include "samples/eeg/neu06/*" --local-dir "$WORK/training-samples"
scip download glm-5.3-flash/eeg/neu06 --local-dir ./checkpoints

PYTHONPATH="$XTUNER" scip train preflight \
  --manifest "$DATA/dataset.json" --model "$GLM" \
  --projector-config "$COMPONENT/config.json" --work-dir "$WORK/preflight" \
  --pack-max-length 2048 --global-batch-size 2 \
  --total-epoch 1 --sp-size 8 --pack-chunk-size 1
```

预检在 CPU 上运行训练配方的数据集、采样器和批整理器。查看 `preflight.json` 中的 `sizing`，核对打包数、训练步数、预热步数和丢弃的尾包。训练时，总进程数必须能被序列并行大小（`SP`）整除，数据并行大小（`DP`）为 `world_size / SP`。`pack_max_length` 必须是 SP 的倍数，`global_batch_size` 必须是 DP 的倍数。`round_up=False` 时，每轮步数为 `packs // global_batch_size`。示例按每块一行打包，两行得到两个包，正好填满全局批大小为二的一批。

## 选择训练配方并导出 {#train}

[`recipes/projector_sft.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/trainkit/recipes/projector_sft.py) 覆盖全部 {{% stat "checkpoints" %}} 组已发布任务（{{% stat "modalities" %}} 类模态），同时支持 `atom` 与统一 `synergistic` 投影器、多机 BF16 或单机 8 卡 EP8 冻结 FP8（`SCIP_FP8_EXPERTS`）以及纯原始时序联合训练（`SCIP_INPUT_MODE=raw`、`SCIP_TRAIN_ENCODER=1`）。Qwen3 主干请使用 [`recipes/qwen3_projector_sft.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/trainkit/recipes/qwen3_projector_sft.py)；需要严格 NEU06 校验时使用 [`recipes/neu06_projector.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/trainkit/recipes/neu06_projector.py)。按[训练指南](/docs/guides/training/#train)将预检得到的参数传给 XTuner。导出的 `config.json` 与 `projector.safetensors` 沿用已发布检查点的组件接口，兼容的推理客户端可以加载这份导出，EvalKit 则为生成的预测评分。

## 添加评测数据集 {#extend}

在 EvalKit 相应的基准模块中实现一个 `EvalDataset` 子类，为它指定唯一的 `name` 和带版本的 `protocol`。用 `load` 读取以 `eval_id` 标识的固定参考集，用 `metadata` 记录来源和评分规则，用 `score_items` 解析预测并计算指标。如果协议的提取规则一致，可复用 `answer_span`。在 `datasets/__init__.py` 中注册子类，并添加覆盖参考集校验、缺失预测及评分的固定测试数据。[数据集契约测试](https://github.com/InternLM/Sage-SciPerception/blob/main/evalkit/tests/test_dataset_contract.py)展示了新增实现如何接入现有命令行和评分器。
