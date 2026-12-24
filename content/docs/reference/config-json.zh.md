---
title: config.json 配置规范
linkTitle: config.json
description: 已发布 sage-projector-v1 checkpoint 配置与 TrainKit 导出配置的字段说明。
weight: 10
icon: fa-solid fa-file-code
---

每个已发布组件目录都包含 `projector.safetensors` 和一个遵循 `format_version: "sage-projector-v1"` 的 `config.json`。

## 顶层字段 {#top-level}

| 字段 | 说明 |
|---|---|
| `format_version` | 格式版本标识，当前为 `"sage-projector-v1"`。 |
| `component_type` | 组件类型，值为 `"scientific_projector"`。 |
| `task` | 与仓库索引对应的任务标识（例如 `"cif/jarvis"`、`"eeg/neu06"`）。 |
| `weights` | 同目录下的权重文件名，值为 `"projector.safetensors"`。 |
| `projector` | 供 `modeling_projector.build` 读取的架构配置对象（见下表）。 |
| `output_dim` | 目标语言模型输入嵌入维度（例如 `4096`）。 |
| `base_model` | 对象，包含 `repo_id`、`revision`、`dtype` 与 `training_fingerprint`（纯原始联合训练权重如 `timeseries/scits` 使用 `config_sha256`）。 |
| `prompt` | 提示词渲染布局：`system`、`names`、`template_kwargs`、`include_reasoning` 与 `atom_numbering`。 |
| `scientific_inputs` | 缓存特征 checkpoint 为数组，每项包含 `encoder`、`preprocessing`、`representation`（`feature_dim`、`modality`、`rows`、`maximum_tokens`）、`scientific_readout` 与 `side_features_per_object`；纯原始联合训练权重（如 `timeseries/scits`）为对象，包含 `input_mode: "raw"`、`encoder_package`、`feature_dim`、`max_time_points`、`transport_dtype`。 |
| `training_step` | 导出该 checkpoint 时的整数训练步数。 |
| `training` | 可选溯源字段，由 TrainKit 导出写入（包含 `step`、`export`、`xtuner_revision`、`initialized_from`、`trainable_parameters`、学习率，联合编码器训练另含 `encoder_trainable_parameters` 与 `encoder_learning_rate`，以及尺寸配置、清单版本与 `dataset.json` / `features.json` 溯源信息）。 |

## `projector` 字段说明 {#projector}

当前已发布的 {{% stat "checkpoints" %}} 个 checkpoint 均采用 `kind: "atom"`。结合已发布配置与 `modeling_projector.build`，各字段含义如下：

| 字段 | 适用范围 | 说明 |
|---|---|---|
| `id` | 通用（`atom`） | 架构标识（例如 `"scientific-cif-positions"`）。 |
| `kind` | 通用 | `"atom"`、`"synergistic"`（带自适应门控路由的统一多模态 `SynergisticProjector`）、`"atom-set"`，或未设置时退回 lead projector。 |
| `modality` | 通用（`atom`） | 模态标识（例如 `"cif"`、`"eeg"`、`"spectra"`）。 |
| `feature_dim` | 通用 | 每个科学 token 或原子的输入特征维度。 |
| `tokens` | Lead / `atom` | `atom` 配置为 `null`；`LeadProjector` 为整数槽位数。 |
| `hidden_dim` | 通用（`atom` / Lead） | MLP 隐藏层宽度。 |
| `index_dim` | 通用（`atom` / `atom-set`） | 可学习位置嵌入宽度（`atom_index`）。 |
| `max_atoms` | 通用（`atom` / `atom-set`） | `atom_index` 的最大位置槽位数。 |
| `discrete_sizes`、`discrete_dim` | 可选（`atom`） | 逐原子离散属性嵌入表大小与嵌入维度（例如 `spectra/qm9s`：`[3]`、`16`）。 |
| `side_dim`、`side_hidden_dim` | 可选（`atom`） | 逐对象侧特征宽度与侧通道 MLP 隐藏宽度（例如 `protein-seq/mpbind`：`2` / `128`；`rna/ncrna`：`13` / `128`）。 |
| `task_head_outputs` | 可选 | 辅助任务头输出维度（`protein-seq/mpbind`、`protein-struct/psr` 为 `1`）。 |
| `readout_classes`、`readout_uses_side` | 可选（`atom`） | 预训练科学分类读出类别数及是否拼接侧特征（`protein-seq/mpbind`：`1`、`false`）。 |
| `output_scale`、`depth`、`block_mult`、`block_exit_norm` | 可选 | 输出 L2 范数缩放及残差 MLP 块相关参数。 |
| `graph_layers`、`graph_hidden_dim` | 可选（`atom`） | 基于图边与键类型的键消息残差层参数。 |
| `context_layers`、`context_dim`、`context_heads` | 可选（`atom`） | 对象内部 Transformer 上下文残差层参数。 |
| `model_dim`、`layers`、`heads`、`ffn_dim` | `atom-set` | `AtomSetProjector` 的 Transformer 编码器参数。 |

## 示例（`cif/jarvis/config.json`） {#example}

```json
{
  "format_version": "sage-projector-v1",
  "component_type": "scientific_projector",
  "task": "cif/jarvis",
  "weights": "projector.safetensors",
  "projector": {
    "hidden_dim": 1024,
    "id": "scientific-cif-positions",
    "kind": "atom",
    "modality": "cif",
    "feature_dim": 64,
    "tokens": null,
    "index_dim": 32,
    "max_atoms": 512
  },
  "output_dim": 4096,
  "base_model": {
    "repo_id": "zai-org/GLM-5.3-Flash-BF16",
    "revision": "f9fed3bbc82291073373d67452e9f25317ef7577",
    "dtype": "bfloat16",
    "training_fingerprint": "5113ec01897c403098c40c38c897d9abb67222ec5caca80a862129037b30e6ea"
  },
  "prompt": {
    "system": "You are reading one crystal. Answer from the supplied scientific payload. Give brief reasoning and then the requested answer format.",
    "names": [["crystal"], ["First crystal", "Second crystal"]],
    "template_kwargs": { "reasoning_effort": "low" },
    "include_reasoning": true,
    "atom_numbering": false
  },
  "scientific_inputs": [
    {
      "encoder": {
        "name": "chgnet-0.3.0",
        "checkpoint_sha256": "d14ab7c0f093efe64b60a7bcd540bca10e74fb7f46c86108a079af60524659d1",
        "states": "one 64-dimensional state per atom entering the energy MLP; 6/3 angstrom cutoffs"
      },
      "preprocessing": null,
      "representation": {
        "feature_dim": 64,
        "modality": "cif",
        "rows": 60698,
        "maximum_tokens": 140
      },
      "scientific_readout": null,
      "side_features_per_object": false
    }
  ],
  "training_step": 2822
}
```
