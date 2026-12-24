---
title: sensor/sensor-pamap2（可穿戴多轴传感（PAMAP2））
linkTitle: sensor/sensor-pamap2
description: glm-5.3-flash/sensor/sensor-pamap2 checkpoint 接口规格与评测参数。
weight: 180
---

本页列出 `glm-5.3-flash/sensor/sensor-pamap2` 的技术接口与评测参数；模态背景与数据说明请查看[模态总览](/modalities/medicine/ecg/)。

| 参数 | 值 |
|---|---|
| 任务 ID | `glm-5.3-flash/sensor/sensor-pamap2` |
| 底座修订 | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| 冻结编码器 | `AutonLab/MOMENT-1-base` |
| 投影结构 | `atom`（`feature_dim=776`、`hidden_dim=1024`、`max_atoms=40`、`side_dim=12`、`output_dim=4096`） |
| EvalKit 数据集 | [`sensor-pamap2`](/docs/guides/evaluation/#datasets)（`pamap2-har-subject-disjoint-v1`，1,003 unseen-subject windows，纯标准库 CPU 计分） |
| 发布成绩 | 宏平均 F1 **88.32%** · 准确率 **90.93%**（第 624 步；超越文本基线 `22.24%` 与 Gate 1 `87.98%`） |
| 权重 | [Projector（`internlm/Sage-SciPerception`）](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/sensor/sensor-pamap2) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/sensor/sensor-pamap2/config.json) |
| 训练样例 | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/sensor/sensor-pamap2)（`samples/sensor/sensor-pamap2`，config `sensor-pamap2`） |

## 下载与评测

```bash
pip install "scipkit[infer]"
scip download glm-5.3-flash/sensor/sensor-pamap2 --local-dir ./checkpoints
scip eval score --task sensor-pamap2 \
  --references /path/to/test_references.jsonl \
  --responses /path/to/responses.jsonl --out-dir /path/to/score
```
