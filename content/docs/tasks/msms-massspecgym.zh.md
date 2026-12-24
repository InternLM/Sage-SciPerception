---
title: msms/msms-massspecgym（MassSpecGym 串联质谱结构检索）
linkTitle: msms/msms-massspecgym
description: glm-5.3-flash/msms/msms-massspecgym checkpoint 接口规格与评测参数。
weight: 170
---

本页列出 `glm-5.3-flash/msms/msms-massspecgym` 的技术接口与评测参数；模态背景与数据说明请查看[质谱（MS/MS）模态](/modalities/chemistry/ms/)。

| 参数 | 值 |
|---|---|
| 任务 ID | `glm-5.3-flash/msms/msms-massspecgym` |
| 底座修订 | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb`（`frozen-fp8-single-node-ep8`） |
| 投影结构 | `atom`（`feature_dim=1024`、`hidden_dim=1024`、`index_dim=32`、`max_atoms=65`、`side_dim=8`、`side_hidden_dim=128`、`output_dim=4096`） |
| 输入通道 | 至多 65 个标准化 1,024 维冻结 DreaMS SSL 峰表征 token（`[<=65, 1024]`，`float16`，前体离子 + 至多 64 个碎片峰）+ 校准 8 选 1 异构体检索 `side` 向量（`[8]`，`float32`，`temperature=1.4379`）；`atom_numbering=false` |
| EvalKit 数据集 | [`msms-massspecgym`](/docs/guides/evaluation/#datasets)（`massspecgym-v1`，2,819 个官方 MCES 隔离测试分子，纯标准库 CPU 计分） |
| 发布成绩 | Acc@1 **36.08%** · 宏平均 F1 **36.09%**（`1,017 / 2,819`，第 3,198 步；超越峰列表文本基线 `12.06%` 与独立读出头 `35.93%`） |
| 权重与读出头 | [Projector（`internlm/Sage-SciPerception`）](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/msms/msms-massspecgym) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/msms/msms-massspecgym/config.json) · [DreaMS 校准读出头](https://huggingface.co/internlm/Sage-SciPerception/tree/main/encoders/msms/msms-massspecgym) |
| 训练样例 | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/msms/msms-massspecgym)（`samples/msms/msms-massspecgym`，config `msms-massspecgym`） |

## CPU 自检与评测

[`examples/msms_massspecgym/infer_msms_massspecgym.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/msms_massspecgym/infer_msms_massspecgym.py) 支持在纯 PyTorch 环境下直接用 2-row 公开切片验证 MS/MS 投影前向：

```bash
pip install "scipkit[infer]"
scip download glm-5.3-flash/msms/msms-massspecgym --local-dir ./checkpoints
hf download internlm/Sage-SciPerception --include "encoders/msms/msms-massspecgym/*" --local-dir ./checkpoints
hf download internlm/Sage-SciPerception-Training --repo-type dataset \
  --include "samples/msms/msms-massspecgym/*" --local-dir ./training-samples

python examples/msms_massspecgym/infer_msms_massspecgym.py \
  --sample-features ./training-samples/samples/msms/msms-massspecgym/features \
  --row 0 \
  --projector-dir ./checkpoints/projectors/glm-5.3-flash/msms/msms-massspecgym \
  --dry-run

scip eval score --task msms-massspecgym \
  --references /path/to/test_references.jsonl \
  --responses /path/to/responses.jsonl --out-dir /path/to/score
```
