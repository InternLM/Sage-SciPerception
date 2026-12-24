---
title: video/video-livecell（活细胞显微延时视频（LIVECell））
linkTitle: video/video-livecell
description: glm-5.3-flash/video/video-livecell checkpoint 接口规格与评测参数。
weight: 280
---

本页列出 `glm-5.3-flash/video/video-livecell` 的技术接口与评测参数；模态背景与数据说明请查看[模态总览](/modalities/biology/microscopy/)。

| 参数 | 值 |
|---|---|
| 任务 ID | `glm-5.3-flash/video/video-livecell` |
| 底座修订 | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| 冻结编码器 | `facebook/vjepa2-vitl-fpc64-256` |
| 投影结构 | `atom`（`feature_dim=1024`、`hidden_dim=1024`、`max_atoms=40`、`side_dim=8`、`output_dim=4096`） |
| EvalKit 数据集 | [`video-livecell`](/docs/guides/evaluation/#datasets)（`livecell-timelapse-v1`，1,008 unseen-well 8-frame clips，纯标准库 CPU 计分） |
| 发布成绩 | 宏平均 F1 **100.00%** · 准确率 **100.00%**（第 500 步；较文本基线 `8.25%` 提升 +91.75 pp） |
| 权重 | [Projector（`internlm/Sage-SciPerception`）](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/video/video-livecell) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/video/video-livecell/config.json) |
| 训练样例 | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/video/video-livecell)（`samples/video/video-livecell`，config `video-livecell`） |

## 下载与评测

```bash
pip install "scipkit[infer]"
scip download glm-5.3-flash/video/video-livecell --local-dir ./checkpoints
scip eval score --task video-livecell \
  --references /path/to/test_references.jsonl \
  --responses /path/to/responses.jsonl --out-dir /path/to/score
```
