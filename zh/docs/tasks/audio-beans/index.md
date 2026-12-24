# audio/audio-beans（生物声学二维谱图（BEANS ENAbirds））

> glm-5.3-flash/audio/audio-beans checkpoint 接口规格与评测参数。

---

LLMS 索引： [llms.txt](/Sage-SciPerception/zh/llms.txt)

---

本页列出 `glm-5.3-flash/audio/audio-beans` 的技术接口与评测参数；模态背景与数据说明请查看[模态总览](/modalities/biology/bioacoustics/)。

| 参数 | 值 |
|---|---|
| 任务 ID | `glm-5.3-flash/audio/audio-beans` |
| 底座修订 | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| 冻结编码器 | `MIT/ast-finetuned-audioset-10-10-0.4593` |
| 投影结构 | `atom`（`feature_dim=768`、`hidden_dim=1024`、`max_atoms=65`、`side_dim=33`、`output_dim=4096`） |
| EvalKit 数据集 | [`audio-beans`](/docs/guides/evaluation/#datasets)（`beans-enabirds-v1`，2,250 recording-disjoint 2s windows，纯标准库 CPU 计分） |
| 发布成绩 | 宏平均 F1 **33.54%** · Micro-F1 **62.68%** · Sample-F1 **66.39%**（第 980 步；Micro/Sample/EM 超越 Gate 1） |
| 权重 | [Projector（`internlm/Sage-SciPerception`）](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/audio/audio-beans) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/audio/audio-beans/config.json) |
| 训练样例 | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/audio/audio-beans)（`samples/audio/audio-beans`，config `audio-beans`） |

## 下载与评测

```bash
pip install "scipkit[infer]"
scip download glm-5.3-flash/audio/audio-beans --local-dir ./checkpoints
scip eval score --task audio-beans \
  --references /path/to/test_references.jsonl \
  --responses /path/to/responses.jsonl --out-dir /path/to/score
```
