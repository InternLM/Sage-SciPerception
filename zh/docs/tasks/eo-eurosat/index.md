# eo/eo-eurosat（卫星多光谱遥感（EuroSAT 13 波段））

> glm-5.3-flash/eo/eo-eurosat checkpoint 接口规格与评测参数。

---

LLMS 索引： [llms.txt](/Sage-SciPerception/zh/llms.txt)

---

本页列出 `glm-5.3-flash/eo/eo-eurosat` 的技术接口与评测参数；模态背景与数据说明请查看[模态总览](/modalities/earth/weather/)。

| 参数 | 值 |
|---|---|
| 任务 ID | `glm-5.3-flash/eo/eo-eurosat` |
| 底座修订 | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| 冻结编码器 | `Clay-v1.5-Large` |
| 投影结构 | `atom`（`feature_dim=1024`、`hidden_dim=1024`、`max_atoms=65`、`side_dim=10`、`output_dim=4096`） |
| EvalKit 数据集 | [`eo-eurosat`](/docs/guides/evaluation/#datasets)（`eurosat-ms-spatial-v1`，5,400 longitude-disjoint Sentinel-2 tiles，纯标准库 CPU 计分） |
| 发布成绩 | 宏平均 F1 **94.69%** · 准确率 **96.41%**（第 854 步；超越文本基线 `26.16%` 与 Gate 1 `94.41%`） |
| 权重 | [Projector（`internlm/Sage-SciPerception`）](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/eo/eo-eurosat) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/eo/eo-eurosat/config.json) |
| 训练样例 | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/eo/eo-eurosat)（`samples/eo/eo-eurosat`，config `eo-eurosat`） |

## 下载与评测

```bash
pip install "scipkit[infer]"
scip download glm-5.3-flash/eo/eo-eurosat --local-dir ./checkpoints
scip eval score --task eo-eurosat \
  --references /path/to/test_references.jsonl \
  --responses /path/to/responses.jsonl --out-dir /path/to/score
```
