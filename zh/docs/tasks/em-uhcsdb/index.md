# em/em-uhcsdb（材料扫描电镜微观组织（UHCSDB））

> glm-5.3-flash/em/em-uhcsdb checkpoint 接口规格与评测参数。

---

LLMS 索引： [llms.txt](/Sage-SciPerception/zh/llms.txt)

---

本页列出 `glm-5.3-flash/em/em-uhcsdb` 的技术接口与评测参数；模态背景与数据说明请查看[模态总览](/modalities/materials/xrd/)。

| 参数 | 值 |
|---|---|
| 任务 ID | `glm-5.3-flash/em/em-uhcsdb` |
| 底座修订 | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| 冻结编码器 | `facebook/dinov2-base` |
| 投影结构 | `atom`（`feature_dim=768`、`hidden_dim=1024`、`max_atoms=48`、`side_dim=7`、`output_dim=4096`） |
| EvalKit 数据集 | [`em-uhcsdb`](/docs/guides/evaluation/#datasets)（`uhcsdb-microconstituent-v1`，231 specimen-disjoint SEM micrographs，纯标准库 CPU 计分） |
| 发布成绩 | 宏平均 F1 **61.38%** · 准确率 **81.39%**（第 897 步；较文本基线 `7.02%` 提升 +54.36 pp） |
| 权重 | [Projector（`internlm/Sage-SciPerception`）](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/em/em-uhcsdb) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/em/em-uhcsdb/config.json) |
| 训练样例 | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/em/em-uhcsdb)（`samples/em/em-uhcsdb`，config `em-uhcsdb`） |

## 下载与评测

```bash
pip install "scipkit[infer]"
scip download glm-5.3-flash/em/em-uhcsdb --local-dir ./checkpoints
scip eval score --task em-uhcsdb \
  --references /path/to/test_references.jsonl \
  --responses /path/to/responses.jsonl --out-dir /path/to/score
```
