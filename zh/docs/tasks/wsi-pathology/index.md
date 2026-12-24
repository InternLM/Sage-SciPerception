# wsi/wsi-pathology（全切片组织病理（PatchCamelyon））

> glm-5.3-flash/wsi/wsi-pathology checkpoint 接口规格与评测参数。

---

LLMS 索引： [llms.txt](/Sage-SciPerception/zh/llms.txt)

---

本页列出 `glm-5.3-flash/wsi/wsi-pathology` 的技术接口与评测参数；模态背景与数据说明请查看[模态总览](/modalities/biology/microscopy/)。

| 参数 | 值 |
|---|---|
| 任务 ID | `glm-5.3-flash/wsi/wsi-pathology` |
| 底座修订 | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| 冻结编码器 | `owkin/phikon` |
| 投影结构 | `atom`（`feature_dim=768`、`hidden_dim=1024`、`max_atoms=22`、`side_dim=2`、`output_dim=4096`） |
| EvalKit 数据集 | [`wsi-pathology`](/docs/guides/evaluation/#datasets)（`pcam-camelyon16-v1`，2,048 WSI-disjoint patches across 129 slides，纯标准库 CPU 计分） |
| 发布成绩 | 宏平均 F1 **90.77%** · 准确率 **90.82%**（第 1200 步；较文本基线 `54.61%` 提升 +36.16 pp） |
| 权重 | [Projector（`internlm/Sage-SciPerception`）](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/wsi/wsi-pathology) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/wsi/wsi-pathology/config.json) |
| 训练样例 | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/wsi/wsi-pathology)（`samples/wsi/wsi-pathology`，config `wsi-pathology`） |

## 下载与评测

```bash
pip install "scipkit[infer]"
scip download glm-5.3-flash/wsi/wsi-pathology --local-dir ./checkpoints
scip eval score --task wsi-pathology \
  --references /path/to/test_references.jsonl \
  --responses /path/to/responses.jsonl --out-dir /path/to/score
```
