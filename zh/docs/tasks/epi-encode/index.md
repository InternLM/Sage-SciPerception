# epi/epi-encode（表观基因组染色质轨迹（ENCODE K562））

> glm-5.3-flash/epi/epi-encode checkpoint 接口规格与评测参数。

---

LLMS 索引： [llms.txt](/Sage-SciPerception/zh/llms.txt)

---

本页列出 `glm-5.3-flash/epi/epi-encode` 的技术接口与评测参数；模态背景与数据说明请查看[模态总览](/modalities/biology/dna/)。

| 参数 | 值 |
|---|---|
| 任务 ID | `glm-5.3-flash/epi/epi-encode` |
| 底座修订 | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| 冻结编码器 | `EleutherAI/enformer-official-rough` |
| 投影结构 | `atom`（`feature_dim=3072`、`hidden_dim=1024`、`max_atoms=65`、`side_dim=5`、`output_dim=4096`） |
| EvalKit 数据集 | [`epi-encode`](/docs/guides/evaluation/#datasets)（`encode-k562-chromatin-v1`，1,936 chr8/chr9 chromosome-disjoint 1-kb loci，纯标准库 CPU 计分） |
| 发布成绩 | 宏平均 F1 **62.63%** · 准确率 **62.76%**（第 564 步；较文本基线 `23.16%` 提升 +39.48 pp） |
| 权重 | [Projector（`internlm/Sage-SciPerception`）](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/epi/epi-encode) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/epi/epi-encode/config.json) |
| 训练样例 | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/epi/epi-encode)（`samples/epi/epi-encode`，config `epi-encode`） |

## 下载与评测

```bash
pip install "scipkit[infer]"
scip download glm-5.3-flash/epi/epi-encode --local-dir ./checkpoints
scip eval score --task epi-encode \
  --references /path/to/test_references.jsonl \
  --responses /path/to/responses.jsonl --out-dir /path/to/score
```
