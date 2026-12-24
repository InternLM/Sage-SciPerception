# neuro/neuro-fmri（静息态功能磁共振连接组（ABIDE-I fMRI））

> glm-5.3-flash/neuro/neuro-fmri checkpoint 接口规格与评测参数。

---

LLMS 索引： [llms.txt](/Sage-SciPerception/zh/llms.txt)

---

本页列出 `glm-5.3-flash/neuro/neuro-fmri` 的技术接口与评测参数；模态背景与数据说明请查看[模态总览](/modalities/medicine/eeg/)。

| 参数 | 值 |
|---|---|
| 任务 ID | `glm-5.3-flash/neuro/neuro-fmri` |
| 底座修订 | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| 冻结编码器 | `BrainLM-111M` |
| 投影结构 | `atom`（`feature_dim=768`、`hidden_dim=1024`、`max_atoms=66`、`side_dim=2`、`output_dim=4096`） |
| EvalKit 数据集 | [`neuro-fmri`](/docs/guides/evaluation/#datasets)（`abide-pcp-cc400-v1`，307 subject-disjoint subjects across 20 sites，纯标准库 CPU 计分） |
| 发布成绩 | 宏平均 F1 **55.94%** · 准确率 **57.98%**（第 592 步；较文本基线 `45.47%` 提升 +10.47 pp） |
| 权重 | [Projector（`internlm/Sage-SciPerception`）](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/neuro/neuro-fmri) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/neuro/neuro-fmri/config.json) |
| 训练样例 | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/neuro/neuro-fmri)（`samples/neuro/neuro-fmri`，config `neuro-fmri`） |

## 下载与评测

```bash
pip install "scipkit[infer]"
scip download glm-5.3-flash/neuro/neuro-fmri --local-dir ./checkpoints
scip eval score --task neuro-fmri \
  --references /path/to/test_references.jsonl \
  --responses /path/to/responses.jsonl --out-dir /path/to/score
```
