# dna/splice（GUE splice）

> glm-5.3-flash/dna/splice checkpoint 接口规格与评测参数。

---

LLMS 索引： [llms.txt](/Sage-SciPerception/zh/llms.txt)

---

本页列出 `glm-5.3-flash/dna/splice` 的技术接口与评测参数；模态背景与常见数据请查看[DNA 模态](/modalities/biology/dna/)。

| 参数 | 值 |
|---|---|
| 任务 ID | `glm-5.3-flash/dna/splice` |
| 底座修订 | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| 投影结构 | `atom`（`feature_dim=3`、`hidden_dim=256`、`index_dim=8`、`max_atoms=1`、`output_dim=4096`） |
| 输入通道 | `[1, 3]` 任务适配 DNABERT-2 校准概率读出；`atom_numbering=false` |
| EvalKit 数据集 | [`gue-splice`](/docs/guides/evaluation/#datasets)（`gue-splice-reconstructed-mcc-v1`） |
| 发布得分 | MCC **87.87%**（step 50） |
| 权重与配置 | [Hugging Face 文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/dna/splice) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/dna/splice/config.json) |
