# rna/ncrna（BEACON ncRNA）

> glm-5.3-flash/rna/ncrna checkpoint 接口规格与评测参数。

---

LLMS 索引： [llms.txt](/Sage-SciPerception/zh/llms.txt)

---

本页列出 `glm-5.3-flash/rna/ncrna` 的技术接口与评测参数；模态背景、常见数据与演示请查看[RNA 模态](/modalities/biology/rna/)。

| 参数 | 值 |
|---|---|
| 任务 ID | `glm-5.3-flash/rna/ncrna` |
| 底座修订 | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| 投影结构 | `atom`（`feature_dim=640`、`hidden_dim=1024`、`index_dim=32`、`max_atoms=1024`、`side_dim=13`、`side_hidden_dim=128`、`output_dim=4096`） |
| 输入通道 | 逐核苷酸 640 维 RNA-FM 状态 + 每对象广播的 13 维 `side`；`atom_numbering=false` |
| EvalKit 数据集 | [`beacon-ncrna`](/docs/guides/evaluation/#datasets)（`beacon-rna-bioinstructions-v1`） |
| 发布得分 | 准确率 **97.35%**（step 200） |
| 权重与配置 | [Hugging Face 文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/rna/ncrna) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/rna/ncrna/config.json) |
