# xrd/simxrd（SimXRD OL）

> glm-5.3-flash/xrd/simxrd checkpoint 接口规格与评测参数。

---

LLMS 索引： [llms.txt](/Sage-SciPerception/zh/llms.txt)

---

本页列出 `glm-5.3-flash/xrd/simxrd` 的技术接口与评测参数；模态背景与常见数据请查看[X 射线衍射模态](/modalities/materials/xrd/)。

| 参数 | 值 |
|---|---|
| 任务 ID | `glm-5.3-flash/xrd/simxrd` |
| 底座修订 | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| 投影结构 | `atom`（`feature_dim=512`、`hidden_dim=1024`、`index_dim=32`、`max_atoms=110`、`output_dim=4096`） |
| 输入通道 | `[110, 512]` 卷积特征状态；`atom_numbering=false` |
| EvalKit 数据集 | [`simxrd-ol`](/docs/guides/evaluation/#datasets)（`simxrd-ol-crystal7-text-maxbin0.1deg-v1`） |
| 发布得分 | 准确率 **63.60%**（step 500） |
| 权重与配置 | [Hugging Face 文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/xrd/simxrd) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/xrd/simxrd/config.json) |
