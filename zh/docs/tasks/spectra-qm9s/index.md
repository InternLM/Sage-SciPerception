# spectra/qm9s（QM9S）

> glm-5.3-flash/spectra/qm9s checkpoint 接口规格与评测参数。

---

LLMS 索引： [llms.txt](/Sage-SciPerception/zh/llms.txt)

---

本页列出 `glm-5.3-flash/spectra/qm9s` 的技术接口与评测参数；模态背景、常见数据与演示请查看[光谱模态](/modalities/chemistry/spectra/)。

| 参数 | 值 |
|---|---|
| 任务 ID | `glm-5.3-flash/spectra/qm9s` |
| 底座修订 | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| 投影结构 | `atom`（`feature_dim=50`、`hidden_dim=1024`、`index_dim=32`、`max_atoms=384`、`discrete_dim=16`、`discrete_sizes=[3]`、`output_dim=4096`） |
| 输入通道 | `nodes.npy` `[347, 50]`（`log10(x + 1)` 片段）+ `discrete` `[347, 1]`（0/1/2）；`atom_numbering=true` |
| EvalKit 数据集 | [`qm9s-allspectra`](/docs/guides/evaluation/#datasets)（`diffspectra-compute-metrics-v1`） |
| 发布得分 | Acc@1 **49.75%**（step 8037） |
| 权重与配置 | [Hugging Face 文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/spectra/qm9s) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/spectra/qm9s/config.json) |
