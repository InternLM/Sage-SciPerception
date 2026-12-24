# med3d/med3d-ct（三维体积医学 CT（OrganMNIST3D））

> glm-5.3-flash/med3d/med3d-ct checkpoint 接口规格与评测参数。

---

LLMS 索引： [llms.txt](/Sage-SciPerception/zh/llms.txt)

---

本页列出 `glm-5.3-flash/med3d/med3d-ct` 的技术接口与评测参数；模态背景与数据说明请查看[模态总览](/modalities/medicine/eeg/)。

| 参数 | 值 |
|---|---|
| 任务 ID | `glm-5.3-flash/med3d/med3d-ct` |
| 底座修订 | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| 冻结编码器 | `GoodBaiBai88/M3D-CLIP` |
| 投影结构 | `atom`（`feature_dim=768`、`hidden_dim=1024`、`max_atoms=66`、`side_dim=11`、`output_dim=4096`） |
| EvalKit 数据集 | [`med3d-ct`](/docs/guides/evaluation/#datasets)（`medmnist3d-organ-v1`，610 frozen 3D CT volumes，纯标准库 CPU 计分） |
| 发布成绩 | 宏平均 F1 **90.05%** · 准确率 **89.34%**（第 1110 步；较文本基线 `9.19%` 提升 +80.86 pp） |
| 权重 | [Projector（`internlm/Sage-SciPerception`）](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/med3d/med3d-ct) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/med3d/med3d-ct/config.json) |
| 训练样例 | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/med3d/med3d-ct)（`samples/med3d/med3d-ct`，config `med3d-ct`） |

## 下载与评测

```bash
pip install "scipkit[infer]"
scip download glm-5.3-flash/med3d/med3d-ct --local-dir ./checkpoints
scip eval score --task med3d-ct \
  --references /path/to/test_references.jsonl \
  --responses /path/to/responses.jsonl --out-dir /path/to/score
```
