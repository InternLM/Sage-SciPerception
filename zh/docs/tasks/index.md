# 任务

> 已发布 projector 的指标、得分与 checkpoint 文件。

---

LLMS 索引： [llms.txt](/Sage-SciPerception/zh/llms.txt)

---

得分来自各任务选定 checkpoint 的生成答案。每个 checkpoint 对应各自任务和科学输入表示。如果想按学科了解各模态的科学背景、常见数据集与效果展示，请访问[模态总览](/modalities/)；本页汇总各 checkpoint 的技术接口与评测参数。

| 基准 / 任务 | 指标 ↑ | 得分 | 权重 | EvalKit |
|---|---|---:|---|---|
| [JARVIS-DFT](/docs/tasks/cif-jarvis/)<br>形成能预测 | MAD/MAE | **15.03** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/cif/jarvis) | [`llm4mat-jarvis`](/docs/guides/evaluation/#datasets) |
| [MPBind](/docs/tasks/protein-seq-mpbind/)<br>PPI 界面位点 | 逐蛋白 F1（%） | **61.12** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/protein-seq/mpbind) | [`mpbind-ba1`](/docs/guides/evaluation/#datasets) |
| [QM9S](/docs/tasks/spectra-qm9s/)<br>分子结构识别 | Acc@1（%） | **49.75** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/spectra/qm9s) | [`qm9s-allspectra`](/docs/guides/evaluation/#datasets) |
| [SciTS PHU01](/docs/tasks/ecg-phu01/)<br>心电分类 | 宏平均 F1（%） | **71.53** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/ecg/phu01) | [`scits-phu01`](/docs/guides/evaluation/#datasets) |
| [GUE splice](/docs/tasks/dna-splice/)<br>剪接位点分类 | MCC（%） | **87.87** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/dna/splice) | [`gue-splice`](/docs/guides/evaluation/#datasets) |
| [SciTS NEU06](/docs/tasks/eeg-neu06/)<br>睡眠分期 | 宏平均 F1（%） | **72.01** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/eeg/neu06) | [`scits-neu06`](/docs/guides/evaluation/#datasets) |
| [BEACON ncRNA](/docs/tasks/rna-ncrna/)<br>RNA 家族分类 | 准确率（%） | **97.35** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/rna/ncrna) | [`beacon-ncrna`](/docs/guides/evaluation/#datasets) |
| [SimXRD OL](/docs/tasks/xrd-simxrd/)<br>晶系分类 | 准确率（%） | **63.60** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/xrd/simxrd) | [`simxrd-ol`](/docs/guides/evaluation/#datasets) |
| [ATOM3D PSR](/docs/tasks/protein-struct-psr/)<br>蛋白质结构排序 | Spearman（%） | **35.36** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/protein-struct/psr) | [`atom3d-psr`](/docs/guides/evaluation/#datasets) |
| [hPancreas](/docs/tasks/sc-rna-hpancreas/)<br>单细胞注释 | 宏平均 F1（%） | **79.73** | [文件](https://huggingface.co/yuhangzang/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/sc-rna/hpancreas) | [`hpancreas`](/docs/guides/evaluation/#datasets) |

> [!IMPORTANT] 不同任务的指标不能直接比较
> **MAD/MAE 是越高越好的比值。** MPBind 使用 assembly-1 重建评测集及逐蛋白平均 F1；PSR 使用平均 Spearman；因 `internlm` 组织仓 LFS 配额尚在恢复中，`sc-rna/hpancreas` 与 B0 编码器暂托管于 [`yuhangzang/Sage-SciPerception`](https://huggingface.co/yuhangzang/Sage-SciPerception)。表中成绩来自分别训练的任务模块。

每个任务页列出科学编码器、所需科学输入与训练步数。已发布组件见 [HF 模型卡](https://huggingface.co/internlm/Sage-SciPerception/blob/main/README_zh.md#已发布权重)及各权重配置。

---

本节页面：

- [cif/jarvis（JARVIS-DFT）](/Sage-SciPerception/zh/docs/tasks/cif-jarvis/): glm-5.3-flash/cif/jarvis checkpoint 接口规格与评测参数。
- [protein-seq/mpbind（MPBind）](/Sage-SciPerception/zh/docs/tasks/protein-seq-mpbind/): glm-5.3-flash/protein-seq/mpbind checkpoint 接口规格与评测参数。
- [spectra/qm9s（QM9S）](/Sage-SciPerception/zh/docs/tasks/spectra-qm9s/): glm-5.3-flash/spectra/qm9s checkpoint 接口规格与评测参数。
- [ecg/phu01（SciTS PHU01）](/Sage-SciPerception/zh/docs/tasks/ecg-phu01/): glm-5.3-flash/ecg/phu01 checkpoint 接口规格与评测参数。
- [dna/splice（GUE splice）](/Sage-SciPerception/zh/docs/tasks/dna-splice/): glm-5.3-flash/dna/splice checkpoint 接口规格与评测参数。
- [eeg/neu06（SciTS NEU06）](/Sage-SciPerception/zh/docs/tasks/eeg-neu06/): glm-5.3-flash/eeg/neu06 checkpoint 接口规格与评测参数。
- [rna/ncrna（BEACON ncRNA）](/Sage-SciPerception/zh/docs/tasks/rna-ncrna/): glm-5.3-flash/rna/ncrna checkpoint 接口规格与评测参数。
- [xrd/simxrd（SimXRD OL）](/Sage-SciPerception/zh/docs/tasks/xrd-simxrd/): glm-5.3-flash/xrd/simxrd checkpoint 接口规格与评测参数。
- [protein-struct/psr（ATOM3D PSR）](/Sage-SciPerception/zh/docs/tasks/protein-struct-psr/): glm-5.3-flash/protein-struct/psr checkpoint 接口规格与评测参数。
- [sc-rna/hpancreas（hPancreas 单细胞注释）](/Sage-SciPerception/zh/docs/tasks/sc-rna-hpancreas/): glm-5.3-flash/sc-rna/hpancreas checkpoint 接口规格与评测参数。
