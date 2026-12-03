# 博客

> Sage-SciPerception 的项目公告与工程笔记。

---

LLMS 索引： [llms.txt](/Sage-SciPerception/zh/llms.txt)

---

了解 Sage-SciPerception 如何将科学表征接入 GLM-5.3-Flash，以及如何用公开工具部署、评测和训练九种投影模块。

---

本节页面：

- [九种模态共用一套投影模块训练流程](/Sage-SciPerception/zh/blog/nine-modality-projector-training/): TrainKit 如何衔接特征导出、XTuner 打包和可直接用于推理的检查点。
- [让九项科学基准评测可复现](/Sage-SciPerception/zh/blog/reproducible-scientific-evaluation/): 固定参考集、可恢复的预测日志，以及按数据集实现的 CPU 评分。
- [通过提示词嵌入接入科学输入](/Sage-SciPerception/zh/blog/prompt-embeds-serving-architecture/): 由客户端组装科学提示词，由 vLLM 提供主干模型推理服务。
- [Sage-SciPerception 项目介绍](/Sage-SciPerception/zh/blog/introducing-sage-sciperception/): 九个任务专用投影模块将科学数据接入冻结的语言模型。
