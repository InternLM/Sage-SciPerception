# 文档

> 加载 projector、查阅每个已发布任务，并找到推理、训练、评测指南与参考手册。

---

LLMS 索引： [llms.txt](/Sage-SciPerception/zh/llms.txt)

---

书生·元征（Sage Sci Perception）将科学编码器状态、谱图片段与科学读出映射到语言模型的输入嵌入。每个已发布的 projector 对应一个任务。

| 我想… | 阅读 |
|---|---|
| 确认 projector 能在本机加载 | [快速开始](/docs/start/) |
| 查看已发布的任务与得分 | [任务](/docs/tasks/) |
| 通过 vLLM 生成答案 | [通过 vLLM 推理](/docs/guides/inference/) |
| 训练投影模块 | [训练投影模块](/docs/guides/training/) |
| 为已保存的预测评分 | [评测](/docs/guides/evaluation/) |
| 了解各部分如何衔接 | [整体框架](/docs/framework/) |
| 查阅 `config.json`、接口、命令行与许可 | [参考手册](/docs/reference/) |
| 下载权重和配置 | [Hugging Face](https://huggingface.co/internlm/Sage-SciPerception) |

---

本节页面：

- [快速开始](/Sage-SciPerception/zh/docs/start/): 下载任务专用 projector，并在 CPU 上检查加载。
- [任务](/Sage-SciPerception/zh/docs/tasks/): 已发布 projector 的指标、得分与 checkpoint 文件。
- [指南](/Sage-SciPerception/zh/docs/guides/): 通过 vLLM 推理、训练投影模块，以及为已保存的预测评分。
- [整体框架](/Sage-SciPerception/zh/docs/framework/): 任务专用投影模块如何把科学表示接入语言模型。
- [参考手册](/Sage-SciPerception/zh/docs/reference/): 配置格式说明、Python 下载与加载接口、评测命令行、许可证与引用信息。
