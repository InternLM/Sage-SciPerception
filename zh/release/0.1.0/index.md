# Sage-SciPerception v0.1.0

> 首次公开发布源码与九个任务专用投影模块检查点。

---

LLMS 索引： [llms.txt](/Sage-SciPerception/zh/llms.txt)

---

**v0\.1\.0 · 2026-11-06**
- [查看版本](https://github.com/InternLM/Sage-SciPerception/releases/tag/v0.1.0)
- [源码 · tar\.gz](https://github.com/InternLM/Sage-SciPerception/archive/refs/tags/v0.1.0.tar.gz)
- [源码 · zip](https://github.com/InternLM/Sage-SciPerception/archive/refs/tags/v0.1.0.zip)
- [InternLM\/Sage\-SciPerception](https://github.com/InternLM/Sage-SciPerception)

首次公开发布将 Git 标签 `v0.1.0` 与 [Hugging Face 快照 `7c228fc03394027fed19bda1ff26388394b0031a`](https://huggingface.co/internlm/Sage-SciPerception/tree/7c228fc03394027fed19bda1ff26388394b0031a) 配对。通过标签获取对应源码，通过快照获取组件索引、配置和权重。

## 发布内容

- 九个面向 GLM-5.3-Flash 的任务专用投影模块。每个组件提供 `config.json` 和 `projector.safetensors`，[发布得分](/blog/introducing-sage-sciperception/#published-results)列出了各检查点的成绩。
- 投影模块实现与加载工具、使用 vLLM `prompt_embeds` 的 CIF 推理示例、双语项目文档与引用元数据。

Apache 2.0 许可证元数据、EvalKit 与 TrainKit 软件包在打标签后合入 `main`，详见[十一月里程碑](/release/2026-11-main/)。
