# 2026 年 11 月 main 分支里程碑

> 记录 v0.1.0 之后的公开代码、测试和配套文档更新。

---

LLMS 索引： [llms.txt](/Sage-SciPerception/zh/llms.txt)

---

本里程碑记录 [v0.1.0](/release/0.1.0/) 之后公开 `main` 分支与配套网站文档的更新。各条目链接到对应的提交和拉取请求。

## 许可证与首批公开软件包

- 为仓库添加 Apache License 2.0 许可证。[提交 4b33078](https://github.com/InternLM/Sage-SciPerception/commit/4b3307860c9c4b6872dcaa4c27aa53a7a9c623f0)
- 公开 EvalKit，提供首个 SciTS NEU06 评测协议、CPU 评分及生成示例。[提交 834e2da](https://github.com/InternLM/Sage-SciPerception/commit/834e2daf31342ccd0fa3bf53191ca8e84bff1219)
- 公开 TrainKit，提供基于 XTuner 的 NEU06 投影模块训练配方。[提交 cd136ec](https://github.com/InternLM/Sage-SciPerception/commit/cd136ec7d9f3a1bfe2cacf19cfcdceb62faa4309)

## 测试与九种模态支持

- 添加 GitHub Actions CI 和根目录的投影模块 CPU 测试，之后扩充 CPU 测试的依赖覆盖并更新评测文档。[PR #1](https://github.com/InternLM/Sage-SciPerception/pull/1)、[PR #3](https://github.com/InternLM/Sage-SciPerception/pull/3)
- 将 TrainKit 及共享的投影模块和提示词代码扩展到九种 `atom` 模态。[PR #2](https://github.com/InternLM/Sage-SciPerception/pull/2)
- 在网站上更新九种模态的 TrainKit 配方和多对象提示词输入说明。[PR #4](https://github.com/InternLM/Sage-SciPerception/pull/4)
- 在 EvalKit 中加入全部九个数据集、变长提示词会话，并扩充 CI 覆盖。[PR #5](https://github.com/InternLM/Sage-SciPerception/pull/5)
- 更新仓库结果表，并在 `homepage` 分支同步网站的数据集和命令行文档。[PR #6](https://github.com/InternLM/Sage-SciPerception/pull/6)、[PR #7](https://github.com/InternLM/Sage-SciPerception/pull/7)
