# Sage-SciPerception v0.2.0

> scipkit 统一打包与 PyPI Trusted Publishing 初始发布（PyPI 已标为 Yank，请升级至 v0.2.1）。

---

LLMS 索引： [llms.txt](/Sage-SciPerception/zh/llms.txt)

---

**v0\.2\.0 · 2026-12-01**
- [查看版本](https://github.com/InternLM/Sage-SciPerception/releases/tag/v0.2.0)
- [源码 · tar\.gz](https://github.com/InternLM/Sage-SciPerception/archive/refs/tags/v0.2.0.tar.gz)
- [源码 · zip](https://github.com/InternLM/Sage-SciPerception/archive/refs/tags/v0.2.0.zip)
- [InternLM\/Sage\-SciPerception](https://github.com/InternLM/Sage-SciPerception)

`v0.2.0` 首次上线了统一打包的 `scipkit`（`scip` 命令行入口）、底座无关的 `ProjectorSession`、全九模态客户端 [`examples/vllm_projector.py`](https://github.com/InternLM/Sage-SciPerception/blob/v0.2.0/examples/vllm_projector.py)、贡献指南及 GitHub Actions OIDC PyPI 自动发布流水线。

> **已被 [`v0.2.1`](/release/0.2.1/) 替代**：`scipkit 0.2.0` 在未安装 `[infer]`（`torch`）的基础环境下启动 `scip` 会触发顶层 `safetensors.torch` 导入报错，该版本已在 PyPI 标记为 Yank。请直接使用 [`v0.2.1`](/release/0.2.1/)（`pip install scipkit`）。
