# Sage-SciPerception v0.2.1

> PyPI 统一包 scipkit 正式发布、通用底座 ProjectorSession、全九模态客户端与社区扩展接口。

---

LLMS 索引： [llms.txt](/Sage-SciPerception/zh/llms.txt)

---

**v0\.2\.1 · 2026-12-01**
- [查看版本](https://github.com/InternLM/Sage-SciPerception/releases/tag/v0.2.1)
- [源码 · tar\.gz](https://github.com/InternLM/Sage-SciPerception/archive/refs/tags/v0.2.1.tar.gz)
- [源码 · zip](https://github.com/InternLM/Sage-SciPerception/archive/refs/tags/v0.2.1.zip)
- [InternLM\/Sage\-SciPerception](https://github.com/InternLM/Sage-SciPerception)

`v0.2.1` 是 **`scipkit`** 在 PyPI 上的首个推荐正式版本（支持直接 `pip install scipkit` 或 `pip install "scipkit[infer]"`），将 `evalkit`、`trainkit`、`load_projector`、`modeling_projector` 与统一命令行 `scip`（`eval`、`train`、`list`、`doctor`、`download`）整合为单一发行包，并修复了未安装 `torch` 时基础环境运行 `scip` 的延迟导入问题。

## 发布内容

- **PyPI 发行包（`scipkit 0.2.1`）与 OIDC 自动发布**：通过 [`.github/workflows/release.yml`](https://github.com/InternLM/Sage-SciPerception/blob/v0.2.1/.github/workflows/release.yml) 在发版时执行无 `torch` 基础包校验、全量 wheel 回归测试与 OIDC Trusted Publishing 自动上传。
- **底座无关的 `ProjectorSession`**：泛化 `evalkit.glm_prompt_embeds.GlmProjectorSession`（别名 `scipkit.ProjectorSession`），支持自定义 `embed_key`、单文件 `model.safetensors`、可选 `template_kwargs` 覆盖及无 `eos_token_id` 配置。
- **EvalKit CLI 与全 9 模态评测协议**：新增 `scip eval list [--json]`、`scip eval doctor [--json]`、`scip eval score --format markdown`，完整覆盖 9 项基准评测数据集与 `TrainKit` 配方。
- **全模态客户端与社区贡献脚手架**：新增统一客户端 [`examples/vllm_projector.py`](https://github.com/InternLM/Sage-SciPerception/blob/v0.2.1/examples/vllm_projector.py)、贡献指南 [`CONTRIBUTING.md`](https://github.com/InternLM/Sage-SciPerception/blob/v0.2.1/CONTRIBUTING.md)、最小示例单测 [`tests/test_contributor_fixtures.py`](https://github.com/InternLM/Sage-SciPerception/blob/v0.2.1/tests/test_contributor_fixtures.py) 与官网[支持模态总览](/modalities/)。
