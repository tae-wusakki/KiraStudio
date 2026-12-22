# KiraStudio Agent Operational Guide (`AGENTS.md`)

本手册面向在本仓库内协作的 AI Coding Agent 与自动化工具链。

## 1. 环境与隔离红线
- 仅在 `KiraStudio` 仓库与目标 `packs/<pack_name>/` 内读写，严禁把私有版权素材（Live2D 模型、官方贴纸、角色干声）、模型权重（`.onnx`/`.ckpt`/`.pth`）或个人绝对路径提交进 Git。
- 安装 Python 依赖时使用 `--upgrade-strategy only-if-needed`，不要随意升级宿主环境已钉死的基础科学计算包（如 `numpy`、`Pillow`、`protobuf`）。
- 零积分默认原则：测试、预览与 CI 一律优先使用 `--provider mock`；仅在用户明确要求时调用本地 `gpt_sovits` 或外部云端 API。

## 2. 标准作业流程
1. **先只读体检**：开工前执行 `python -m dubbing_pipeline.cli doctor --json --pack packs/demo_sample`，根据实际环境状态制定方案。
2. **先快验后全量**：修改渲染/音频/API 逻辑后，先用单句或 `pytest tests/test_<target>.py` 快速验证，再跑全量 `pytest -v`。
3. **写入 ≠ 成功（强制读回断言）**：生成 WAV、`manifest.json`、FCPXML 或调用外部软件 API 后，必须读回实际文件大小、时长、非静音能量或轨道数量，失败时返回非零退出码。
4. **推送前核对 CI 依赖清单**：每次新增或修改代码与测试（含 `importlib` 动态加载的脚本）后、执行 `git push` 前，必须逐一核对引入的所有第三方 Python 包是否已在 `pyproject.toml`（且被 `.github/workflows/ci.yml` 安装的 extras 覆盖）中显式声明，避免本地预装环境掩盖干净 CI 环境中的 `ModuleNotFoundError`；同时核对所有被 `pytest` 通过 `node` 导入的 `.mjs`/`.js` 脚本，严禁在顶层静态 `import` 未在 CI 安装的 npm 包（如 `playwright-core`、`typescript`），需要时须按需动态 `await import(...)` 并用无 `node_modules` 隔离目录回归验证。
5. **收尾清理**：临时启动的 `uvicorn` 或本地 `api_v2.py` 服务在验收完毕后必须关闭，读回确认端口释放与显存回收。

## 3. Agent-Native 接口
- **CLI 体检**：`python -m dubbing_pipeline.cli doctor --json --pack packs/demo_sample`
- **MCP Server**：`python -m dubbing_pipeline.mcp_server`（stdio JSON-RPC 2.0，暴露 `list_pack_assets`、`validate_script`、`synth_line`、`render_preview`、`export_resolve`）
- **导演技能**：见 `skills/kirastudio-director/SKILL.md`
