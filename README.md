# KiraStudio

**English | [English](README_EN.md) · 简体中文**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![FastAPI](https://img.shields.io/badge/FastAPI-Web%20Console-009688?logo=fastapi&logoColor=white)](src/dubbing_pipeline/web/app.py)
[![Remotion 4](https://img.shields.io/badge/Remotion-9%3A16%20Stage-0B84F3)](stage-renderer/package.json)
[![DaVinci Resolve 19](https://img.shields.io/badge/DaVinci%20Resolve-19%20API-FF5722)](stage-renderer/scripts/import_to_resolve.py)
[![CI](https://img.shields.io/badge/CI-pytest-2EA44F?logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

泛二次元竖屏漫才 / 角色对话自动化制作流水线：**YAML 剧本 → 动态多底模 TTS → 30fps 口型包络与分词断句 → Live2D / PNG 分屏舞台 → DaVinci Resolve 19 一键铺轨**。所有角色资产、参考干声、贴纸与背景均通过可插拔的 `packs/<pack_name>/` 目录加载，引擎本体零版权依赖、零强制云端积分消耗。

<table>
  <tr>
    <td width="72%" valign="top">
      <img src="docs/web_console_preview.png" alt="KiraStudio Web Console Preview" />
      <p align="center"><sub>轻量可视化 Web 控制台（零构建单页，支持在线编辑 YAML、单句试听与全集合成）</sub></p>
    </td>
    <td width="28%" valign="top">
      <img src="docs/stage_demo.gif" alt="KiraStudio 9:16 Stage Demo" />
      <p align="center"><sub>9:16 双区舞台预览（零版权示例包）</sub></p>
    </td>
  </tr>
</table>

---

## 架构总览

```mermaid
flowchart LR
    A["YAML 剧本<br/>(支持 lang: zh / ja / auto)"] --> B["PipelineRunner<br/>(解析 + 内容寻址缓存)"]
    P["packs/&lt;pack_name&gt;/<br/>characters + voice_refs + assets"] --> B
    B --> C["TTS Provider<br/>(mock / gpt_sovits / fish_audio)"]
    C -->|"按角色动态热切 v2 / v2Pro"| D["本地 GPT-SoVITS api_v2.py"]
    C --> E["音频缓存 + manifest.json<br/>(30fps 口型包络 + 字幕分块)"]
    E --> F["Remotion 9:16 分屏舞台<br/>(Live2D Alpha / PNG 差分)"]
    E --> G["edit_bundle + FCPXML<br/>(DaVinci Resolve 19 API 1:1 铺轨)"]
    E --> H["BGM 智能闪避 (Ducking)<br/>(envelope / ffmpeg 侧链压限)"]
```

深度工程解法与演进蓝图见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

---

## 核心特性

- **可插拔 `packs/` 规范**：一套代码通用于任意二次元 IP / VTuber / OC；内置零版权 `packs/demo_sample/`（含 3 套示例剧本：`demo_manzai.yaml`、`demo_bilingual_zh_ja.yaml`、`demo_png_sprites.yaml`）。
- **双立绘渲染模式**：同时支持 **Live2D（Cubism 2 30fps 带 Alpha 透明通道）** 与 **静态透明 PNG 差分立绘（`closed` / `mid` / `open`）**。
- **动态多底模与中日语混排**：`GPTSoVITSProvider` 按角色 `model_profile`（`v2` / `v2Pro` / `v2ProPlus`）按需调用 `/set_gpt_weights` 与 `/set_sovits_weights`，并支持单句 `lang: zh | ja | auto`（缺省自动按假名占比判定）。
- **轻量 Web 控制台**：基于 FastAPI + 零构建单页前端，支持在线改台词、调语种与停顿、单句内嵌 `<audio>` 试听及一键运行全集。
- **BGM 智能闪避（Ducking）**：提供纯 NumPy 包络衰减与 FFmpeg 侧链压限双后端，角色开口自动压低背景音乐、停顿平滑恢复。
- **Agent-Native 差异化支持**：内置 `AGENTS.md`、[`skills/kirastudio-director/SKILL.md`](skills/kirastudio-director/SKILL.md)、结构化 `doctor --json` 环境体检及纯标准库本地 MCP Server（`src/dubbing_pipeline/mcp_server.py`）。

---

## 快速开始

### 1. 安装依赖

```bash
pip install -e ".[dev,subtitles,web]"
```

### 2. 环境体检（Agent / 人工通用）

```bash
python -m dubbing_pipeline.cli doctor --json --pack packs/demo_sample
```

### 3. 启动轻量 Web 控制台

```bash
python -m dubbing_pipeline.web --pack packs/demo_sample --host 127.0.0.1 --port 8000
```

### 4. CLI 校验与运行

```bash
kirastudio parse packs/demo_sample/scripts/demo_manzai.yaml
kirastudio run packs/demo_sample/scripts/demo_bilingual_zh_ja.yaml \
  --pack packs/demo_sample \
  --provider mock
```

### 5. 运行全量测试

```bash
pytest -v
```

---

## Agent / MCP 接入示例

在支持 stdio MCP 的客户端（如 Claude Desktop / Cursor / Antigravity）中添加：

```json
{
  "mcpServers": {
    "kirastudio": {
      "command": "python",
      "args": ["-m", "dubbing_pipeline.mcp_server"],
      "env": {
        "PYTHONPATH": "src",
        "KIRA_PACK_DIR": "packs/demo_sample"
      }
    }
  }
}
```

暴露 5 个工具：`list_pack_assets`、`validate_script`、`synth_line`、`render_preview`、`export_resolve`。

---

## 许可证

源代码基于 [MIT License](LICENSE) 开源。仓库不包含任何第三方版权模型、贴纸、角色干声或大模型权重。
