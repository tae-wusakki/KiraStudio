# KiraStudio

**[简体中文](README.md) · English**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![FastAPI](https://img.shields.io/badge/FastAPI-Web%20Console-009688?logo=fastapi&logoColor=white)](src/dubbing_pipeline/web/app.py)
[![Remotion 4](https://img.shields.io/badge/Remotion-9%3A16%20Stage-0B84F3)](stage-renderer/package.json)
[![DaVinci Resolve 19](https://img.shields.io/badge/DaVinci%20Resolve-19%20API-FF5722)](stage-renderer/scripts/import_to_resolve.py)
[![CI](https://img.shields.io/badge/CI-pytest-2EA44F?logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Local-first automation pipeline for anime manzai & character dialogue shorts: **YAML Script → Dynamic Multi-Model TTS → 30fps Lip-Sync Envelope & Smart Subtitles → Live2D/PNG Split Stage → DaVinci Resolve 19 Automated Timeline**.

All IP-specific assets (characters, voice references, stickers, backgrounds) live inside pluggable `packs/<pack_name>/` directories. The core engine ships with zero copyrighted assets and zero mandatory cloud credits.

<table>
  <tr>
    <td width="72%" valign="top">
      <img src="docs/web_console_preview.png" alt="KiraStudio Web Console Preview" />
      <p align="center"><sub>Lightweight zero-build Web Console (live YAML editing, per-line audio audition, full episode run)</sub></p>
    </td>
    <td width="28%" valign="top">
      <img src="docs/stage_demo.gif" alt="KiraStudio 9:16 Stage Demo" />
      <p align="center"><sub>9:16 Split-Stage Preview (zero-copyright demo pack)</sub></p>
    </td>
  </tr>
</table>

---

## Architecture

```mermaid
flowchart LR
    A["YAML Script<br/>(lang: zh / ja / auto)"] --> B["PipelineRunner<br/>(Parse + Content-Addressed Cache)"]
    P["packs/&lt;pack_name&gt;/<br/>characters + voice_refs + assets"] --> B
    B --> C["TTS Provider<br/>(mock / gpt_sovits / fish_audio)"]
    C -->|"Hot-switch v2 / v2Pro per char"| D["Local GPT-SoVITS api_v2.py"]
    C --> E["Audio Cache + manifest.json<br/>(30fps Mouth Envelope + Subtitles)"]
    E --> F["Remotion 9:16 Stage<br/>(Live2D Alpha / PNG Sprites)"]
    E --> G["edit_bundle + FCPXML<br/>(DaVinci Resolve 19 API 1:1 Layout)"]
    E --> H["BGM Ducking<br/>(envelope / ffmpeg sidechain)"]
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for deep technical writeups and the future Director DSL roadmap.

---

## Key Features

- **Pluggable `packs/` Architecture**: Ships with a zero-copyright `packs/demo_sample/` pack featuring 3 example scripts (`demo_manzai.yaml`, `demo_bilingual_zh_ja.yaml`, `demo_png_sprites.yaml`).
- **Dual Character Modes**: Supports both **Cubism 2 Live2D (30fps Alpha)** and **static transparent PNG mouth sprites (`closed` / `mid` / `open`)**.
- **Dynamic GPT-SoVITS Model Switching & ZH/JA Auto-Routing**: Switches `v2` / `v2Pro` / `v2ProPlus` weights per character via `/set_gpt_weights` and `/set_sovits_weights`, and detects Japanese vs Chinese per line.
- **Zero-Build Web Console**: FastAPI backend + single-page HTML/JS editor with inline `<audio>` playback.
- **BGM Auto-Ducking**: Deterministic NumPy envelope ducking and optional FFmpeg sidechain compression.
- **Agent-Native**: Includes `AGENTS.md`, [`skills/kirastudio-director/SKILL.md`](skills/kirastudio-director/SKILL.md), `doctor --json` health check, and a pure-stdlib stdio MCP Server (`src/dubbing_pipeline/mcp_server.py`).

---

## Quick Start

```bash
pip install -e ".[dev,subtitles,web]"

# Structured environment check
python -m dubbing_pipeline.cli doctor --json --pack packs/demo_sample

# Start lightweight Web Console
python -m dubbing_pipeline.web --pack packs/demo_sample --host 127.0.0.1 --port 8000

# Run tests
pytest -v
```

---

## MCP Server Configuration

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

Tools exposed: `list_pack_assets`, `validate_script`, `synth_line`, `render_preview`, `export_resolve`.

---

## License

MIT License — see [LICENSE](LICENSE). No copyrighted assets, voices, or model weights are included.
