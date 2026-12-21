---
name: kirastudio-director
description: Use KiraStudio CLI, Web Console, and local MCP Server to inspect packs, validate bilingual manzai scripts, synthesize character lines via mock or GPT-SoVITS, preview stages, and export DaVinci Resolve edit bundles.
---

# KiraStudio Director Skill

## Workflow
1. Run `python -m dubbing_pipeline.cli doctor --json --pack <pack_dir>` to verify Python, FFmpeg, local GPT-SoVITS port (`9880`), and pack integrity.
2. Call `list_pack_assets` (or inspect `<pack_dir>/characters.yaml` and `scripts/`) to confirm available character keys, `model_profile` (`v2` / `v2Pro`), and assets.
3. Draft or edit a YAML script with `shot_id`, `character`, `emotion`, optional `lang` (`zh | ja | auto`), `pause_after`, `stage`, and `props`.
4. Call `validate_script` (or `kirastudio parse <script.yaml>`) to verify schema integrity.
5. Synthesize lines with `synth_line` (`provider="mock"` for zero-cost smoke tests, `"gpt_sovits"` for local voice synthesis) and verify audio read-back (`duration_sec > 0`).
6. Run `render_preview` to generate `manifest.json` with 30fps mouth envelopes and subtitle chunks, then optionally `export_resolve` to prepare a DaVinci Resolve edit bundle.

## Safety Rules
- Never commit private `packs/` assets, voice recordings, model weights, or API keys.
- Always stop temporary `api_v2.py` or `uvicorn` processes after verification.
- Never silently swallow errors or downgrade failed assertions to `PASS`.
