# `packs/` 可插拔素材包规范

KiraStudio 将所有特定作品/角色/声线/贴纸资产抽离为独立的 `packs/<pack_name>/` 插件包。
开源仓库默认通过 `.gitignore` 忽略所有私有包，仅保留本规范文档与 100% 零版权占位示例包 `packs/demo_sample/`。

## 标准目录结构

```text
packs/<pack_name>/
├── pack.yaml                # 包元信息与默认渲染模式（live2d | png）
├── characters.yaml          # 角色映射表（供 YAML 剧本校验与默认立绘引用）
├── voice_refs.json          # GPT-SoVITS 本地参考干声与底模映射（支持按角色动态切 v2/v2Pro/v2ProPlus）
├── scripts/
│   └── episode_01.yaml      # 剧本文件（支持单句 lang: zh | ja | auto 混排）
└── assets/
    ├── chars/               # PNG 差分立绘（<char>_closed.png / _mid.png / _open.png）或 Live2D 目录
    ├── bg/                  # 舞台背景与下半屏小剧场背景
    ├── props/               # 道具/贴纸素材
    └── audio/               # 可选 BGM 与 SFX
```

## 双立绘模式（`character_mode`）

在 `pack.yaml` 中指定：
- `character_mode: "png"`：直接使用透明 PNG 差分立绘（`closed` / `mid` / `open` 三态口型），无需 Live2D 模型；
- `character_mode: "live2d"`：使用 Cubism 2 Live2D 离线烘焙的 30fps 带 Alpha 透明视频轨（`ProRes 4444 MOV` / `WebM`）。

## 运行示例

```bash
# 仅使用占位示例包与 mock 配音跑通流水线
python -m dubbing_pipeline.cli run packs/demo_sample/scripts/demo_manzai.yaml \
  --pack packs/demo_sample \
  --provider mock
```
