# KiraStudio

**泛二次元竖屏漫才 / 角色对话自动化制作流水线（`YAML 剧本 → 多角色配音 → 口型包络/字幕断句 → 9:16 分屏舞台 → 达芬奇可编辑时间线`）**

KiraStudio 是一套面向动漫二创、VTuber 与原创角色（OC）的本地优先自动化管线。所有角色资产、声线参考音频、贴纸与背景均通过可插拔的 `packs/<pack_name>/` 目录加载，引擎本体零版权依赖、零强制云端积分消耗。

![KiraStudio Web Console Preview](docs/web_console_preview.png)

---

## 核心特性

- **可插拔 `packs/` 规范**：一套代码通用于任意二次元 IP / VTuber / OC；内置 100% 零版权占位示例包 `packs/demo_sample/`，clone 后即可在 `--provider mock` 下跑通完整链路。
- **双立绘渲染模式**：`ManzaiStage.tsx` 同时支持 **Live2D（Cubism 2 30fps 带 Alpha 透明通道）** 与 **普通透明 PNG 差分立绘（`closed` / `mid` / `open` 三态口型）**。
- **本地 GPT-SoVITS 增强适配器**：
  - 支持在 `voice_refs.json` 中按角色指定 `model_profile`（`v2` / `v2Pro` / `v2ProPlus` 或自定义权重路径），仅在切换不同底模角色时自动调用 `api_v2.py` 的 `/set_gpt_weights` 与 `/set_sovits_weights`；
  - 支持 YAML 剧本单句指定 `lang: zh | ja | auto`（缺省时自动按假名占比判定），实现中日语自然混排演出。
- **内容寻址音频缓存**：按台词、角色、语速与参考参数计算稳定缓存键，重跑仅重合成变更句子。
- **智能中文字幕断句与 30fps 口型包络**：基于分词与标点保护输出 5–9 字短句时间戳，同步提取 30fps 归一化 RMS 口型驱动包络。
- **零积分后期衔接**：内置 Remotion 9:16 竖屏预览渲染，同时支持导出独立分轨编辑包、`FCPXML` 与 DaVinci Resolve Studio 一键铺轨脚本。

---

## 架构总览

```mermaid
flowchart LR
    A["YAML 剧本<br/>(支持 lang: zh/ja/auto)"] --> B["PipelineRunner<br/>(解析 + 缓存键)"]
    P["packs/&lt;pack_name&gt;/<br/>characters + voice_refs + assets"] --> B
    B --> C["TTS Provider<br/>(mock / gpt_sovits / fish_audio)"]
    C -->|"按角色自动切 v2/v2Pro"| D["本地 GPT-SoVITS api_v2.py"]
    C --> E["音频缓存 + manifest.json<br/>(30fps 口型包络 + 字幕分块)"]
    E --> F["Remotion 9:16 双区舞台<br/>(Live2D Alpha / PNG 差分)"]
    E --> G["edit_bundle + FCPXML<br/>(DaVinci Resolve 一键铺轨)"]
```

---

## 目录结构

```text
KiraStudio/
├── configs/
│   └── settings.yaml            # 全局流水线配置
├── packs/
│   ├── README.md                # 可插拔素材包规范
│   └── demo_sample/             # 零版权占位示例包（随仓库提交）
├── src/dubbing_pipeline/
│   ├── cli.py                   # CLI 入口（kirastudio / dubpipe）
│   ├── packs.py                 # packs/<pack_name>/ 加载与路径解析
│   ├── audio/envelope.py        # 30fps 口型包络与中文字幕分词断句
│   ├── parser/                  # YAML / Markdown 剧本与角色注册表校验
│   ├── pipeline/                # 内容寻址缓存与异步编排器
│   └── providers/               # mock / gpt_sovits / fish_audio / comfyui 适配器
├── stage-renderer/
│   ├── src/                     # Remotion 9:16 双区舞台（兼容 Live2D 与 PNG 双模式）
│   └── scripts/                 # Live2D 30fps 烘焙、isnet-anime 贴纸去背、FCPXML / Resolve 导入
└── tests/                       # 单元与端到端回归测试
```

---

## 快速开始

### 1. 安装依赖

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -e ".[dev,subtitles]"
```

### 2. 使用零版权示例包运行（Mock 模式）

```bash
cp .env.example .env

# 校验示例剧本
kirastudio parse packs/demo_sample/scripts/demo_manzai.yaml

# 运行端到端配音清单生成（生成 output/demo_sample/manifest.json）
kirastudio run packs/demo_sample/scripts/demo_manzai.yaml \
  --pack packs/demo_sample \
  --provider mock
```

### 3. 运行测试

```bash
pytest -v
```

### 4. 接入本地 GPT-SoVITS（动态切底模 + 中日语混排）

1. 启动本地 GPT-SoVITS `api_v2.py`（默认 `http://127.0.0.1:9880`）。
2. 复制 `packs/demo_sample/voice_refs.example.json` 为私有包内的 `voice_refs.json`，填入真实参考干声路径与 `model_profile`（`v2` / `v2Pro` / `v2ProPlus`）。
3. 在剧本任意镜头添加 `lang: zh`、`lang: ja` 或 `lang: auto`，然后运行：

```bash
kirastudio run packs/my_pack/scripts/ep01.yaml \
  --pack packs/my_pack \
  --provider gpt_sovits
```

---

## 许可证与版权声明

- 本仓库源代码基于 **MIT License** 开源。
- 仓库内不包含任何第三方动漫/游戏 Live2D 模型、官方贴纸、角色语音或大模型权重；用户使用 `packs/` 加载的私有素材须自行遵守对应版权许可。
