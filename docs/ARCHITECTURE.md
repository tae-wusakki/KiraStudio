# KiraStudio Architecture & Engineering Deep Dive

本文记录 KiraStudio 从实际制作中沉淀的 4 项核心工程解法，以及面向多模板与 Agent 自动导演的演进蓝图。

---

## 1. 四项核心工程解法

### 1.1 `beforeModelUpdate` 钩子：根治 Live2D 嘴部被 `.exp.json` 清零
- **现象**：使用 `pixi-live2d-display` 渲染 Cubism 2（`.moc`）模型时，若在 `app.renderer.render(app.stage)` **之前**调用 `coreModel.setParamFloat("PARAM_MOUTH_OPEN_Y", amp)`，画面中角色嘴部始终保持闭合；且渲染后直接读回 `coreModel.getParamFloat()` 仍得到 `0`。
- **根因**：`cubism2.min.js` 的更新顺序为：
  `emit("beforeModelUpdate")` → `internalModel.update()` → `coreModel.update()` → `coreModel.loadParam()`。
  同时许多官方 `.exp.json` 表情文件显式写入了 `{"id": "PARAM_MOUTH_OPEN_Y", "val": 0}`，覆盖了外部在 `render()` 前设置的值；而 `render()` 结束后的 `loadParam()` 会将参数重置为快照值。
- **解法**：
  1. 在 `model.internalModel.on("beforeModelUpdate", ...)` 钩子内覆写 `PARAM_MOUTH_OPEN_Y`、自动眨眼与呼吸参数（位于表情/物理计算之后、顶点提交之前）；
  2. 将实际提交值记录到 `window.__lastApplied[charKey]` 供自动化断言读回验证（确认说话帧均值/峰值显著 `> 0`、静音帧归 `0`）；
  3. 对口型包络加入 attack/release 平滑，避免帧间跳变。

### 1.2 按角色动态热切 `v2` / `v2Pro` 底模 + 中日语自动判定
- **需求**：同一集漫才中不同角色在不同底模上表现不一（例如冷峻声线适合 `v2`，明亮日常声线适合 `v2Pro`），且台词常出现普通话与日语混排。
- **解法**：
  - 在 `voice_refs.json` 中声明 `model_profiles` 与角色级 `model_profile`（或显式权重路径）；
  - `GPTSoVITSProvider` 在 `asyncio.Semaphore(1)` 串行锁内记录当前已加载权重，仅当目标角色权重与当前不同时才调用 `GET /set_gpt_weights` 与 `GET /set_sovits_weights`，消除无效重载与 8GB 显存竞态；
  - `detect_text_lang(text, explicit_lang, default_lang)` 支持 `zh | ja | auto` 显式指定；缺省或 `auto` 时按平假名/片假名占比（`kana >= 2` 且 `ratio >= 0.15`）自动切至 `ja`，否则回退默认语言。

### 1.3 `isnet-anime` 双轨智能贴纸工厂
- **痛点**：传统色键/GrabCut 抠图对动漫发丝、闭合描边内漏空、以及多人分镜截图表现不稳定；1080p 番剧截图底部往往带有硬字幕条。
- **解法**：
  - 统一采用开源动漫专精模型 `isnet-anime`（ONNX）执行前景分割；
  - 对 16:9 截图自动裁除底部约 `8%` 硬字幕区；
  - **双轨路由**：单人颜艺走透明抠图 + 9px 纯白贴纸描边；多人/分镜/梗图（命中关键词或前景占比异常）自动回退为圆角漫画贴纸卡 + 9px 白边，避免误删人物或残留残块。

### 1.4 DaVinci Resolve 19 坐标系 `Zoom / Pan / Tilt / CropBottom` 精确反算
- **痛点**：Resolve 默认按 `Scale entire image to fit` 导入素材，直接设 `Zoom=1.0` 会导致高分贴纸或角色铺满全屏，且 01:00:00:00 默认起点与 PNG 默认 5 秒时长易引发空轨与黑洞。
- **解法**：
  - `export_edit_bundle.py` 将每条轨道素材的真实源宽高（`src_w`, `src_h`）、目标显示尺寸（`target_w`, `target_h`）与屏幕中心坐标（`center_x`, `center_y`）写入 `timeline_spec.json`；
  - `import_to_resolve.py` 强制时间线起点 `00:00:00:00`，按 `Scale entire image to fit` 基准倍率精确反算 `ZoomX/ZoomY`、`Pan/Tilt` 与 `CropBottom`，并在铺轨末尾调用 `GetItemListInTrack()` 读回断言。
  - 导出道具采用带图源特征的非连续数字命名，杜绝连续编号被剪辑软件误合并为图片序列。

---

## 2. 面向未来的演进蓝图（Blueprint & Roadmap）

### 2.1 Director DSL（导演原语）
在 YAML `shots[]` 中逐步引入轻量级导演指令，让文本剧本直接表达喜剧节奏与镜头语言：
- `close_up`：推近发言角色特写（上半屏放大 + 背景轻微虚化）；
- `overlap`：抢话/吐槽提前切入（允许负向间隔叠音）；
- `dead_air`：冷场留白气口（刻意静音 + 汗滴/乌鸦贴纸）；
- `shake` / `flash`：震屏与漫画集中线爆闪。

### 2.2 多舞台模板
| 模板 ID | 画幅 | 适用场景 | 状态 |
|---|---|---|---|
| `split_stage_9x16` | 9:16 竖屏 | 双人漫才 + 下半屏小剧场道具 | 已实现 |
| `galgame_16x9` | 16:9 横屏 | 剧情向全屏场景 + 底部半透明对话框 | 规划中 |
| `chat_group_9x16` | 9:16 竖屏 | 群聊气泡剧场 + 表情包刷屏 | 规划中 |

### 2.3 三层混合制片管线
1. **L1 常态对话层**：Live2D 30fps Alpha / PNG 差分立绘（成本最低、批量稳定）；
2. **L2 梗图与贴纸层**：`isnet-anime` 抠图贴纸、拍立得相框、弹簧动效道具；
3. **L3 高潮短镜头层**：通过 `comfy_i2v` / 外部视频切片接口按需插入 3–5 秒高光动态镜头。
