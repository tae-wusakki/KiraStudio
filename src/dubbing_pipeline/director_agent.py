from __future__ import annotations

import re
from typing import Any

import yaml

from dubbing_pipeline.parser import (
    DirectorCue,
    PropItem,
    ScriptDocument,
    Shot,
    StageLayout,
    StageSlot,
    VisualMode,
)
from dubbing_pipeline.providers.gpt_sovits import detect_text_lang

_LINE_RE = re.compile(r"^\s*([^:：\n]+?)\s*[:：]\s*(.+?)\s*$")
_I2V_RE = re.compile(r"\[(?:I2V|i2v)\s*[:：]\s*([^\]]+)\]")
_CLIMAX_TAG_RE = re.compile(r"\[(?:高潮|climax)\]", re.I)

_OVERLAP_KEYWORDS = ("等等", "别", "喂", "不对", "ちょっと", "待って", "おい")
_DEAD_AIR_KEYWORDS = ("……", "...", "——")
_COFFEE_KEYWORDS = ("咖啡", "コーヒー", "茶", "お茶", "coffee", "tea")


def _infer_emotion(text: str) -> str:
    if any(k in text for k in ("等等", "什么", "真的吗", "？！", "?!", "待って", "えっ")):
        return "surprised"
    if any(k in text for k in ("……", "...", "叹气", "算了", "はぁ")):
        return "sigh"
    if any(k in text for k in ("笨蛋", "烦", "不行", "别这么", "ダメ")):
        return "frustrated"
    if any(k in text for k in ("害羞", "谢谢", "那个", "照れ", "まあまあ")):
        return "shy"
    if any(k in text for k in ("开心", "太好", "休息", "喝", "いい", "笑", "！", "!")):
        return "happy"
    return "neutral"


def enrich_dialogue_to_script(
    raw_dialogue: str,
    characters: list[str] | None = None,
    template: str = "split_stage_9x16",
    project_id: str = "directed_ep",
    title: str = "Directed Episode",
    default_bg: str = "assets/bg/bg_studio.png",
) -> ScriptDocument:
    """将纯文本对话自动加注情绪、语种、Director DSL 原语、贴纸与 I2V 高潮镜头。"""
    parsed_lines: list[tuple[str, str]] = []
    for raw_line in raw_dialogue.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = _LINE_RE.match(line)
        if not m:
            continue
        parsed_lines.append((m.group(1).strip(), m.group(2).strip()))

    if not parsed_lines:
        raise ValueError("No dialogue lines found (expected format: 'character: text')")

    roster: list[str] = list(characters or [])
    for ch, _ in parsed_lines:
        if ch not in roster:
            roster.append(ch)
    left_char = roster[0]
    right_char = roster[1] if len(roster) >= 2 else None

    shots: list[Shot] = []
    for idx, (char_key, raw_text) in enumerate(parsed_lines, start=1):
        shot_id = f"S{idx:02d}"
        motion_prompt: str | None = None
        visual_mode = VisualMode.STAGE_2D
        text = raw_text

        m_i2v = _I2V_RE.search(text)
        if m_i2v:
            motion_prompt = m_i2v.group(1).strip()
            text = _I2V_RE.sub("", text).strip()
            visual_mode = VisualMode.COMFY_I2V
        elif _CLIMAX_TAG_RE.search(text):
            text = _CLIMAX_TAG_RE.sub("", text).strip()
            motion_prompt = f"dramatic anime climax cutaway matching dialogue: {text[:40]}"
            visual_mode = VisualMode.COMFY_I2V

        lang = detect_text_lang(text, explicit_lang="auto")
        emotion = _infer_emotion(text)

        side = "left" if char_key == left_char else "right"
        cues: list[DirectorCue] = []
        if idx > 1 and any(k in text for k in _OVERLAP_KEYWORDS):
            cues.append(DirectorCue(type="overlap", sec=0.25))
        if ("！" in text or "!" in text) and len(text) >= 4:
            cues.append(DirectorCue(type="close_up", target=side, zoom=1.24))
        if any(k in text for k in _DEAD_AIR_KEYWORDS):
            cues.append(DirectorCue(type="dead_air", sec=0.8, effect="sweat_drop"))

        props: list[PropItem] = []
        if any(k in text.lower() for k in _COFFEE_KEYWORDS):
            props.append(
                PropItem(
                    id=f"coffee_{shot_id}",
                    image="assets/props/prop_coffee.png",
                    slot="center",
                    style="sticker",
                    anim="spring_pop",
                    at_sec=0.2,
                )
            )

        stage = StageLayout(
            left=StageSlot(
                character=left_char,
                emotion=emotion if char_key == left_char else "neutral",
                speaking=(char_key == left_char),
            ),
            right=(
                StageSlot(
                    character=right_char,
                    emotion=emotion if char_key == right_char else "neutral",
                    speaking=(char_key == right_char),
                )
                if right_char
                else None
            ),
        )

        shots.append(
            Shot(
                shot_id=shot_id,
                character=char_key,
                emotion=emotion,
                lang=lang,
                text=text,
                visual_mode=visual_mode,
                motion_prompt=motion_prompt,
                stage=stage,
                props=props,
                director=cues,
            )
        )

    aspect = "16:9" if template == "galgame_16x9" else "9:16"
    return ScriptDocument(
        title=title,
        project_id=project_id,
        template=template,
        aspect_ratio=aspect,
        default_bg=default_bg,
        shots=shots,
    )


def script_to_yaml(doc: ScriptDocument) -> str:
    payload: dict[str, Any] = doc.model_dump(mode="json", exclude_none=True)
    return yaml.safe_dump(payload, allow_unicode=True, sort_keys=False)
