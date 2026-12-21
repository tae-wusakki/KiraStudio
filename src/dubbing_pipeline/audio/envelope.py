from __future__ import annotations

import os
import re
import wave
from pathlib import Path
from typing import Any

import numpy as np

try:
    import jieba  # type: ignore
except Exception:  # pragma: no cover
    jieba = None

# 通用中文高频短语保护词典；私有专有名词请通过环境变量 KIRA_CUSTOM_WORDS_FILE 按行加载
_DEFAULT_CUSTOM_WORDS: tuple[str, ...] = (
    "录音室",
    "呼吸节奏",
    "十分钟",
    "那边",
    "慢悠悠",
    "晒太阳",
    "调整一下",
    "静一静",
    "吹了会儿风",
    "手机屏幕",
    "近景照",
    "排练前",
    "一会儿",
    "停下来",
    "超厉害",
)


def _load_custom_words() -> tuple[str, ...]:
    words = list(_DEFAULT_CUSTOM_WORDS)
    extra_file = os.environ.get("KIRA_CUSTOM_WORDS_FILE")
    if extra_file:
        p = Path(extra_file)
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                w = line.strip()
                if w and not w.startswith("#") and w not in words:
                    words.append(w)
    return tuple(words)


_CUSTOM_WORDS: tuple[str, ...] = _load_custom_words()

if jieba is not None:
    jieba.setLogLevel(60)
    for _w in _CUSTOM_WORDS:
        jieba.add_word(_w, freq=10000)

_SENTENCE_END_RE = re.compile(r"([。！？!?]+)")
_CLAUSE_PUNCT_RE = re.compile(r"([，、；,;\n]+)")
_PAIRED_SPAN_RE = re.compile(r"(【[^】]*】|‘[^’]*’|“[^”]*”|（[^）]*）|《[^》]*》)")
_ONLY_PUNCT_RE = re.compile(r"^[\s，。！？、；：…—,.!?\-—·]+$")
_NO_START_PARTICLES = frozenset({"的", "了", "着", "过", "地", "得"})


def strip_break_markers(text: str) -> str:
    """移除编剧手动标注的字幕断行符 `/`（送入 TTS 与计算 cache_key 前必须调用）。"""
    return text.replace("/", "")


def _polish_subtitle_text(text: str) -> str:
    """V2.6 综艺字幕标点规范：
    - 去除行尾句号 `。` 与逗号 `，`（保留 `？` `！` `……` `——` `【】` 等语气符号）；
    - 句中逗号 `，` 替换为单个空格。
    """
    s = text.strip()
    s = s.replace("，", " ").replace(",", " ")
    s = re.sub(r"\s+", " ", s).strip()
    # 剥离行尾句号、逗号、顿号、分号与多余空格（保留 ？ ！ …… —— ）
    while s and s[-1] in "。，、；,; ":
        s = s[:-1]
    return s.strip()


def compute_mouth_envelope(wav_path: str | Path, fps: int = 30) -> list[float]:
    """从单声道/双声道 8/16/32-bit PCM WAV 计算按帧归一化的 RMS 振幅包络 (0.0 - 1.0)。"""
    p = Path(wav_path)
    if not p.exists() or p.suffix.lower() != ".wav":
        return []
    try:
        with wave.open(str(p), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            n_frames = wf.getnframes()
            if n_frames == 0 or framerate <= 0 or sampwidth not in (1, 2, 4):
                return []
            raw = wf.readframes(n_frames)
    except Exception:
        return []

    if sampwidth == 2:
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        samples = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0

    if n_channels > 1:
        samples = samples.reshape(-1, n_channels).mean(axis=1)

    step = max(1, int(round(framerate / float(fps))))
    rms_values: list[float] = []
    for start in range(0, len(samples), step):
        chunk = samples[start : start + step]
        if len(chunk) == 0:
            continue
        rms = float(np.sqrt(np.mean(chunk * chunk)))
        rms_values.append(rms)

    if not rms_values:
        return []

    peak = max(rms_values)
    if peak < 1e-6:
        return [0.0 for _ in rms_values]

    return [round(min(1.0, v / peak), 3) for v in rms_values]


def _char_weight(ch: str) -> float:
    if ch in "，。！？、；：…—,.!?【】‘’“”（）《》":
        return 0.4
    if ch.isspace():
        return 0.25
    return 1.0


def _segment_plain(plain: str) -> list[str]:
    parts = re.split(r"(……|——|…+)", plain)
    out: list[str] = []
    for p in parts:
        if not p:
            continue
        if re.fullmatch(r"……|——|…+", p):
            out.append(p)
        elif jieba is not None:
            out.extend(jieba.lcut(p, HMM=True))
        else:
            out.extend(_fallback_lcut(p))
    return out


def _fallback_lcut(text: str) -> list[str]:
    word_set = set(_CUSTOM_WORDS)
    max_len = max((len(w) for w in word_set), default=1)
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        matched = None
        for l in range(min(max_len, n - i), 1, -1):
            if text[i : i + l] in word_set:
                matched = text[i : i + l]
                break
        if matched:
            out.append(matched)
            i += len(matched)
        else:
            out.append(text[i])
            i += 1
    return out


def _tokenize_with_protection(text: str) -> list[str]:
    tokens: list[str] = []
    pos = 0
    for m in _PAIRED_SPAN_RE.finditer(text):
        if m.start() > pos:
            tokens.extend(_segment_plain(text[pos : m.start()]))
        tokens.append(m.group(0))
        pos = m.end()
    if pos < len(text):
        tokens.extend(_segment_plain(text[pos:]))
    return [t for t in tokens if t]


def _prevent_leading_particles(chunks: list[str]) -> list[str]:
    """禁止助词“的/了/着/过/地/得”落在新行开头，遇到时自动挪回上一行末尾。"""
    if len(chunks) <= 1:
        return chunks
    out = list(chunks)
    for i in range(1, len(out)):
        while out[i] and out[i][0] in _NO_START_PARTICLES:
            out[i - 1] += out[i][0]
            out[i] = out[i][1:].lstrip()
    return [c for c in out if c]


def _split_long_phrase(phrase: str, max_chars: int = 15) -> list[str]:
    phrase = phrase.strip()
    if not phrase or len(phrase) <= max_chars:
        return [phrase] if phrase else []

    tokens = _tokenize_with_protection(phrase)
    total_len = sum(len(t) for t in tokens)
    if len(tokens) <= 1:
        return [phrase]

    n_parts = max(2, int(np.ceil(total_len / float(max_chars))))
    target_len = total_len / float(n_parts)
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0

    for idx, tok in enumerate(tokens):
        is_trail_punct = bool(_ONLY_PUNCT_RE.fullmatch(tok))
        is_particle = tok in _NO_START_PARTICLES
        if cur and not is_trail_punct and not is_particle:
            rem_len = sum(len(t) for t in tokens[idx:])
            if cur_len + len(tok) > max_chars:
                chunks.append("".join(cur))
                cur = [tok]
                cur_len = len(tok)
                continue
            if (
                cur_len >= 7
                and rem_len >= 5
                and abs(cur_len - target_len) < abs(cur_len + len(tok) - target_len)
                and len(chunks) < n_parts - 1
            ):
                chunks.append("".join(cur))
                cur = [tok]
                cur_len = len(tok)
                continue
        cur.append(tok)
        cur_len += len(tok)

    if cur:
        last = "".join(cur)
        if chunks and (_ONLY_PUNCT_RE.fullmatch(last) or (len(last) <= 2 and len(chunks[-1]) + len(last) <= max_chars + 2)):
            chunks[-1] += last
        else:
            chunks.append(last)

    return _prevent_leading_particles(chunks)


def _split_sentences_strict(text: str) -> list[str]:
    """严格按句末标点 `。！？` 分句，绝不把下一句开头词粘到上一句尾巴。"""
    placeholders: dict[str, str] = {}

    def _mask(m: re.Match[str]) -> str:
        key = f"__P{len(placeholders)}__"
        placeholders[key] = m.group(0)
        return key

    masked = _PAIRED_SPAN_RE.sub(_mask, text)
    raw = _SENTENCE_END_RE.split(masked)
    sentences: list[str] = []
    for tok in raw:
        if not tok:
            continue
        if _SENTENCE_END_RE.fullmatch(tok):
            if sentences:
                sentences[-1] += tok
            else:
                sentences.append(tok)
        else:
            sentences.append(tok)

    restored: list[str] = []
    for s in sentences:
        for k, v in placeholders.items():
            s = s.replace(k, v)
        s = s.strip()
        if s:
            restored.append(s)
    return restored


def _merge_tiny_and_ellipsis(items: list[str]) -> list[str]:
    """仅合并纯标点或孤立省略号，绝不跨句号合并新句开头词。"""
    if not items:
        return []
    out: list[str] = []
    carry = ""
    for it in items:
        it = it.strip()
        if not it:
            continue
        if carry:
            it = carry + it
            carry = ""
        if _ONLY_PUNCT_RE.fullmatch(it):
            carry = it
            continue
        out.append(it)
    if carry:
        if out:
            out[-1] += carry
        else:
            out.append(carry)
    return out


def _chunk_sentence(sentence: str, max_chars: int = 15) -> list[str]:
    if len(sentence) <= max_chars:
        return [sentence]
    # 优先在句内逗号处分意群，再按词边界处理超长意群
    raw_clauses = _CLAUSE_PUNCT_RE.split(sentence)
    clauses: list[str] = []
    for tok in raw_clauses:
        if not tok:
            continue
        if _CLAUSE_PUNCT_RE.fullmatch(tok):
            if clauses:
                clauses[-1] += tok
            else:
                clauses.append(tok)
        else:
            clauses.append(tok)

    clauses = _merge_tiny_and_ellipsis(clauses)
    merged: list[str] = []
    for cl in clauses:
        if merged and len(merged[-1]) + len(cl) <= max_chars:
            merged[-1] += cl
        else:
            merged.append(cl)

    result: list[str] = []
    for cl in merged:
        if len(cl) <= max_chars:
            result.append(cl)
        else:
            result.extend(_split_long_phrase(cl, max_chars=max_chars))
    return _prevent_leading_particles(result)


def split_subtitle_chunks(
    text: str,
    duration_sec: float,
    min_chars: int = 5,
    max_chars: int = 15,
) -> list[dict[str, Any]]:
    """V2.6 综艺字幕切分：
    - 支持编剧手写 `/` 强制断行（输出及送 TTS 前自动剥离 `/`）；
    - 严禁跨句粘连（如 `排练马上开始了。` 与 `来，准备开始` 严格分开）；
    - 严禁劈断中文词组与成对标点，严禁助词 `的/了/着/过` 落在新行开头；
    - 输出自动去除行尾句号 `。` 与逗号 `，`，句中逗号换单个空格。
    """
    cleaned = text.strip()
    if not cleaned:
        return []
    if duration_sec <= 0.0:
        return [{"text": _polish_subtitle_text(strip_break_markers(cleaned)), "start_sec": 0.0, "end_sec": 0.0}]

    has_manual = "/" in cleaned
    raw_chunks: list[str] = []

    if has_manual:
        for seg in cleaned.split("/"):
            seg = seg.strip()
            if not seg:
                continue
            # 手写断点内若本身仍非常长（> 18 字），再安全切分；否则整段保留完整意群
            if len(seg) <= max(max_chars, 18):
                raw_chunks.append(seg)
            else:
                for sent in _split_sentences_strict(seg):
                    raw_chunks.extend(_chunk_sentence(sent, max_chars=max_chars))
    else:
        for sent in _split_sentences_strict(cleaned):
            raw_chunks.extend(_chunk_sentence(sent, max_chars=max_chars))

    raw_chunks = _merge_tiny_and_ellipsis(raw_chunks)
    raw_chunks = _prevent_leading_particles(raw_chunks)
    chunks = [_polish_subtitle_text(c) for c in raw_chunks]
    chunks = [c for c in chunks if c]
    if not chunks:
        chunks = [_polish_subtitle_text(strip_break_markers(cleaned))]

    weights = [max(1.0, sum(_char_weight(c) for c in ch)) for ch in chunks]
    total_w = sum(weights)

    result: list[dict[str, Any]] = []
    cursor = 0.0
    for i, (ch, w) in enumerate(zip(chunks, weights)):
        start = round(cursor, 3)
        if i == len(chunks) - 1:
            end = round(duration_sec, 3)
        else:
            cursor += duration_sec * (w / total_w)
            end = round(cursor, 3)
        result.append({"text": ch, "start_sec": start, "end_sec": end})

    return result
