from __future__ import annotations

import asyncio
import io
import json
import os
import re
import wave
from pathlib import Path
from typing import Any

import httpx

from .base import TTSProvider, TTSRequest, TTSResult

DEFAULT_VOICE_REFS_PATH = Path("packs/demo_sample/voice_refs.example.json")
DEFAULT_API_URL = "http://127.0.0.1:9880"
START_HINT_CMD = "GPT-SoVITS api_v2.py -a 127.0.0.1 -p 9880"

DEFAULT_MODEL_PROFILES: dict[str, dict[str, str]] = {
    "v2": {
        "gpt_weights_path": "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt",
        "sovits_weights_path": "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s2G2333k.pth",
    },
    "v2Pro": {
        "gpt_weights_path": "GPT_SoVITS/pretrained_models/s1v3.ckpt",
        "sovits_weights_path": "GPT_SoVITS/pretrained_models/v2Pro/s2Gv2Pro.pth",
    },
    "v2ProPlus": {
        "gpt_weights_path": "GPT_SoVITS/pretrained_models/s1v3.ckpt",
        "sovits_weights_path": "GPT_SoVITS/pretrained_models/v2Pro/s2Gv2ProPlus.pth",
    },
}

_KANA_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff]")
_CJK_OR_KANA_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff]")


class GPTSoVITSError(RuntimeError):
    """本地 GPT-SoVITS API 调用异常。"""


def detect_text_lang(
    text: str,
    explicit_lang: str | None = None,
    default_lang: str = "zh",
    passthrough_auto: bool = False,
) -> str:
    """判定台词语种：显式 zh/ja/en/all_zh/all_ja 直接透传；auto 默认按假名判定（兼容旧契约），passthrough_auto=True 时透传 auto。"""
    if explicit_lang:
        norm = explicit_lang.strip().lower()
        if norm == "auto":
            if passthrough_auto:
                return "auto"
        else:
            return norm
    kana_count = len(_KANA_RE.findall(text))
    total_count = len(_CJK_OR_KANA_RE.findall(text))
    if kana_count >= 2 and total_count > 0 and (kana_count / total_count) >= 0.15:
        return "ja"
    return default_lang


def _resolve_lang_profile_override(
    ref: dict[str, Any],
    resolved_lang: str,
    fallback_lang: str,
) -> dict[str, Any]:
    """按语种从 lang_profiles 解析模型档位或参考音覆盖；无匹配时原样返回。"""
    lang_map = ref.get("lang_profiles")
    if not isinstance(lang_map, dict) or not lang_map:
        return ref

    norm = resolved_lang.strip().lower()
    candidates = [norm]
    if norm.startswith("all_") and len(norm) > 4:
        candidates.append(norm[4:])
    if norm == "auto":
        fb = fallback_lang.strip().lower()
        if fb and fb not in candidates:
            candidates.append(fb)

    lower_map = {str(k).strip().lower(): v for k, v in lang_map.items()}
    matched: Any = None
    for cand in candidates:
        if cand in lower_map:
            matched = lower_map[cand]
            break

    if isinstance(matched, str) and matched.strip():
        updated = dict(ref)
        updated["model_profile"] = matched.strip()
        updated.pop("gpt_weights_path", None)
        updated.pop("sovits_weights_path", None)
        return updated

    if isinstance(matched, dict):
        updated = {**ref, **matched}
        if "model_profile" in matched and not matched.get("gpt_weights_path"):
            updated.pop("gpt_weights_path", None)
        if "model_profile" in matched and not matched.get("sovits_weights_path"):
            updated.pop("sovits_weights_path", None)
        if "ref_audio_path" in matched:
            override_audio = Path(str(updated.get("ref_audio_path") or ""))
            if not override_audio.is_file():
                raise GPTSoVITSError(
                    f"lang_profiles[{norm}] 指定的参考干声文件不存在: {override_audio}"
                )
        return updated

    return ref


def _probe_wav_duration(audio_bytes: bytes) -> tuple[float, int]:
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            rate = wf.getframerate() or 32000
            frames = wf.getnframes()
            return round(frames / float(rate), 3), rate
    except Exception:
        return 0.0, 32000


def _resolve_default_refs_path() -> Path:
    env_refs = os.environ.get("GPT_SOVITS_VOICE_REFS")
    if env_refs:
        return Path(env_refs)
    pack_dir = os.environ.get("KIRA_PACK_DIR")
    if pack_dir:
        candidate = Path(pack_dir) / "voice_refs.json"
        if candidate.is_file():
            return candidate
    return DEFAULT_VOICE_REFS_PATH


def _load_voice_refs(
    refs_path: Path,
) -> tuple[str, str, dict[str, dict[str, str]], dict[str, dict[str, Any]]]:
    if not refs_path.exists():
        raise GPTSoVITSError(
            f"未找到声线库配置: {refs_path}。请准备 voice_refs.json 或设置环境变量 GPT_SOVITS_VOICE_REFS。"
        )
    data = json.loads(refs_path.read_text(encoding="utf-8"))
    api_url = (data.get("default_api_url") or DEFAULT_API_URL).rstrip("/")
    default_text_lang = (data.get("default_text_lang") or "zh").strip()
    profiles = dict(DEFAULT_MODEL_PROFILES)
    user_profiles = data.get("model_profiles") or {}
    if isinstance(user_profiles, dict):
        for k, v in user_profiles.items():
            if isinstance(v, dict):
                profiles[str(k)] = dict(v)
    chars = data.get("characters") or {}
    if not isinstance(chars, dict):
        raise GPTSoVITSError(f"voice_refs.json 中 characters 字段格式错误: {refs_path}")
    return api_url, default_text_lang, profiles, chars


class GPTSoVITSProvider(TTSProvider):
    """本地 GPT-SoVITS v2/v2Pro HTTP API (`api_v2.py`) 异步适配器。"""

    name = "gpt_sovits"

    def __init__(
        self,
        base_url: str | None = None,
        voice_refs_path: str | Path | None = None,
        max_concurrency: int = 1,
        max_retries: int = 2,
        timeout_sec: float = 90.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.voice_refs_path = Path(voice_refs_path) if voice_refs_path else _resolve_default_refs_path()
        cfg_url, cfg_text_lang, profiles, chars = _load_voice_refs(self.voice_refs_path)
        self.base_url = (base_url or os.environ.get("GPT_SOVITS_BASE_URL") or cfg_url).rstrip("/")
        self.default_text_lang = cfg_text_lang
        self.model_profiles = profiles
        self.voice_refs = chars
        # 8GB VRAM 下默认串行推理，防止并发 OOM 与权重切换竞态
        self._sem = asyncio.Semaphore(max(1, max_concurrency))
        self.max_retries = max_retries
        self.timeout_sec = timeout_sec
        self._transport = transport
        self._active_gpt_weights: str | None = None
        self._active_sovits_weights: str | None = None

    def resolve_character_ref(
        self,
        character: str,
        emotion: str | None = None,
    ) -> tuple[dict[str, Any], str]:
        base_ref = self.voice_refs.get(character)
        if not base_ref:
            supported = ", ".join(sorted(self.voice_refs.keys())) or "(空)"
            raise GPTSoVITSError(
                f"角色 '{character}' 未在 voice_refs.json 中注册参考干声（当前已配置: {supported}）。"
            )
        matched_key = "default"
        resolved: dict[str, Any] = dict(base_ref)
        emo_map = base_ref.get("emotion_refs")
        if emotion and isinstance(emo_map, dict):
            want = emotion.strip().lower()
            for k, sub in emo_map.items():
                if isinstance(sub, dict) and str(k).strip().lower() == want:
                    matched_key = str(k)
                    resolved = {**base_ref, **sub}
                    break
        ref_audio = Path(str(resolved.get("ref_audio_path") or ""))
        if not ref_audio.is_file():
            raise GPTSoVITSError(
                f"角色 '{character}' (emotion_ref={matched_key}) 的参考干声文件不存在: {ref_audio}"
            )
        return resolved, matched_key

    def get_character_ref(self, character: str) -> dict[str, Any]:
        ref, _ = self.resolve_character_ref(character, None)
        return ref

    def _resolve_weights(self, ref: dict[str, Any]) -> tuple[str | None, str | None]:
        gpt_w = ref.get("gpt_weights_path")
        sovits_w = ref.get("sovits_weights_path")
        profile_name = ref.get("model_profile")
        if profile_name:
            profile = self.model_profiles.get(str(profile_name))
            if not profile:
                raise GPTSoVITSError(
                    f"未知的 model_profile '{profile_name}'（可选: {', '.join(sorted(self.model_profiles))}）"
                )
            gpt_w = gpt_w or profile.get("gpt_weights_path")
            sovits_w = sovits_w or profile.get("sovits_weights_path")
        return (str(gpt_w) if gpt_w else None), (str(sovits_w) if sovits_w else None)

    async def _ensure_weights(self, client: httpx.AsyncClient, ref: dict[str, Any], shot_id: str) -> None:
        gpt_w, sovits_w = self._resolve_weights(ref)
        if gpt_w and gpt_w != self._active_gpt_weights:
            resp = await client.get(f"{self.base_url}/set_gpt_weights", params={"weights_path": gpt_w})
            if resp.status_code >= 400:
                raise GPTSoVITSError(
                    f"切换 GPT 权重失败 HTTP {resp.status_code} (shot={shot_id}): {resp.text[:300]}"
                )
            self._active_gpt_weights = gpt_w
        if sovits_w and sovits_w != self._active_sovits_weights:
            resp = await client.get(f"{self.base_url}/set_sovits_weights", params={"weights_path": sovits_w})
            if resp.status_code >= 400:
                raise GPTSoVITSError(
                    f"切换 SoVITS 权重失败 HTTP {resp.status_code} (shot={shot_id}): {resp.text[:300]}"
                )
            self._active_sovits_weights = sovits_w

    async def synthesize(self, req: TTSRequest) -> TTSResult:
        ref, _matched_emotion_ref = self.resolve_character_ref(req.character, req.emotion)
        extra = dict(req.extra_params) if req.extra_params else {}
        override_profile = extra.pop("model_profile", None)
        passthrough_auto = bool(extra.pop("passthrough_auto", False))
        default_char_lang = str(ref.get("text_lang") or self.default_text_lang)
        resolved_lang = detect_text_lang(
            req.text,
            explicit_lang=req.lang,
            default_lang=default_char_lang,
            passthrough_auto=passthrough_auto,
        )
        effective_ref = dict(ref)
        if override_profile:
            effective_ref["model_profile"] = str(override_profile).strip()
            effective_ref.pop("gpt_weights_path", None)
            effective_ref.pop("sovits_weights_path", None)
        else:
            fallback_lang = (
                detect_text_lang(req.text, explicit_lang=None, default_lang=default_char_lang)
                if resolved_lang.strip().lower() == "auto"
                else resolved_lang
            )
            effective_ref = _resolve_lang_profile_override(
                effective_ref,
                resolved_lang,
                fallback_lang,
            )
        payload: dict[str, Any] = {
            "text": req.text,
            "text_lang": resolved_lang,
            "ref_audio_path": str(effective_ref["ref_audio_path"]),
            "prompt_text": str(effective_ref.get("prompt_text") or ""),
            "prompt_lang": str(effective_ref.get("prompt_lang") or "ja"),
            "media_type": req.audio_format,
            "speed_factor": float(req.speed),
            "streaming_mode": False,
        }
        for k, v in extra.items():
            if v is not None:
                payload[k] = v

        url = f"{self.base_url}/tts"

        async with self._sem:
            async with httpx.AsyncClient(timeout=self.timeout_sec, transport=self._transport) as client:
                last_exc: Exception | None = None
                for attempt in range(self.max_retries + 1):
                    try:
                        await self._ensure_weights(client, effective_ref, req.shot_id)
                        resp = await client.post(url, json=payload)
                        if resp.status_code in (500, 502, 503, 504) and attempt < self.max_retries:
                            await asyncio.sleep(0.5 * (2**attempt))
                            continue
                        if resp.status_code >= 400:
                            raise GPTSoVITSError(
                                f"GPT-SoVITS HTTP {resp.status_code} (shot={req.shot_id}, char={req.character}): "
                                f"{resp.text[:300]}"
                            )
                        audio_bytes = resp.content
                        if not audio_bytes:
                            raise GPTSoVITSError(
                                f"GPT-SoVITS 返回空音频 (shot={req.shot_id}, char={req.character})"
                            )
                        dur, sr = _probe_wav_duration(audio_bytes) if req.audio_format == "wav" else (0.0, 32000)
                        return TTSResult(
                            audio_bytes=audio_bytes,
                            audio_format=req.audio_format,
                            duration_sec=dur,
                            sample_rate=sr,
                        )
                    except httpx.ConnectError as exc:
                        raise GPTSoVITSError(
                            f"无法连接本地 GPT-SoVITS 服务 ({self.base_url})。"
                            f"请先启动 {START_HINT_CMD} 后重试。(shot={req.shot_id})"
                        ) from exc
                    except httpx.HTTPError as exc:
                        last_exc = exc
                        if attempt < self.max_retries:
                            await asyncio.sleep(0.5 * (2**attempt))
                            continue
                        raise GPTSoVITSError(
                            f"GPT-SoVITS 网络请求失败 (shot={req.shot_id}): {exc}"
                        ) from exc

                raise GPTSoVITSError(f"GPT-SoVITS 重试耗尽 (shot={req.shot_id}): {last_exc}")
