from __future__ import annotations

import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

_RENDERED_RE = re.compile(r"Rendered\s+(\d+)\s*/\s*(\d+)", re.I)
_FRAMES_RE = re.compile(r"(\d+)\s*/\s*(\d+)\s*frames", re.I)
_ENCODING_PCT_RE = re.compile(r"(?:Encoding|Encoded)[^\d]*(\d{1,3}(?:\.\d+)?)\s*%", re.I)
_BUNDLING_PCT_RE = re.compile(r"Bundl(?:e|ing)[^\d]*(\d{1,3}(?:\.\d+)?)\s*%", re.I)
_GENERIC_PCT_RE = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*%")


def parse_remotion_progress(line: str) -> tuple[float | None, str | None, str | None]:
    """从 Remotion / FFmpeg 实时日志行解析真实进度 (progress 0-100, stage, detail)。"""
    text = (line or "").strip()
    if not text:
        return None, None, None

    m = _BUNDLING_PCT_RE.search(text)
    if m:
        raw_pct = max(0.0, min(100.0, float(m.group(1))))
        return round(raw_pct * 0.15, 1), "准备素材", f"Bundling {raw_pct:.0f}%"

    m = _RENDERED_RE.search(text) or _FRAMES_RE.search(text)
    if m:
        done, total = int(m.group(1)), int(m.group(2))
        if total > 0:
            ratio = max(0.0, min(1.0, done / float(total)))
            pct = round(15.0 + ratio * 75.0, 1)
            return pct, "渲染帧", f"{done}/{total} 帧"

    m = _ENCODING_PCT_RE.search(text)
    if m:
        raw_pct = max(0.0, min(100.0, float(m.group(1))))
        pct = round(90.0 + raw_pct * 0.10, 1)
        return pct, "封装编码", f"Encoding {raw_pct:.0f}%"

    m = _GENERIC_PCT_RE.search(text)
    if m and ("render" in text.lower() or "frame" in text.lower()):
        raw_pct = max(0.0, min(100.0, float(m.group(1))))
        return round(raw_pct, 1), "渲染中", f"{raw_pct:.0f}%"

    return None, None, None


@dataclass
class JobRecord:
    job_id: str
    kind: str
    status: str = "pending"  # pending | running | succeeded | failed
    progress: float = 0.0
    stage: str = "排队中"
    detail: str = ""
    logs: list[str] = field(default_factory=list)
    result: dict[str, Any] | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    max_logs: int = 200

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "kind": self.kind,
            "status": self.status,
            "progress": round(self.progress, 1),
            "stage": self.stage,
            "detail": self.detail,
            "logs": list(self.logs),
            "result": self.result,
            "error": self.error,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class JobManager:
    """线程安全的轻量内存任务表，供 Web 控制台轮询真实进度与增量日志。"""

    def __init__(self, max_jobs: int = 200) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, JobRecord] = {}
        self._max_jobs = max(1, int(max_jobs))

    def _evict_if_needed(self) -> None:
        if len(self._jobs) <= self._max_jobs:
            return
        completed = [
            (rec.updated_at, jid)
            for jid, rec in self._jobs.items()
            if rec.status in {"succeeded", "failed"}
        ]
        completed.sort()
        for _, jid in completed:
            if len(self._jobs) <= self._max_jobs:
                break
            self._jobs.pop(jid, None)

    def create_job(self, kind: str, stage: str = "排队中", detail: str = "") -> JobRecord:
        job_id = uuid.uuid4().hex[:12]
        rec = JobRecord(job_id=job_id, kind=kind, stage=stage, detail=detail)
        with self._lock:
            self._jobs[job_id] = rec
            self._evict_if_needed()
        return rec

    def update_job(
        self,
        job_id: str,
        *,
        status: str | None = None,
        progress: float | None = None,
        stage: str | None = None,
        detail: str | None = None,
        result: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        with self._lock:
            rec = self._jobs[job_id]
            if status is not None:
                rec.status = status
            if progress is not None:
                rec.progress = max(0.0, min(100.0, float(progress)))
            if stage is not None:
                rec.stage = stage
            if detail is not None:
                rec.detail = detail
            if result is not None:
                rec.result = result
            if error is not None:
                rec.error = error
            rec.updated_at = time.time()

    def append_log(self, job_id: str, line: str) -> None:
        text = (line or "").rstrip()
        if not text:
            return
        with self._lock:
            rec = self._jobs[job_id]
            rec.logs.append(text)
            if len(rec.logs) > rec.max_logs:
                rec.logs = rec.logs[-rec.max_logs :]
            rec.updated_at = time.time()

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self._jobs.get(job_id)
            return rec.to_dict() if rec else None
