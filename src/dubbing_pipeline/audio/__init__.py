"""音频处理模块（V2 30fps 口型包络与花字短句切分 + 第 2 周响度/闪避接口）。"""

from .envelope import compute_mouth_envelope, split_subtitle_chunks

__all__ = ["compute_mouth_envelope", "split_subtitle_chunks"]
