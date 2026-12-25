"""Контракты данных между модулями цепочки (см. SPEC.md)."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

STREAM_MIC = "mic"
STREAM_SYS = "sys"


@dataclass(slots=True)
class Chunk16k:
    """Блок аудио 16 кГц mono float32 [-1, 1], от одного из потоков."""
    stream_id: str          # "mic" | "sys"
    t0: float               # секунды от старта сессии (начало блока)
    t1: float               # конец блока
    samples: np.ndarray     # shape (N,), dtype float32, sr = 16000

    @property
    def duration(self) -> float:
        return self.t1 - self.t0


@dataclass(slots=True)
class RawSeg:
    """Сегмент распознавания до диаризации (от модуля asr)."""
    stream_id: str
    t0: float
    t1: float
    text: str


@dataclass(slots=True)
class Utterance:
    """Финальная реплика с диаризованным спикером (от модуля diarize)."""
    speaker: str            # "S1", "S2", ...
    t0: float
    t1: float
    text: str
    stream_id: str = ""

    def to_txt_line(self) -> str:
        return f"[{fmt_ts(self.t0)} --> {fmt_ts(self.t1)}] {self.speaker}: {self.text}"

    def to_dict(self) -> dict:
        return {"speaker": self.speaker, "start": round(self.t0, 3),
                "end": round(self.t1, 3), "text": self.text, "stream": self.stream_id}


def fmt_ts(seconds: float) -> str:
    """mm:ss.mmm"""
    ms = int(round(seconds * 1000))
    m, s, ms = ms // 60000, (ms // 1000) % 60, ms % 1000
    return f"{m:02d}:{s:02d}.{ms:03d}"
