"""M2.2 audio_io — чтение WAV-файлов в формат модели (16 кГц mono float32).

Нужно для:
  - офлайн-проверки ASR на записях M1 без живого микрофона;
  - повторной расшифровки сохранённых созвонов.
"""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

TARGET_SR = 16000


def read_wav(path: str | Path, target_sr: int = TARGET_SR) -> np.ndarray:
    """Читает WAV (PCM16/8/32f, любой каналности) -> float32 mono [-1,1] @ target_sr."""
    p = Path(path)
    with wave.open(str(p), "rb") as wf:
        n_ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        n_fr = wf.getnframes()
        raw = wf.readframes(n_fr)

    if sw == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 4:
        # stdlib wave пишет только PCM; float32 встречается в «pcm_s32le» — тракуем int32
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Неподдерживаемая ширина семпла: {sw} bytes ({p})")

    if n_ch > 1:
        data = data.reshape(-1, n_ch).mean(axis=1)
    data = data.astype(np.float32)

    if sr != target_sr:
        data = _resample_linear(data, sr, target_sr)
    return data


def _resample_linear(x: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    n_out = int(round(len(x) * dst_sr / src_sr))
    xi = np.linspace(0, len(x) - 1, n_out)
    return np.interp(xi, np.arange(len(x)), x).astype(np.float32)


def chunk_iter(samples: np.ndarray, sr: int, chunk_ms: int):
    """Итератор блоков (chunk_start_sec, chunk_end_sec, samples_chunk)."""
    step = int(sr * chunk_ms / 1000)
    for i in range(0, len(samples), step):
        block = samples[i:i + step]
        yield i / sr, (i + len(block)) / sr, block
