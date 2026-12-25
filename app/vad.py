"""M2.3 vad — простой энергетический VAD (без silero, ноль тяжёлых зависимостей).

Задача: резать длинное аудио на речевые окна, чтобы ASR не получал 10-минутные
куски (GigaAM v3 realtime-режим работает короткими окнами), и чтобы таймкоды
соответствовали реальным паузам.

API:
    segments = split_speech(samples16k, sr) -> [(t0, t1), ...]
Использует сглаженную RMS по кадрам 30 мс; порог считается адаптивно от шума.
"""
from __future__ import annotations

import numpy as np

FRAME_MS = 30


def frame_rms(x: np.ndarray, sr: int, frame_ms: int = FRAME_MS) -> np.ndarray:
    flen = max(1, int(sr * frame_ms / 1000))
    n = len(x) // flen
    if n == 0:
        return np.zeros(1, dtype=np.float32)
    frames = x[: n * flen].reshape(n, flen)
    return np.sqrt((frames.astype(np.float64) ** 2).mean(axis=1)).astype(np.float32)


def split_speech(
    x: np.ndarray,
    sr: int,
    *,
    min_speech_sec: float = 0.25,
    min_silence_sec: float = 0.45,
    max_window_sec: float = 15.0,
    threshold_db: float = -38.0,
    noise_quantile: float = 0.2,
) -> list[tuple[float, float]]:
    """Возвращает интервалы речи [(t0, t1)] в секундах.

    Порог: max(abs_threshold, noise_floor + margin). Адаптация к тишине/шуму.
    Длинные безпаузные куски режутся на max_window_sec.
    """
    if len(x) < int(sr * 0.1):
        return []
    rms = frame_rms(x, sr)
    frame_dur = FRAME_MS / 1000.0

    floor = float(np.quantile(rms, noise_quantile))
    abs_thr = 10.0 ** (threshold_db / 20.0)  # rms-порог от [-1,1]
    thr = max(abs_thr, floor * 4.0, 1e-4)

    voiced = rms > thr
    # морфология: склеиваем короткие разрывы (< min_silence), убираем короткие вспышки
    min_gap = max(1, int(min_silence_sec / frame_dur))
    min_len = max(1, int(min_speech_sec / frame_dur))

    segs: list[list[int]] = []
    i = 0
    n = len(voiced)
    while i < n:
        if voiced[i]:
            j = i
            while j < n and (voiced[j] or (j + min_gap < n and voiced[j + 1:j + min_gap].any())):
                j += 1
            segs.append([i, j])
            i = j
        else:
            i += 1

    out: list[tuple[float, float]] = []
    for s, e in segs:
        if (e - s) * frame_dur < min_speech_sec:
            continue
        # режем длинные окна
        pos = s
        max_frames = int(max_window_sec / frame_dur)
        while e - pos > max_frames:
            cut = pos + max_frames
            # ищем локальный минимум энергии рядом с границей
            window = rms[cut - 10:cut + 10]
            if len(window):
                cut = cut - 10 + int(np.argmin(window))
            out.append((pos * frame_dur, cut * frame_dur))
            pos = cut
        out.append((pos * frame_dur, e * frame_dur))
    return out


def has_speech(x: np.ndarray, sr: int, threshold_db: float = -38.0) -> bool:
    """Мини-проверка для стримингового режима: есть ли речь в блоке."""
    if len(x) == 0:
        return False
    rms = float(np.sqrt((x.astype(np.float64) ** 2).mean()))
    return rms > 10.0 ** (threshold_db / 20.0)
