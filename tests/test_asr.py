"""Тесты M2: asr + glossary + vad + audio_io (без реальных весов).

Проверяем контракт пайплайна на фейковом бэкенде, который «узнаёт» синтезированные
тоны: тон 440 Гц -> слово с ошибкой глоссария («гигаэм»), тон 1200 Гц -> другое.
Так проверяем: VAD-нарезку, таймкоды, применение глоссария, merge_segments и стрим.
"""
from __future__ import annotations

import wave

import numpy as np
import pytest

from app.asr import AsrEngine, Backend, merge_segments, normalize_ws
from app.audio_io import read_wav, chunk_iter
from app.contracts import Chunk16k, RawSeg, STREAM_MIC, STREAM_SYS
from app.glossary import Glossary, GlossaryRule, apply_replacements, fuzzy_fix
from app.vad import split_speech, has_speech

SR = 16000


class ToneBackend(Backend):
    """Фейковый ASR: классифицирует доминирующий тон и возвращает 'кривой' текст."""
    name = "tone-fake"

    def __init__(self):
        self.calls = 0

    def load(self, model_dir):
        pass

    def transcribe(self, x, sr):
        self.calls += 1
        spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
        freqs = np.fft.rfftfreq(len(x), 1 / sr)
        top = freqs[np.argmax(spec)]
        if abs(top - 440) < 80:
            return "привет гигаэм это тест"
        if abs(top - 1200) < 150:
            return "диаризациа работает отлично"
        return ""


def _tone(freq, dur, amp=0.3):
    t = np.arange(int(dur * SR)) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _engine():
    g = Glossary(rules=[
        GlossaryRule("гигаэм", "GigaAM"),
        GlossaryRule("диаризациа", "диаризация"),
    ])
    return AsrEngine(backend=ToneBackend(), glossary=g)


# ------------------------------------------------------------------ glossary
def test_apply_replacements_exact():
    rules = [GlossaryRule("ги гам", "GigaAM"), GlossaryRule("скайп", "Skype")]
    out = apply_replacements("поговорили в скайп про ги гам сегодня", rules)
    assert out == "поговорили в Skype про GigaAM сегодня"


def test_replacement_whole_word_only():
    rules = [GlossaryRule("сам", "SAM")]
    # «само» не должно заменяться (whole word)
    assert apply_replacements("это само собой и я сам", rules) == "это само собой и я SAM"


def test_fuzzy_fix_conservative():
    canon = {"диаризация"}
    assert fuzzy_fix("нужна диаризация", canon) == "нужна диаризация"
    assert fuzzy_fix("обычное слово столб", canon) == "обычное слово столб"


def test_glossary_from_file(tmp_path):
    f = tmp_path / "g.txt"
    f.write_text("# коммент\nгигаэм => GigaAM\nзум => Zoom\n", encoding="utf-8")
    g = Glossary.from_file(f)
    assert len(g.rules) == 2
    # whole-word: «зуме» (др. падеж) не заменяется — только точная форма «зум»
    assert g.apply("было в зум и гигаэм") == "было в Zoom и GigaAM"
    assert g.apply("было в зуме и гигаэм") == "было в зуме и GigaAM"


# ----------------------------------------------------------------------- vad
def test_vad_splits_two_bursts():
    x = np.concatenate([
        np.zeros(int(0.7 * SR), np.float32),
        _tone(440, 1.2),
        np.zeros(int(1.0 * SR), np.float32),
        _tone(1200, 1.5),
        np.zeros(int(0.5 * SR), np.float32),
    ])
    segs = split_speech(x, SR)
    assert len(segs) == 2
    (a0, a1), (b0, b1) = segs
    assert abs(a0 - 0.7) < 0.15 and abs(b0 - 2.9) < 0.25, segs
    assert b1 - b0 > 1.0


def test_has_speech():
    assert has_speech(_tone(440, 0.5), SR)
    assert not has_speech(np.zeros(SR, np.float32), SR)


# --------------------------------------------------------------------- asr
def test_recognize_offline_pipeline_with_timecodes_and_glossary():
    x = np.concatenate([
        _tone(440, 1.2),
        np.zeros(int(1.0 * SR), np.float32),
        _tone(1200, 1.5),
    ])
    eng = _engine()
    segs = eng.recognize(x, stream_id=STREAM_MIC)
    assert eng.backend.calls >= 2
    assert len(segs) == 2
    assert "GigaAM" in segs[0].text          # глоссарий применён
    assert "диаризация" in segs[1].text      # fuzzy поправлен
    assert segs[0].t0 == pytest.approx(0.0, abs=0.15)
    assert segs[1].t0 == pytest.approx(2.2, abs=0.3)
    assert segs[1].t1 <= len(x) / SR + 0.1


def test_merge_segments():
    segs = [RawSeg(STREAM_MIC, 0, 1, "раз"), RawSeg(STREAM_MIC, 1.3, 2, "два"),
            RawSeg(STREAM_MIC, 5, 6, "три")]
    m = merge_segments(segs, gap=0.6)
    assert len(m) == 2
    assert m[0].text == "раз два" and m[0].t1 == 2


def test_stream_mode_emits_on_pause():
    eng = _engine()
    out = []
    # 1.2 c речи (тон), затем 1 c тишины блоками по 0.5 c — ждём один RawSeg
    for i in range(3):
        c = Chunk16k(STREAM_SYS, i * 0.5, (i + 1) * 0.5, _tone(440, 0.5))
        r = eng.stream(c)
        if r:
            out.append(r)
    for i in range(3, 6):
        c = Chunk16k(STREAM_SYS, i * 0.5, (i + 1) * 0.5, np.zeros(int(0.5 * SR), np.float32))
        r = eng.stream(c)
        if r:
            out.append(r)
    assert len(out) == 1
    assert out[0].stream_id == STREAM_SYS
    assert "GigaAM" in out[0].text
    assert out[0].t0 == pytest.approx(0.0, abs=0.05)


def test_flush_returns_tail():
    eng = _engine()
    eng.stream(Chunk16k(STREAM_MIC, 0, 0.5, _tone(1200, 0.5)))
    tail = eng.flush()
    assert len(tail) == 1 and "диаризация" in tail[0].text


# ----------------------------------------------------------------- audio_io
def test_read_wav_resamples_to_16k(tmp_path):
    p = tmp_path / "a.wav"
    sr2 = 8000
    sig = (0.3 * np.sin(2 * np.pi * 300 * np.arange(sr2 * 2) / sr2)).astype(np.float32)
    with wave.open(str(p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr2)
        wf.writeframes((sig * 32767).astype(np.int16).tobytes())
    x = read_wav(p)
    assert abs(len(x) - 16000 * 2) <= 160
    spec = np.abs(np.fft.rfft(x))
    peak_hz = np.fft.rfftfreq(len(x), 1 / SR)[np.argmax(spec)]
    assert abs(peak_hz - 300) < 20


def test_chunk_iter():
    x = np.zeros(3500, np.float32)  # 3500/16000 = 0.21875 c -> 2 полных + хвост
    blocks = list(chunk_iter(x, SR, 100))
    assert len(blocks) == 3
    assert blocks[0][:2] == (0.0, 0.1)
    assert blocks[-1][0] == pytest.approx(0.2)
    assert blocks[-1][1] == pytest.approx(3500 / SR)
