"""M2. asr — обёртка над GigaAM (SSL-Conformer, SALS) + hotword-глоссарий.

Дизайн (см. SPEC.md):
  recognize(samples16k, offset=0.0) -> list[RawSeg]   — офлайн: VAD-окна -> модель
                                                        -> склейка -> глоссарий
  AsrEngine.stream(chunk: Chunk16k) -> RawSeg | None   — стриминг: буфер по hop,
                                                        пропуск тишины, распознание

Бэкенды модели (по приоритету, автодетект):
  1) gigaam.v3.ASR      (pip install gigaam; чекпойнты в model_dir)
  2) gigaam.am.AcousticModel (v2)
  3) faster-whisper     (если стоит и gigaam нет — fallback, медленнее)
  4) NullBackend        — заглушка для тестов пайплайна без весов

Модель загружается ЛЕНИВО и ЯВНО: `python -m app.download` качает веса один раз;
при первом recognize() бэкенд поднимается с понятным логом, без «магии».

Запуск проверки на WAV:  python -m app.asr path/to.wav [--glossary glossary.txt]
"""
from __future__ import annotations

import argparse
import logging
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .contracts import RawSeg, STREAM_MIC
from .glossary import Glossary
from .vad import split_speech

log = logging.getLogger("asr")

TARGET_SR = 16000


# ----------------------------------------------------------------------------
# Бэкенды
# ----------------------------------------------------------------------------
class Backend:
    name = "null"

    def load(self, model_dir: Path) -> None:  # pragma: no cover
        raise NotImplementedError

    def transcribe(self, x: np.ndarray, sr: int) -> str:  # pragma: no cover
        raise NotImplementedError


class GigaAMV3Backend(Backend):
    """GigaAM v3 SSL-Conformer ASR (SALSTI)."""
    name = "gigaam-v3"

    def __init__(self, device: str = "cpu"):
        self.device = device
        self.model = None

    def load(self, model_dir: Path) -> None:
        from gigaam.v3 import ASR  # type: ignore

        log.info("Загружаю GigaAM v3 (device=%s)...", self.device)
        self.model = ASR(device=self.device)
        log.info("GigaAM v3 готова.")

    def transcribe(self, x: np.ndarray, sr: int) -> str:
        # gigaam.v3 ожидает float32 mono @16k, numpy или torch
        out = self.model.recognize(x)
        if isinstance(out, (list, tuple)):
            return " ".join(str(s) for s in out).strip()
        return str(out).strip()


class GigaAMV2Backend(Backend):
    name = "gigaam-v2"

    def __init__(self, device: str = "cpu"):
        self.device = device
        self.model = None

    def load(self, model_dir: Path) -> None:
        from gigaam.am import AcousticModel  # type: ignore
        from gigaam.data import CT2LabelMapper  # type: ignore
        import sctk  # noqa: F401  (словарь произношений, нужен декодеру)

        ckpt = Path(model_dir) / "gigaam_v2_conformer_mwer_ctc.pt"
        log.info("Загружаю GigaAM v2 с %s ...", ckpt)
        label_mapper = CT2LabelMapper.from_pretrained()
        self.model = AcousticModel.from_pretrained(str(ckpt), label_mapper=label_mapper)
        log.info("GigaAM v2 готова.")

    def transcribe(self, x: np.ndarray, sr: int) -> str:
        out = self.model.recognize(x)
        if isinstance(out, (list, tuple)):
            out = out[0]
        return str(out.text if hasattr(out, "text") else out).strip()


class FasterWhisperBackend(Backend):
    """Fallback: медленнее (~30 c на CPU у пользователя), но работает везде."""
    name = "faster-whisper"

    def __init__(self, device: str = "cpu", model_size: str = "small"):
        self.device = device
        self.model_size = model_size
        self.model = None

    def load(self, model_dir: Path) -> None:
        from faster_whisper import WhisperModel  # type: ignore

        log.info("Загружаю faster-whisper '%s' (fallback, медленно)...", self.model_size)
        self.model = WhisperModel(self.model_size, device="cpu", compute_type="int8")

    def transcribe(self, x: np.ndarray, sr: int) -> str:
        segs, _ = self.model.transcribe(x, language="ru", vad_filter=False)
        return " ".join(s.text.strip() for s in segs).strip()


class NullBackend(Backend):
    """Заглушка для CI/тестов: 'текста нет', но пайплайн живой."""
    name = "null"

    def load(self, model_dir: Path) -> None:
        log.warning("ASR backend = NULL (модели не установлены). "
                    "Тексты будут пустыми; установите: pip install gigaam && "
                    "python -m app.download")

    def transcribe(self, x: np.ndarray, sr: int) -> str:
        return ""


def detect_backend(prefer: str = "auto", device: str = "cpu") -> Backend:
    if prefer != "auto":
        table = {"gigaam3": GigaAMV3Backend, "gigaam2": GigaAMV2Backend,
                 "whisper": FasterWhisperBackend, "null": NullBackend}
        if prefer not in table:
            raise ValueError(f"Неизвестный backend {prefer!r}: ждём {list(table)}")
        return table[prefer](device=device) if prefer != "null" else NullBackend()
    try:
        import gigaam.v3  # noqa: F401
        return GigaAMV3Backend(device=device)
    except Exception:
        pass
    try:
        import gigaam.am  # noqa: F401
        return GigaAMV2Backend(device=device)
    except Exception:
        pass
    try:
        import faster_whisper  # noqa: F401
        log.warning("gigaam не установлен — использую slower fallback faster-whisper")
        return FasterWhisperBackend(device=device)
    except Exception:
        pass
    return NullBackend()


# ----------------------------------------------------------------------------
# Нормализация текста + склейка сегментов
# ----------------------------------------------------------------------------
_WS_RE = re.compile(r"\s+")


def normalize_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def merge_segments(segs: list[RawSeg], gap: float = 0.6) -> list[RawSeg]:
    """Склеивает соседние сегменты одного потока, если пауза < gap сек."""
    out: list[RawSeg] = []
    for s in segs:
        if (out and s.stream_id == out[-1].stream_id
                and s.t0 - out[-1].t1 < gap and s.text and out[-1].text):
            out[-1].t1 = max(out[-1].t1, s.t1)
            out[-1].text = normalize_ws(out[-1].text + " " + s.text)
        else:
            out.append(s)
    return out


# ----------------------------------------------------------------------------
# Движок
# ----------------------------------------------------------------------------
@dataclass
class AsrEngine:
    backend: Backend = field(default_factory=lambda: NullBackend())
    glossary: Glossary = field(default_factory=Glossary)
    loaded: bool = False
    min_seg_sec: float = 0.35
    max_window_sec: float = 15.0
    merge_gap: float = 0.6
    _buf: dict = field(default_factory=dict, repr=False)   # stream_id -> buffer state
    _last_text: dict = field(default_factory=dict, repr=False)

    def ensure_loaded(self, model_dir: str | Path = "models") -> None:
        if not self.loaded:
            self.backend.load(Path(model_dir))
            self.loaded = True

    # ------------------------------------------------------------- offline
    def recognize(self, samples: np.ndarray, sr: int = TARGET_SR,
                  offset: float = 0.0, stream_id: str = STREAM_MIC) -> list[RawSeg]:
        """Полный файл/буфер -> список RawSeg с таймкодами и применённым глоссарием."""
        self.ensure_loaded()
        segs: list[RawSeg] = []
        for t0, t1 in split_speech(samples, sr, max_window_sec=self.max_window_sec):
            x = samples[int(t0 * sr):int(t1 * sr)]
            if len(x) < int(self.min_seg_sec * sr):
                continue
            try:
                text = normalize_ws(self.backend.transcribe(x, sr))
            except Exception as e:  # не роняем пайплайн на одном окне
                log.error("transcribe [%0.1f-%0.1f] упал: %s", t0, t1, e)
                continue
            if not text:
                continue
            text = self.glossary.apply(text)
            segs.append(RawSeg(stream_id=stream_id, t0=t0 + offset, t1=t1 + offset, text=text))
        return merge_segments(segs, gap=self.merge_gap)

    # ------------------------------------------------------------ streaming
    def stream(self, chunk) -> RawSeg | None:
        """Для живых Chunk16k из recorder: накапливаем речь, на паузе отдаём сегмент.

        Простая машина состояний на поток: silence -> speech; при паузе >=
        min_silence отправляем накопленный буфер в модель.
        """
        from .contracts import Chunk16k  # локально, чтобы не тянуть recorder

        st = self._buf.setdefault(chunk.stream_id, {"x": [], "t0": None, "sil": 0.0})
        is_speech = _rms(chunk.samples) > 10 ** (-38 / 20)
        if is_speech:
            if st["t0"] is None:
                st["t0"] = chunk.t0
            st["x"].append(chunk.samples)
            st["sil"] = 0.0
            return None
        if st["t0"] is None:
            return None  # тишина вне речи
        st["sil"] += chunk.t1 - chunk.t0
        if st["sil"] < 0.45:  # короткая пауза внутри реплики — копим дальше
            st["x"].append(chunk.samples)
            return None
        # пауза закончилась реплику
        x = np.concatenate(st["x"]) if st["x"] else np.zeros(0, np.float32)
        t0, t1 = st["t0"], chunk.t0
        st["x"], st["t0"], st["sil"] = [], None, 0.0
        if len(x) < int(self.min_seg_sec * TARGET_SR):
            return None
        self.ensure_loaded()
        try:
            text = normalize_ws(self.backend.transcribe(x, TARGET_SR))
        except Exception as e:
            log.error("stream transcribe failed: %s", e)
            return None
        if not text or text == self._last_text.get(chunk.stream_id):
            return None
        self._last_text[chunk.stream_id] = text
        text = self.glossary.apply(text)
        return RawSeg(stream_id=chunk.stream_id, t0=t0, t1=t1, text=text)

    def flush(self) -> list[RawSeg]:
        """Дописать хвост незакрытой реплики (при остановке записи)."""
        out = []
        for sid, st in self._buf.items():
            if st.get("t0") is not None and st["x"]:
                x = np.concatenate(st["x"])
                t0 = st["t0"]
                st["x"], st["t0"] = [], None
                self.ensure_loaded()
                try:
                    text = normalize_ws(self.backend.transcribe(x, TARGET_SR))
                except Exception:
                    continue
                if text:
                    out.append(RawSeg(stream_id=sid, t0=t0, t1=t0 + len(x) / TARGET_SR,
                                      text=self.glossary.apply(text)))
        return out


def _rms(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    return float(np.sqrt((x.astype(np.float64) ** 2).mean()))


# ----------------------------------------------------------------------------
# CLI: python -m app.asr file.wav
# ----------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="app.asr",
                                 description="Расшифровать WAV (16k mono) через GigaAM + глоссарий")
    ap.add_argument("wav", help="путь к wav-файлу")
    ap.add_argument("--backend", default="auto",
                    choices=["auto", "gigaam3", "gigaam2", "whisper", "null"])
    ap.add_argument("--glossary", default="glossary.txt")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--model-dir", default=None, help="каталог весов (для gigaam v2)")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    from .audio_io import read_wav

    eng = AsrEngine(backend=detect_backend(args.backend, args.device),
                    glossary=Glossary.from_file(args.glossary))
    if args.model_dir:
        eng.model_dir = args.model_dir
    x = read_wav(args.wav)
    print(f"[audio] {args.wav}: {len(x)/TARGET_SR:.1f} c @16k")
    segs = eng.recognize(x)
    if not segs:
        print("[result] пусто (бэкенд:", eng.backend.name, ")")
        return 0
    for s in segs:
        print(f"[{s.t0:7.2f} -> {s.t1:7.2f}] {s.text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
