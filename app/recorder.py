"""M1. recorder — двухпоточная запись (микрофон + системный звук/loopback).

Выход модуля:
  1) очередь queue.Queue[Chunk16k]  — блоки 16 кГц mono float32 для ASR;
  2) WAV-файлы записей в recordings/<stamp>_{mic,sys}.wav (16 кГц mono int16);
  3) manifest.json рядом с WAV (параметры сессии) — для последующей офлайн-обработки.

Бэкенды захвата выбираются автоматически:
  - Windows: sounddevice/WASAPI loopback (device.api >= wasapi_loopback)
  - Linux/PipeWire: pw-record; Linux/PulseAudio: parecord (subprocess-стримы)
  - fallback: только микрофон (с явным предупреждением)

Модуль тестируется без железа: source_factory можно подменить на
SynthSource (синтетические тоны) — см. tests/test_recorder.py и CLI `--selftest`.

Запуск из-под корня проекта:  python -m app.recorder --help
"""
from __future__ import annotations

import argparse
import json
import queue
import shutil
import subprocess
import threading
import time
import wave
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .config import Config, RecorderConfig
from .contracts import Chunk16k, STREAM_MIC, STREAM_SYS

TARGET_SR = 16000


# ----------------------------------------------------------------------------
# Ресэмплер: целочисленные кратные (48k->16k) через скользящее среднее,
# произвольные — линейной интерполяцией. Точность таймкодов ±1 семпл.
# ----------------------------------------------------------------------------
class Resampler:
    def __init__(self, src_sr: int, dst_sr: int = TARGET_SR):
        self.src_sr, self.dst_sr = src_sr, dst_sr
        self.ratio = src_sr / dst_sr
        self._consumed = 0         # сколько входных сэмплов пройдено (глобальная позиция)
        self._prev_tail = np.zeros(0, dtype=np.float32)
        self._x_prev = None        # последний отсчёт прошлого вызова (для интерполяции)

    def process(self, x: np.ndarray) -> np.ndarray:
        if self.src_sr == self.dst_sr:
            return x.astype(np.float32, copy=True)
        x = x.astype(np.float32, copy=False)
        if self.src_sr % self.dst_sr == 0:  # decimation by integer k
            buf = np.concatenate([self._prev_tail, x]) if self._prev_tail.size else x
            n = len(buf) // (self.src_sr // self.dst_sr) * (self.src_sr // self.dst_sr)
            out = buf[:n].reshape(-1, self.src_sr // self.dst_sr).mean(axis=1)
            self._prev_tail = buf[n:].copy()
            return out
        # generic linear interpolation, continuous across calls.
        # Глобальный входной индекс g: x этого блока покрывает [start, start+len(x)),
        # где start = self._consumed. Выходной отсчёт j соответствует позиции j*ratio.
        if len(x) == 0:
            return np.zeros(0, dtype=np.float32)
        start = int(self._consumed)
        if start == 0:
            ext = np.concatenate(([float(x[0])], x))     # дублируем первый: ext[i] ~ глоб. i-1..i
            base = -1                                    # ext[k] <-> глобальный индекс base+k
        else:
            ext = np.concatenate(([self._x_prev], x))    # ext[k] <-> глобальный индекс start-1+k
            base = start - 1
        # допустимые выходные индексы j: позиция p=j*ratio внутри [base+1, base+len(ext)-1]
        j_lo = int(np.ceil((base + 1) / self.ratio)) if start == 0 else \
               int(np.ceil(max(base + 1, start) / self.ratio))
        j_hi = int(np.floor((base + len(ext) - 1) / self.ratio))
        n_out = max(0, j_hi - j_lo + 1)
        pos = (j_lo + np.arange(n_out, dtype=np.float64)) * self.ratio
        k = np.floor(pos - base).astype(np.int64)
        frac = pos - base - k
        kk = np.clip(k, 0, len(ext) - 2)
        out = ext[kk] * (1 - frac) + ext[kk + 1] * frac
        self._consumed = start + len(x)
        self._x_prev = float(x[-1])
        return out.astype(np.float32)


# ----------------------------------------------------------------------------
# Источники аудио. Единый интерфейс: start()/read_block()->np.float32|None/stop()
# read_block возвращает ~block_size отсчётов нативной частоты (или меньше).
# ----------------------------------------------------------------------------
class SourceBackend:
    name = "base"

    def start(self) -> None: ...
    def read_block(self, timeout: float = 1.0) -> Optional[np.ndarray]: ...
    def stop(self) -> None: ...


class SounddeviceSource(SourceBackend):
    """Запись через PortAudio/sounddevice (blocking read)."""

    def __init__(self, device, sample_rate: int, blocksize: int, channels: int = 1):
        import sounddevice as sd
        self._sd = sd
        self.device = device
        self.sample_rate = sample_rate
        self.blocksize = blocksize
        self.channels = channels
        self._q: queue.Queue = queue.Queue()
        self._stream = None

    def _cb(self, indata, frames, t, status):  # noqa: ANN001
        self._q.put(indata[:, :self.channels].copy())

    def start(self) -> None:
        self._stream = self._sd.InputStream(
            samplerate=self.sample_rate, blocksize=self.blocksize, channels=self.channels,
            dtype="float32", device=self.device, callback=self._cb)
        self._stream.start()

    def read_block(self, timeout: float = 1.0):
        try:
            blk = self._q.get(timeout=timeout)
        except queue.Empty:
            return None
        # downmix to mono
        return blk.reshape(-1, self.channels).mean(axis=1).astype(np.float32)

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop(); self._stream.close()
            except Exception:
                pass
            self._stream = None


class SubprocessRawSource(SourceBackend):
    """Читает PCM f32le 16k mono из stdout команды (pw-record/parecord)."""

    def __init__(self, cmd: list[str], sample_rate: int = TARGET_SR, block_samples: int = 800):
        self.cmd = cmd
        self.sample_rate = sample_rate
        self.block_bytes = block_samples * 4
        self._proc: Optional[subprocess.Popen] = None

    def start(self) -> None:
        self._proc = subprocess.Popen(self.cmd, stdout=subprocess.PIPE,
                                      stderr=subprocess.DEVNULL, bufsize=self.block_bytes * 4)

    def read_block(self, timeout: float = 1.0):
        assert self._proc and self._proc.stdout
        out = b""
        deadline = time.monotonic() + timeout
        while len(out) < self.block_bytes:
            chunk = self._proc.stdout.read(self.block_bytes - len(out))
            if not chunk:
                break
            out += chunk
            if time.monotonic() > deadline:
                break
        if not out:
            return None
        return np.frombuffer(out, dtype="<f4").astype(np.float32)

    def stop(self) -> None:
        if self._proc:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            self._proc = None


class SynthSource(SourceBackend):
    """Тестовый источник: тон заданной частоты, real_time=False — генерирует быстро."""

    def __init__(self, freq: float, sample_rate: int = TARGET_SR,
                 block_samples: int = 800, duration_s: float = 3.0, amplitude: float = 0.3):
        self.sample_rate, self.bs, self.amp = sample_rate, block_samples, amplitude
        self.total = int(duration_s * sample_rate)
        self.freq = freq
        self._i = 0

    def start(self) -> None:
        self._t0 = time.monotonic()

    def read_block(self, timeout: float = 1.0):
        if self._i >= self.total:
            return None
        n = min(self.bs, self.total - self._i)
        t = (np.arange(self._i, self._i + n) / self.sample_rate)
        self._i += n
        return (self.amp * np.sin(2 * np.pi * self.freq * t)).astype(np.float32)

    def stop(self) -> None: ...


# ----------------------------------------------------------------------------
# Device discovery / backend selection
# ----------------------------------------------------------------------------
@dataclass
class CapturePlan:
    mic_factory: Callable[[], SourceBackend]
    sys_factory: Optional[Callable[[], SourceBackend]]
    notes: list[str]


def list_devices() -> list[dict]:
    try:
        import sounddevice as sd
        devs = sd.query_devices()
    except OSError:  # libportaudio отсутствует
        return []
    out = []
    for i, d in enumerate(devs):
        out.append({"index": i, "name": d["name"], "api": d["hostapi"],
                    "in": d["max_input_channels"] > 0, "out": d["max_output_channels"] > 0,
                    "default": (i == sd.default.device[0]) or (i == sd.default.device[1])})
    return out


def _find_sd_device(cfg_dev: str, kind: str):
    """kind: 'input' | 'loopback'. Возвращает (device, native_sr, note)."""
    import sounddevice as sd
    infos = sd.query_devices()
    cands = []
    for i, d in enumerate(infos):
        if kind == "input" and d["max_input_channels"] < 1:
            continue
        if kind == "loopback":
            # sounddevice >=0.5: строка 'loopback' в имени WASAPI-устройства
            if "loopback" not in d["name"].lower():
                continue
        low = d["name"].lower()
        if cfg_dev and cfg_dev.lower() not in low:
            continue
        cands.append((i, d))
    if not cands:
        raise LookupError(f"sounddevice: нет устройств для '{kind}' по фильтру '{cfg_dev}'")
    i, d = cands[0]
    return i, int(d["default_samplerate"])


def build_plan(cfg: RecorderConfig) -> CapturePlan:
    """Автовыбор бэкенда под текущую ОС. Возвращает фабрики источников."""
    import platform
    notes: list[str] = []
    system = platform.system()

    if system == "Windows":
        def mic_f():
            dev, sr = _find_sd_device(cfg.mic_device, "input")
            notes.append(f"mic: sounddevice dev#{dev} @ {sr}")
            return SounddeviceSource(dev, sr, cfg.block_size)

        def sys_f():
            try:
                dev, sr = _find_sd_device(cfg.sys_device, "loopback")
            except LookupError:
                # modern sounddevice: WASAPI loopback через special device id
                import sounddevice as sd
                loop = [i for i, d in enumerate(sd.query_devices())
                        if "Loopback" in d["name"]]
                if not loop:
                    raise
                dev, sr = loop[0], int(sd.query_devices(loop[0])["default_samplerate"])
            notes.append(f"sys: WASAPI loopback dev#{dev} @ {sr}")
            return SounddeviceSource(dev, sr, cfg.block_size)
        return CapturePlan(mic_f, sys_f, notes)

    # Linux
    mic_cmd = None
    if shutil.which("pw-record"):
        mic_cmd = ["pw-record", "--rate", str(TARGET_SR), "--format", "f32", "-"]
        notes.append("mic: pw-record (PipeWire)")
    elif shutil.which("parecord"):
        mic_cmd = ["parecord", "--format=float32le", "--rate", str(TARGET_SR),
                   "--channels=1", "--raw", "--file-format=raw"]
        notes.append("mic: parecord (PulseAudio default source)")
    if shutil.which("pw-record"):
        sys_name = cfg.sys_device or "@DEFAULT@.monitor"
        sys_cmd = ["pw-record", sys_name, "--rate", str(TARGET_SR), "--format", "f32", "-"] \
            if sys_name != "@DEFAULT@.monitor" else \
            ["pw-record", "--rate", str(TARGET_SR), "--format", "f32", "-",
             ]  # NOTE: для monitor укажите имя узла в config [recorder].sys_device
        if sys_name != "@DEFAULT@.monitor":
            notes.append(f"sys: pw-record {sys_name}")
        else:
            notes.append("sys: не задан [recorder].sys_device (имя *.monitor) — mic-only")
            sys_cmd = None
    elif shutil.which("parecord"):
        sys_cmd = ["parecord", cfg.sys_device or "@DEFAULT_MONITOR@",
                   "--format=float32le", "--rate", str(TARGET_SR), "--channels=1",
                   "--raw", "--file-format=raw"] if cfg.sys_device else None
        notes.append("sys: задайте [recorder].sys_device=<имя>.monitor (PulseAudio)"
                      if sys_cmd is None else f"sys: parecord {cfg.sys_device}")
    else:
        sys_cmd = None

    def mic_f_lin():
        if mic_cmd:
            return SubprocessRawSource(mic_cmd)
        dev, sr = _find_sd_device(cfg.mic_device, "input")
        notes.append(f"mic: sounddevice dev#{dev} @ {sr}")
        return SounddeviceSource(dev, sr, cfg.block_size)

    sys_f_lin = (lambda: SubprocessRawSource(sys_cmd)) if sys_cmd else None
    if sys_f_lin is None:
        notes.append("ВНИМАНИЕ: системный поток недоступен — запись только с микрофона")
    return CapturePlan(mic_f_lin, sys_f_lin, notes)


# ----------------------------------------------------------------------------
# Оркестратор записи
# ----------------------------------------------------------------------------
class DualRecorder:
    def __init__(self, plan: CapturePlan, rcfg: RecorderConfig,
                 out_dir: Path | str = "recordings", session: Optional[str] = None):
        self.plan, self.rcfg = plan, rcfg
        self.out_dir = Path(out_dir)
        self.session = session or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.chunks: queue.Queue[Chunk16k] = queue.Queue(maxsize=1000)
        self._threads: list[threading.Thread] = []
        self._sources: dict[str, SourceBackend] = {}
        self._stop = threading.Event()
        self._writers: dict[str, wave.Wave_write] = {}
        self.stats = {STREAM_MIC: 0, STREAM_SYS: 0}
        self.started_at: float = 0.0
        self.notes = plan.notes

    # -- WAV writer ----------------------------------------------------------
    def _open_wav(self, stream_id: str) -> None:
        if not self.rcfg.save_wav:
            return
        self.out_dir.mkdir(parents=True, exist_ok=True)
        w = wave.open(str(self.out_dir / f"{self.session}_{stream_id}.wav"), "wb")
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(TARGET_SR)
        self._writers[stream_id] = w

    # -- worker per stream ---------------------------------------------------
    def _run_stream(self, stream_id: str, factory: Callable[[], SourceBackend]) -> None:
        hop = max(1, int(TARGET_SR * self.rcfg.hop_ms / 1000))
        src = factory()
        self._sources[stream_id] = src
        native_sr = getattr(src, "sample_rate", TARGET_SR)
        res = Resampler(native_sr)
        acc = np.zeros(0, dtype=np.float32)
        t_cursor = 0.0  # секунды записанного аудио (по семплам 16k — точно)
        src.start()
        while not self._stop.is_set():
            blk = src.read_block(timeout=0.5)
            if blk is None:
                continue
            out = res.process(blk)
            if len(out) == 0:
                continue
            acc = np.concatenate([acc, out])
            while len(acc) >= hop:
                piece, acc = acc[:hop], acc[hop:]
                t0, t1 = t_cursor, t_cursor + hop / TARGET_SR
                t_cursor = t1
                self.stats[stream_id] += 1
                if stream_id in self._writers:
                    pcm = (np.clip(piece, -1, 1) * 32767).astype("<i2")
                    self._writers[stream_id].writeframes(pcm.tobytes())
                try:
                    self.chunks.put_nowait(Chunk16k(stream_id, round(t0, 6),
                                                    round(t1, 6), piece))
                except queue.Full:
                    self.stats["dropped"] = self.stats.get("dropped", 0) + 1
        src.stop()

    # -- lifecycle -------------------------------------------------------------
    def start(self) -> None:
        self.started_at = time.monotonic()
        self._open_wav(STREAM_MIC)
        streams = [(STREAM_MIC, self.plan.mic_factory)]
        if self.plan.sys_factory is not None:
            streams.append((STREAM_SYS, self.plan.sys_factory))
            self._open_wav(STREAM_SYS)
        for sid, fac in streams:
            th = threading.Thread(target=self._run_stream, args=(sid, fac),
                                  name=f"rec-{sid}", daemon=True)
            self._threads.append(th)
            th.start()

    def stop(self) -> dict:
        self._stop.set()
        for th in self._threads:
            th.join(timeout=3)
        for w in self._writers.values():
            w.close()
        self._writers.clear()
        dur = time.monotonic() - self.started_at
        manifest = {"session": self.session, "duration_wall_s": round(dur, 3),
                    "hop_ms": self.rcfg.hop_ms, "target_sr": TARGET_SR,
                    "chunks": dict(self.stats), "notes": self.notes,
                    "files": sorted(p.name for p in self.out_dir.glob(f"{self.session}_*.wav"))}
        if self.rcfg.save_wav and self.out_dir.exists():
            (self.out_dir / f"{self.session}_manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        return manifest


# ----------------------------------------------------------------------------
# Selftest / CLI
# ----------------------------------------------------------------------------
def selftest(hop_ms: int = 500, seconds: float = 2.0) -> int:
    """Прогон без железа: два синтетических тона -> очередь + WAV."""
    plan = CapturePlan(
        mic_factory=lambda: SynthSource(440.0, duration_s=seconds),
        sys_factory=lambda: SynthSource(1200.0, duration_s=seconds),
        notes=["selftest: synthetic sources"])
    rcfg = RecorderConfig(hop_ms=hop_ms, save_wav=True, out_dir="recordings/_selftest")
    rec = DualRecorder(plan, rcfg, out_dir=rcfg.out_dir, session="selftest")
    rec.start()
    got = {STREAM_MIC: [], STREAM_SYS: []}
    t_end = time.monotonic() + seconds + 2
    while time.monotonic() < t_end and len(got[STREAM_SYS]) < int(seconds * 1000 / hop_ms):
        try:
            c = rec.chunks.get(timeout=0.3)
            got[c.stream_id].append(c)
        except queue.Empty:
            continue
    manifest = rec.stop()
    ok = True
    for sid, lst in got.items():
        n_expect = int(seconds * 1000 / hop_ms)
        lens_ok = all(len(c.samples) == int(TARGET_SR * hop_ms / 1000) for c in lst)
        ts_ok = lst and abs(lst[-1].t1 - len(lst) * hop_ms / 1000) < 1e-6
        # проверка частоты: FFT первого блока
        dom = np.argmax(np.abs(np.fft.rfft(lst[0].samples))) * TARGET_SR / len(lst[0].samples) if lst else 0
        expect_f = 440 if sid == STREAM_MIC else 1200
        f_ok = lst and abs(dom - expect_f) < 60
        wav = Path(rcfg.out_dir) / f"selftest_{sid}.wav"
        wav_ok = wav.exists() and wav.stat().st_size > 0
        print(f"[{sid}] chunks={len(lst)}/{n_expect} len_ok={lens_ok} ts_ok={ts_ok} "
              f"freq={dom:.0f}Hz(exp {expect_f}) fft_ok={f_ok} wav={wav.name}:{wav_ok}")
        ok &= lens_ok and ts_ok and f_ok and wav_ok and len(lst) >= n_expect - 1
    print("manifest:", json.dumps(manifest["chunks"]))
    print("SELFTEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(prog="app.recorder", description="M1: dual-stream recorder")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("devices", help="список доступных устройств захвата")
    sub.add_parser("selftest", help="прогон без микрофона (синтетика)")
    run = sub.add_parser("run", help="реальная запись N секунд")
    run.add_argument("--seconds", type=float, default=10)
    run.add_argument("--config", default="config.toml")
    args = ap.parse_args()

    if args.cmd == "devices":
        devs = list_devices()
        if not devs:
            print("PortAudio/устройства не найдены. На Linux для системного звука "
                  "используйте PipeWire(pw-record)/PulseAudio(parecord).")
        for d in devs:
            mark = "*" if d["default"] else " "
            print(f"{mark}[{d['index']:>2}] {'IN ' if d['in'] else '   '}{'OUT' if d['out'] else '    '} "
                  f"{d['name']} ({d['api']})")
        return 0
    if args.cmd == "run":
        cfg = Config.load(args.config)
        plan = build_plan(cfg.recorder)
        for n in plan.notes:
            print("-", n)
        rec = DualRecorder(plan, cfg.recorder, out_dir=cfg.paths.recordings_dir)
        rec.start()
        print(f"Идёт запись {args.seconds} c... (сессия {rec.session})")
        consumed = 0
        t_end = time.monotonic() + args.seconds
        while time.monotonic() < t_end:
            try:
                c = rec.chunks.get(timeout=0.5)
                consumed += 1
                rms = float(np.sqrt(np.mean(c.samples ** 2)))
                if consumed % 10 == 0:
                    print(f"chunk {c.stream_id} [{c.t0:7.3f}->{c.t1:7.3f}] rms={rms:.4f}")
            except queue.Empty:
                continue
        manifest = rec.stop()
        print("consumed chunks:", consumed)
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return 0
    return selftest()


if __name__ == "__main__":
    raise SystemExit(main())
