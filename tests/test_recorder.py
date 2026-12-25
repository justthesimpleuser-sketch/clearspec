"""Юнит-тесты M1 recorder (без аудио-железа). Запуск: python -m pytest tests/ или напрямую."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from app.recorder import Resampler, SynthSource, DualRecorder, CapturePlan
from app.config import RecorderConfig
from app.contracts import STREAM_MIC, STREAM_SYS


def test_resampler_48_to_16():
    r = Resampler(48000, 16000)
    t = np.arange(4800 * 3) / 48000.0
    x = (0.5 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    out = np.concatenate([r.process(x[i:i + 480]) for i in range(0, len(x), 480)])
    assert abs(len(out) - 4800) <= 1, len(out)   # 3 c @48k -> 3*1600 samples
    dom = np.argmax(np.abs(np.fft.rfft(out[:4800]))) * 16000 / 4800
    assert abs(dom - 1000) < 5, dom


def test_resampler_generic_44100_to_16000():
    r = Resampler(44100, 16000)
    dur = 1.0
    t = np.arange(44100) / 44100.0
    x = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    out = np.concatenate([r.process(x[i:i + 512]) for i in range(0, len(x), 512)])
    assert abs(len(out) - 16000) <= 32, len(out)   # хвост <1 блока не интерполируется
    dom = np.argmax(np.abs(np.fft.rfft(out))) * 16000 / len(out)
    assert abs(dom - 440) < 10, dom


def test_dual_recorder_pipeline(tmpdir="recordings/_pytest"):
    rcfg = RecorderConfig(hop_ms=250, save_wav=True)
    plan = CapturePlan(lambda: SynthSource(440, duration_s=1.0),
                       lambda: SynthSource(1200, duration_s=1.0), ["test"])
    rec = DualRecorder(plan, rcfg, out_dir=tmpdir, session="pytest")
    rec.start()
    got = {STREAM_MIC: [], STREAM_SYS: []}
    t_end = time.monotonic() + 5
    while time.monotonic() < t_end and not (len(got[STREAM_MIC]) >= 4 and len(got[STREAM_SYS]) >= 4):
        try:
            c = rec.chunks.get(timeout=0.2)
            got[c.stream_id].append(c)
        except Exception:
            pass
    rec.stop()
    for sid, expect_f in ((STREAM_MIC, 440), (STREAM_SYS, 1200)):
        lst = got[sid]
        assert len(lst) >= 4, (sid, len(lst))
        assert all(len(c.samples) == 4000 for c in lst)          # 250 ms @16k
        assert lst[0].t0 == 0.0 and abs(lst[-1].t1 - 0.25 * len(lst)) < 1e-6
        f = np.argmax(np.abs(np.fft.rfft(lst[0].samples))) * 16000 / len(lst[0].samples)
        assert abs(f - expect_f) < 60, (sid, f)
        wav = Path(tmpdir) / f"pytest_{sid}.wav"
        assert wav.exists() and wav.stat().st_size > 1000
    print("pipeline OK")


if __name__ == "__main__":
    test_resampler_48_to_16(); print("resample 48k->16k OK")
    test_resampler_generic_44100_to_16000(); print("resample 44.1k->16k OK")
    test_dual_recorder_pipeline(); print("ALL TESTS PASS")
