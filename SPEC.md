# SPEC: call-transcribe — диаризация созвонов с таймкодами (GigaAM)

## Цель
Замена GigaAMGUI: стабильная запись 2 потоков (микрофон + системный звук),
стриминговая расшифровка GigaAM v3 (~0.6 c latency на CPU, против ~30 c у Whisper),
диаризация говорящих с таймкодами, hotword-глоссарий, простой оркестратор с UI.

## Ответ на «переписать на Rust»
Ядро GigaAM — PyTorch-модель; полностью на Rust её не перенести без потери
поддержки. Правильная схема: **Python-ядро** (recorder→asr→diarize→writer) +
тонкий UI. Rust-оболочка (Tauri) возможна позже, но не нужна для результата.

## Принципы
- Модули общаются ТОЛЬКО через очереди/файлы с фиксированными контрактами (см. ниже).
- Каждый модуль запускается и тестируется отдельно (`python -m module ...`).
- Никаких «магических» автозагрузок на первом же запуске: модели скачиваются
  явной командой `python -m app.download`, один раз, с прогрессом.
- Python 3.10+ (ядро модели — PyTorch; переписывать на Rust нельзя без потери
  поддержки GigaAM; Rust рассматривается только как опция для UI-оболочки позже).

## Архитектура (цепочка модулей)

```
[recorder] ──Chunk16k──> [asr] ──RawSeg──> [diarize] ──Utterance──> [writer]
     ^                      ^                  ^                       ^
     └──────────────── app/orchestrator.py (старт/стоп/настройки) ─────┘
                                app/config.toml
```

### Контракты данных (app/contracts.py)
| Тип                | Поля                                                        |
|--------------------|-------------------------------------------------------------|
| `Chunk16k`         | stream_id ("mic"/"sys"), t0, t1 (сек. от старта), samples np.float32[16000·N], mono |
| `RawSeg`           | stream_id, t0, t1, text                                      |
| `Utterance`        | speaker ("S1","S2",...), t0, t1, text, stream_id             |

Выходные артефакты (пути из конфига):
- `recordings/<stamp>_mic.wav`, `recordings/<stamp>_sys.wav` — исходные записи 16 кГц
- `transcripts/<stamp>.txt` — plain: `[mm:ss.mmm] S1: текст`
- `transcripts/<stamp>.json` — то же машиночитаемо
- `transcripts/<stamp>.srt` — субтитры

### Модули

**M1. recorder** (`app/recorder.py`) ✅ *пишем/тестируем сейчас*
- Двухпоточная запись: mic + loopback (системный звук).
- Backend-автодетект: WASAPI-loopback (sounddevice, Windows) → PulseAudio monitor
  (`parecord`, Linux) → PipeWire (`pw-record`) → fallback: mic-only + предупреждение.
- Выход: очередь `Chunk16k` (float32, mono, 16 кГц, блок = hop_ms) И WAV-запись
  обоих потоков в `recordings/`.
- Конфиг: имена устройств (подстроки), rate, block, hop, выходной формат.
- Тест без железа: синтетические тон-генераторы вместо PortAudio.

**M2. asr** (`app/asr.py`, `app/glossary.py`, `app/vad.py`, `app/audio_io.py`,
`app/download.py`) ✅ *готово, тесты зелёные*
- Бэкенды с автодетектом: gigaam.v3.ASR → gigaam v2 → faster-whisper (fallback)
  → NullBackend (тесты пайплайна без весов). Тесты гоняются на ToneBackend
  (фейковый ASR по доминирующему тону) — контракт проверяется без torch.
- API: `AsrEngine.recognize(samples16k) -> list[RawSeg]` (VAD-окна → модель →
  merge → глоссарий); `AsrEngine.stream(Chunk16k) -> RawSeg|None` для живых
  очередей recorder (машина состояний speech/pause, flush() на стопе).
- VAD: энергетический (`vad.py`), адаптивный порог, окна ≤15 c.
- Hotwords: `glossary.txt` (`вариант => канон`, whole-word замены + консервативный
  fuzzy по Левенштейну). Падежи не чиним — добавляйте форму в файл.
- Чтение WAV: `audio_io.read_wav` (любой sr/каналы → 16k mono float32).
- Явная загрузка весов: `python -m app.download [--check]`, HF_HOME=Model_dir.
- CLI проверки: `python -m app.asr recordings/x_mic.wav --glossary glossary.txt`
- Одна модель на оба потока; поток ≠ говорящий (диаризация решает M3).

**M3. diarize** (`app/diarize.py`)
- Сегменты RawSeg склеиваются по перекрытию времени между потоками;
  embedding-модель (например, pyannote/3D-Speaker/GigaAM embeddings) кластеризует
  голосовые сегменты в S1..Sn; таймкоды берутся из границ сегментов.
- Эвристика-фолбэк без тяжёлой модели: stream_id → спикер (mic=S1, sys=S2).

**M4. writer** (`app/writer.py`)
- Потребитель `Utterance`: txt/json/srt, аккуратное закрытие файлов при стопе.

**M5. orchestrator + UI** (`app/orchestrator.py`, `app/ui.py`)
- CLI: `run`, `devices`, `download`, `test`.
- UI: Tkinter (встроен в Python, ноль зависимостей, работает офлайн):
  старт/стоп, выбор устройств, путь к модели, hotwords, папки вывода, живой лог.
  (Опционально позже: CustomTkinter/Flet для «современного вида».)

**M6. config** (`app/config.py`, `config.toml`)
- Все пути/параметры: devices, out_dirs, model_path, hop_ms, glossary, language.

## План работ
1. **M1 recorder** — сегодня: код + автотест (синтетика) + CLI `devices`/`test`.
2. M6 config (мини-версия уже в M1) → M2 asr + download → проверка на реальном WAV.
3. M3 diarize (эвристика по потокам, затем embeddings) → M4 writer.
4. M5 UI, сборка в exe (PyInstaller) — только после стабильного ядра.
