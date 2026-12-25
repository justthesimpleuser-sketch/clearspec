"""Минимальный конфиг (M6, урезанная версия для M1). TOML через stdlib tomllib."""
from __future__ import annotations

import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    try:
        import tomli as tomllib  # type: ignore
    except ImportError:
        tomllib = None  # type: ignore

DEFAULT_PATH = Path("config.toml")


@dataclass
class RecorderConfig:
    mic_device: str = ""        # подстрока имени устройства; "" = default input
    sys_device: str = ""        # подстрока loopback-устройства; "" = авто
    sample_rate: int = 48000    # нативная частота захвата
    block_size: int = 960       # кадр буфера PortAudio (~20 мс @48k)
    hop_ms: int = 500           # размер блока на выход в очередь
    out_dir: str = "recordings"
    save_wav: bool = True


@dataclass
class PathsConfig:
    recordings_dir: str = "recordings"
    transcripts_dir: str = "transcripts"
    model_dir: str = "models"
    glossary_file: str = "glossary.txt"


@dataclass
class Config:
    recorder: RecorderConfig = field(default_factory=RecorderConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)

    @classmethod
    def load(cls, path: Path | str = DEFAULT_PATH) -> "Config":
        cfg = cls()
        p = Path(path)
        if not p.exists() or tomllib is None:
            return cfg
        raw = tomllib.loads(p.read_text(encoding="utf-8"))
        for sec_name, sec in (("recorder", cfg.recorder), ("paths", cfg.paths)):
            for k, v in raw.get(sec_name, {}).items():
                if hasattr(sec, k):
                    setattr(sec, k, v)
        return cfg

    def save(self, path: Path | str = DEFAULT_PATH) -> None:
        p = Path(path)
        lines = []
        for sec_name in ("recorder", "paths"):
            sec = getattr(self, sec_name)
            lines.append(f"[{sec_name}]")
            for k, v in asdict(sec).items():
                lines.append(f"{k} = {'true' if isinstance(v, bool) else repr(v)}")
            lines.append("")
        p.write_text("\n".join(lines), encoding="utf-8")
