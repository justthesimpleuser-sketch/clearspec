"""M2.4 download — явная загрузка моделей ОДИН РАЗ, с прогрессом.

Принцип из SPEC: никаких скрытых автозагрузок при первом запуске приложения.

    python -m app.download              # всё нужное (gigaam v3 ASR + зависимости)
    python -m app.download --check      # что уже скачано
    pip install gigaam                  # сама библиотека (легковесная обёртка),
                                        # веса тянет huggingface_hub при загрузке модели

Что качается:
  - GigaAM v3 SSL-Conformer ASR (~1.5 ГБ fp32 / меньше в инфе) — через gigaam.v3.ASR()
  - словарь sctk (для v2-декодера, если используется)
Все артефакты — в кэш HuggingFace (по умолчанию ~/.cache/huggingface);
в config.toml можно задать model_dir и env HF_HOME, чтобы не тащить в C:.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def _set_hf_home(model_dir: Path) -> None:
    """Класть веса в наш model_dir, а не в дефолтный кэш."""
    model_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(model_dir.resolve()))
    print(f"[hf] HF_HOME={os.environ['HF_HOME']}")


def check(model_dir: Path) -> int:
    hf = Path(os.environ.get("HF_HOME", model_dir))
    found = []
    for sub in hf.rglob("*"):
        if sub.is_file() and sub.stat().st_size > 10_000_000:  # >10 МБ = веса
            found.append(sub)
    if found:
        print("[check] найдены файлы весов:")
        for f in found[:10]:
            print(f"   {f}  ({f.stat().st_size/1e6:.0f} МБ)")
        return 0
    print("[check] весов не найдено. Запустите: python -m app.download")
    return 1


def download(model_dir: Path, backend: str = "auto") -> int:
    _set_hf_home(model_dir)
    try:
        import gigaam  # noqa: F401
    except ImportError:
        print("[err] Библиотека gigaam не установлена.\n"
              "      Выполните один раз:  pip install gigaam\n"
              "      (зависимости: torch, transformers — ставятся автоматически)")
        return 2

    if backend in ("auto", "v3"):
        print("[dl] Загружаю GigaAM v3 SSL-Conformer (это ~1-2 ГБ, один раз)...")
        try:
            from gigaam.v3 import ASR
            ASR(device="cpu")          # триггерит загрузку чекпойнта в HF_HOME
            print("[ok] GigaAM v3 готова, веса в", os.environ["HF_HOME"])
        except Exception as e:
            print(f"[err] v3: {e}")
            if backend == "v3":
                return 3
    if backend in ("v2",):
        print("[dl] GigaAM v2: pip install sctk, затем повторите --backend v2")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="app.download")
    ap.add_argument("--model-dir", default="models")
    ap.add_argument("--backend", default="auto", choices=["auto", "v3", "v2"])
    ap.add_argument("--check", action="store_true", help="только показать, что скачано")
    args = ap.parse_args(argv)
    d = Path(args.model_dir)
    return check(d) if args.check else download(d, args.backend)


if __name__ == "__main__":
    sys.exit(main())
