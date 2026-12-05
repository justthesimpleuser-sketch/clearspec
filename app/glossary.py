"""M2.1 glossary — hotword-глоссарий для ASR (пост-обработка текста).

Формат файла глоссария (строки `вариант => канон`, либо просто `канон`):
    # комментарии
    ги гам => GigaAM
    гигаэм => GigaAM
    диаризация
    скайп => Skype

Две функции:
  - apply_replacements(text, rules)   — точные/регистронезависимые замены из файла;
  - fuzzy_fix(text, canonical_words)  — исправление частотных опечаток через
    близость по редакторскому расстоянию (для вариантов, не попавших в правила).

Модуль не зависит от torch/numpy — тестируется изолированно.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class GlossaryRule:
    variant: str          # как модель может написать (в нижнем регистре для матчинга)
    canonical: str        # как должно быть
    whole_word: bool = True


class Glossary:
    def __init__(self, rules: list[GlossaryRule] | None = None):
        self.rules = rules or []

    # ------------------------------------------------------------------ load
    @classmethod
    def from_file(cls, path: str | Path) -> "Glossary":
        p = Path(path)
        g = cls()
        if not p.exists():
            return g
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=>" in line:
                variant, canonical = [s.strip() for s in line.split("=>", 1)]
            else:
                variant = canonical = line
            if variant and canonical:
                g.rules.append(GlossaryRule(variant.lower(), canonical))
        return g

    @property
    def canonical_words(self) -> set[str]:
        return {r.canonical for r in self.rules}

    # ------------------------------------------------------------- transform
    def apply(self, text: str) -> str:
        """Точные замены правил, затем fuzzy-исправления."""
        out = apply_replacements(text, self.rules)
        out = fuzzy_fix(out, self.canonical_words)
        return out


_RULE_CACHE: dict[tuple[str, bool], re.Pattern] = {}


def _rule_pattern(rule: GlossaryRule) -> re.Pattern:
    key = (rule.variant, rule.whole_word)
    pat = _RULE_CACHE.get(key)
    if pat is None:
        esc = re.escape(rule.variant)
        if rule.whole_word:
            # границы слова с учётом кириллицы/латиницы/цифр
            esc = rf"(?<![\w\u0400-\u04FF]){esc}(?![\w\u0400-\u04FF])"
        pat = re.compile(esc, re.IGNORECASE | re.UNICODE)
        _RULE_CACHE[key] = pat
    return pat


def apply_replacements(text: str, rules: list[GlossaryRule]) -> str:
    """Замена вариантов на канонические формы (регистронезависимо, целые слова)."""
    for rule in rules:
        text = _rule_pattern(rule).sub(rule.canonical, text)
    return text


# --------------------------------------------------------------------- fuzzy
_WORD_RE = re.compile(r"[A-Za-zА-Яа-яЁё][\w\u0400-\u04FF\-']*", re.UNICODE)


def _edit_distance(a: str, b: str, max_d: int) -> int:
    """Ограниченный Левенштейн; возвращает max_d+1 если дальше."""
    if abs(len(a) - len(b)) > max_d:
        return max_d + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        row_min = i
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            d = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            cur.append(d)
            row_min = min(row_min, d)
        if row_min > max_d:
            return max_d + 1
        prev = cur
    return prev[-1]


def _max_dist(word_len: int) -> int:
    if word_len <= 4:
        return 1
    if word_len <= 8:
        return 2
    return 3


def fuzzy_fix(text: str, canonical_words: set[str] | list[str]) -> str:
    """Если слово близко (по Левенштейну) к канону из глоссария и НЕ равно ему
    и не похоже на обычное русское/английское слово (дистанция >= 2 от канона
    требует совпадения первых букв) — заменяем на канон.

    Консервативно: трогаем только слова той же длины ±1 и стартовой буквой.
    """
    canon = {w.lower(): w for w in canonical_words if w}
    if not canon:
        return text

    def repl(m: re.Match) -> str:
        w = m.group(0)
        lw = w.lower()
        if lw in canon:
            return canon[lw]  # нормализация регистра канона
        if len(lw) < 4:
            return w
        for cv, cw in canon.items():
            if abs(len(cv) - len(lw)) > 1:
                continue
            if cv[0] != lw[0]:
                continue
            if _edit_distance(lw, cv, _max_dist(len(cv))) <= _max_dist(len(cv)):
                # не «чиним» слово, которое само является частым (нет эвристики
                # частотности без корпуса) — но дистанция >=2 допускаем только
                # для длинных слов
                d = _edit_distance(lw, cv, 99)
                if len(cv) >= 7 or d <= 1:
                    return cw
        return w

    return _WORD_RE.sub(repl, text)
