"""Validér et datasæt: schema, dubletter og balance mellem klasser.

Brug:
    uv run python -m ft.data.validate data/test/testset.jsonl
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

from ft.data.io import iter_jsonl, utf8_console
from ft.schema import FIELD_NAMES, Hastighed, Kategori, LabeledExample

NEAR_DUP_THRESHOLD = 0.85
MIN_PER_KATEGORI = 15


@dataclass
class Report:
    n: int = 0
    errors: list[str] = field(default_factory=list)
    duplicate_ids: list[str] = field(default_factory=list)
    duplicate_texts: list[tuple[str, str]] = field(default_factory=list)
    near_duplicates: list[tuple[str, str, float]] = field(default_factory=list)
    kategori: Counter = field(default_factory=Counter)
    hastighed: Counter = field(default_factory=Counter)
    felt_udfyldt: Counter = field(default_factory=Counter)
    kilde: Counter = field(default_factory=Counter)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not (self.errors or self.duplicate_ids or self.duplicate_texts)

    def format(self) -> str:
        lines = [f"Eksempler: {self.n}"]
        lines.append("Kategori:  " + _fmt(self.kategori, [k.value for k in Kategori], self.n))
        lines.append("Hastighed: " + _fmt(self.hastighed, [h.value for h in Hastighed], self.n))
        lines.append("Felt udfyldt: " + _fmt(self.felt_udfyldt, list(FIELD_NAMES), self.n))
        lines.append("Kilde: " + ", ".join(f"{k}={v}" for k, v in self.kilde.items()))
        for title, items in [
            ("Schema-fejl", self.errors),
            ("Dubletter (id)", self.duplicate_ids),
            ("Dubletter (tekst)", [f"{a} = {b}" for a, b in self.duplicate_texts]),
            ("Næsten-dubletter", [f"{a} ~ {b} ({s:.2f})" for a, b, s in self.near_duplicates]),
            ("Advarsler", self.warnings),
        ]:
            if items:
                lines.append(f"\n{title} ({len(items)}):")
                lines.extend(f"  {x}" for x in items[:50])
        lines.append("\nOK" if self.ok else "\nFEJL")
        return "\n".join(lines)


def _fmt(counter: Counter, keys: list[str], n: int) -> str:
    return "  ".join(f"{k}={counter.get(k, 0)} ({counter.get(k, 0) / max(n, 1):.0%})" for k in keys)


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\wæøå ]", " ", text.lower())).strip()


def shingles(text: str, k: int = 5) -> set[str]:
    words = normalize_text(text).split()
    if len(words) < k:
        return {" ".join(words)}
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def validate_examples(path: Path) -> tuple[Report, list[LabeledExample]]:
    report = Report()
    examples: list[LabeledExample] = []
    for lineno, obj in iter_jsonl(path):
        try:
            examples.append(LabeledExample.model_validate(obj))
        except ValidationError as e:
            first = e.errors()[0]
            loc = ".".join(str(x) for x in first["loc"])
            report.errors.append(f"linje {lineno} ({obj.get('id', '?')}): {loc}: {first['msg']}")
    report.n = len(examples)

    ids = Counter(ex.id for ex in examples)
    report.duplicate_ids = sorted(i for i, c in ids.items() if c > 1)

    seen: dict[str, str] = {}
    for ex in examples:
        key = normalize_text(ex.email.tekst)
        if key in seen:
            report.duplicate_texts.append((seen[key], ex.id))
        else:
            seen[key] = ex.id

    # Grov næsten-dublet-kontrol (O(n²), fint op til nogle tusinde eksempler).
    # Fase 3 bruger embeddings til overlap mellem træningsdata og testsæt.
    sh = [(ex.id, shingles(ex.email.tekst)) for ex in examples]
    for i in range(len(sh)):
        for j in range(i + 1, len(sh)):
            s = jaccard(sh[i][1], sh[j][1])
            if NEAR_DUP_THRESHOLD <= s < 1.0:
                report.near_duplicates.append((sh[i][0], sh[j][0], s))

    for ex in examples:
        report.kategori[ex.label.kategori.value] += 1
        report.hastighed[ex.label.hastighed.value] += 1
        report.kilde[ex.kilde] += 1
        for name in FIELD_NAMES:
            if getattr(ex.label.felter, name) is not None:
                report.felt_udfyldt[name] += 1

    for k in Kategori:
        if report.kategori.get(k.value, 0) < MIN_PER_KATEGORI:
            report.warnings.append(
                f"kategori '{k.value}' har kun {report.kategori.get(k.value, 0)} eksempler "
                f"(< {MIN_PER_KATEGORI}); F1 for den bliver usikker"
            )
    return report, examples


def main() -> None:
    utf8_console()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("path", type=Path)
    a = p.parse_args()
    if not a.path.exists():
        sys.exit(f"Filen findes ikke: {a.path}")
    report, _ = validate_examples(a.path)
    print(report.format())
    sys.exit(0 if report.ok else 1)


if __name__ == "__main__":
    main()
