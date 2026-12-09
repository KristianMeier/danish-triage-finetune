"""Metrikker for triage: makro-F1, F1 pr. felt, gyldig JSON, latency og pris.

Regler:
- En manglende eller ugyldig forudsigelse tæller som forkert (falsk negativ for den rigtige klasse).
- Makro-F1 er gennemsnittet over alle klasser i guld eller forudsigelser.
- Felter: sand positiv, når guld har en værdi, og modellen giver samme værdi. En forkert værdi
  tæller både som falsk positiv og falsk negativ. Null mod null tæller ikke med.
- Id'er sammenlignes uden store/små bogstaver, mellemrum og tegn ("K-10293" = "k10293").
  Beløb skal stemme inden for 1 øre. Datoer skal være ens.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from datetime import date
from typing import Any

from ft.schema import FIELD_NAMES, Hastighed, Kategori

KATEGORIER = [k.value for k in Kategori]
HASTIGHEDER = [h.value for h in Hastighed]


def _f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def classification_report(
    gold: Sequence[str], pred: Sequence[str | None], labels: Sequence[str]
) -> dict[str, Any]:
    if len(gold) != len(pred):
        raise ValueError("gold og pred har forskellig længde")
    per_label: dict[str, dict[str, float]] = {}
    present = [lab for lab in labels if lab in set(gold) or lab in set(pred)]
    for lab in present:
        tp = sum(g == lab and p == lab for g, p in zip(gold, pred, strict=True))
        fp = sum(g != lab and p == lab for g, p in zip(gold, pred, strict=True))
        fn = sum(g == lab and p != lab for g, p in zip(gold, pred, strict=True))
        pr, rc, f1 = _f1(tp, fp, fn)
        per_label[lab] = {"precision": pr, "recall": rc, "f1": f1, "support": tp + fn}
    macro = sum(v["f1"] for v in per_label.values()) / len(per_label) if per_label else 0.0
    accuracy = sum(g == p for g, p in zip(gold, pred, strict=True)) / len(gold) if gold else 0.0
    confusion = Counter(f"{g}->{p or 'ugyldig'}" for g, p in zip(gold, pred, strict=True))
    return {
        "macro_f1": macro,
        "accuracy": accuracy,
        "per_label": per_label,
        "confusion": dict(sorted(confusion.items())),
    }


def _norm_id(v: Any) -> str:
    return re.sub(r"[\W_]", "", str(v)).casefold()


def field_equal(name: str, gold: Any, pred: Any) -> bool:
    if gold is None or pred is None:
        return gold is None and pred is None
    if name in ("ordrenummer", "kundenummer"):
        return _norm_id(gold) == _norm_id(pred)
    if name == "beløb":
        return abs(float(gold) - float(pred)) < 0.005 + 1e-9
    if name == "dato":
        g = gold if isinstance(gold, date) else date.fromisoformat(str(gold))
        p = pred if isinstance(pred, date) else date.fromisoformat(str(pred))
        return g == p
    return gold == pred


def field_report(
    gold: Sequence[dict[str, Any]], pred: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    """`gold` og `pred` er dicts med feltnavne; et manglende felt i `pred` er null."""
    per_field: dict[str, dict[str, float]] = {}
    total = Counter()
    for name in FIELD_NAMES:
        tp = fp = fn = 0
        for g, p in zip(gold, pred, strict=True):
            gv, pv = g.get(name), p.get(name)
            if gv is not None and pv is not None and field_equal(name, gv, pv):
                tp += 1
                continue
            if pv is not None:
                fp += 1
            if gv is not None:
                fn += 1
        pr, rc, f1 = _f1(tp, fp, fn)
        per_field[name] = {"precision": pr, "recall": rc, "f1": f1, "support": tp + fn}
        total.update(tp=tp, fp=fp, fn=fn)
    _, _, micro = _f1(total["tp"], total["fp"], total["fn"])
    return {"per_field": per_field, "micro_f1": micro}


def percentile(values: Sequence[float], q: float) -> float:
    """Lineær interpolation, som numpy.percentile."""
    if not values:
        return math.nan
    xs = sorted(values)
    pos = (len(xs) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)
