"""Fase 3: del de rensede træningsdata i train og validering, stratificeret efter kategori.

Valideringssættet bruges til hyperparametre og tidligt stop. Testsættet bruges kun til den
endelige måling.

  uv run python -m ft.data.split --val 500
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from ft import config
from ft.data.generate import TrainExample
from ft.data.io import read_models, utf8_console, write_models


def stratified_split(
    examples: list[TrainExample], n_val: int, seed: int = 0
) -> tuple[list[TrainExample], list[TrainExample]]:
    if n_val >= len(examples):
        raise ValueError("valideringssættet skal være mindre end datasættet")
    rng = random.Random(seed)
    groups: dict[str, list[TrainExample]] = defaultdict(list)
    for e in sorted(examples, key=lambda e: e.id):
        groups[e.label.kategori.value].append(e)
    val: list[TrainExample] = []
    for kat in sorted(groups):
        items = groups[kat]
        rng.shuffle(items)
        k = round(n_val * len(items) / len(examples))
        val += items[:k]
    val_ids = {e.id for e in val}
    train = [e for e in examples if e.id not in val_ids]
    rng.shuffle(train)
    return train, sorted(val, key=lambda e: e.id)


def main() -> None:
    utf8_console()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--dir", type=Path, default=config.TRAIN_DIR)
    p.add_argument("--val", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    examples = read_models(a.dir / "clean.jsonl", TrainExample)
    train, val = stratified_split(examples, a.val, a.seed)
    write_models(a.dir / "train.jsonl", train)
    write_models(a.dir / "val.jsonl", val)
    print(json.dumps({
        "train": len(train), "val": len(val),
        "train_kategori": Counter(e.label.kategori.value for e in train),
        "val_kategori": Counter(e.label.kategori.value for e in val),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
