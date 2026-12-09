"""Fase 3: fjern træningsmails, der ligner testsættet, og næsten-dubletter i træningsdata.

Ligheden måles med embeddings (BAAI/bge-m3 hos DeepInfra) og cosinus-lighed. Testsættet
omfatter alle kandidat-mails (også kasserede) og few-shot-eksemplerne, så intet, der er
set i eval, kan ende i træning. Som ekstra sikring tjekkes også ordoverlap (5-ord-shingles).

  uv run python -m ft.data.dedup
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from ft import config
from ft.data.generate import TrainExample, paths
from ft.data.io import iter_jsonl, read_models, utf8_console, write_models
from ft.data.validate import jaccard, shingles
from ft.eval.prompts import load_fewshot

TEST_SIM = 0.90   # cosinus mod testsættet, over dette kasseres træningsmailen
DUP_SIM = 0.95    # cosinus mellem to træningsmails, over dette beholdes kun den første
TEST_JACCARD = 0.5


def embed(texts: list[str], client: Any = None, batch: int = 64) -> np.ndarray:
    """Normaliserede embeddings, én række pr. tekst."""
    if client is None:
        import os

        from openai import OpenAI

        key = os.environ.get(config.EMBEDDING_API_KEY_ENV, "")
        if not key:
            raise SystemExit(f"{config.EMBEDDING_API_KEY_ENV} mangler i .env")
        client = OpenAI(base_url=config.EMBEDDING_BASE_URL, api_key=key, max_retries=3)
    rows: list[list[float]] = []
    for i in range(0, len(texts), batch):
        resp = client.embeddings.create(model=config.EMBEDDING_MODEL, input=texts[i : i + batch])
        rows.extend(d.embedding for d in sorted(resp.data, key=lambda d: d.index))
    m = np.asarray(rows, dtype=np.float32)
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(norms == 0, 1, norms)


def max_similarity(a: np.ndarray, b: np.ndarray, block: int = 2048) -> np.ndarray:
    """For hver række i a: højeste cosinus mod b."""
    if len(b) == 0:
        return np.zeros(len(a), dtype=np.float32)
    out = np.empty(len(a), dtype=np.float32)
    for i in range(0, len(a), block):
        out[i : i + block] = (a[i : i + block] @ b.T).max(axis=1)
    return out


def near_duplicates(emb: np.ndarray, threshold: float, block: int = 1024) -> set[int]:
    """Indeks, der er næsten-dubletter af et tidligere element (det første beholdes)."""
    drop: set[int] = set()
    for i in range(0, len(emb), block):
        sims = emb[i : i + block] @ emb.T
        for r in range(sims.shape[0]):
            idx = i + r
            if idx in drop:
                continue
            later = np.nonzero(sims[r, idx + 1 :] >= threshold)[0] + idx + 1
            drop.update(int(j) for j in later)
    return drop


def eval_texts(test_paths: list[Path]) -> list[str]:
    texts: list[str] = []
    for p in test_paths:
        if p.exists():
            texts += [d["email"]["tekst"] for _, d in iter_jsonl(p)]
    texts += [s.email.tekst for s in load_fewshot()]
    return texts


def dedup(
    examples: list[TrainExample],
    test_texts: list[str],
    embed_fn: Any = embed,
    test_sim: float = TEST_SIM,
    dup_sim: float = DUP_SIM,
) -> tuple[list[TrainExample], dict[str, Any]]:
    if len(test_texts) <= len(load_fewshot()):
        raise SystemExit("Testsættet mangler. Overlap-tjekket kræver testsættets mails først.")
    train_emb = embed_fn([e.email.tekst for e in examples])
    test_emb = embed_fn(test_texts)
    sim = max_similarity(train_emb, test_emb)

    test_sh = [shingles(t) for t in test_texts]
    word_overlap = {
        i for i, e in enumerate(examples)
        if any(jaccard(shingles(e.email.tekst), s) >= TEST_JACCARD for s in test_sh)
    }
    too_close = {i for i in range(len(examples)) if sim[i] >= test_sim} | word_overlap
    dups = near_duplicates(train_emb, dup_sim) - too_close
    keep = [e for i, e in enumerate(examples) if i not in too_close and i not in dups]
    report = {
        "før": len(examples),
        "fjernet_ligner_test": len(too_close),
        "fjernet_ordoverlap_test": len(word_overlap),
        "fjernet_dubletter": len(dups),
        "efter": len(keep),
        "tærskler": {"test_cosinus": test_sim, "dublet_cosinus": dup_sim,
                     "test_jaccard": TEST_JACCARD},
        # Fordelingen viser, om tærsklen er fornuftig: hvor tæt kommer træning på test?
        "max_cosinus_mod_test": {f"p{q}": float(np.percentile(sim, q)) for q in (50, 90, 99)}
        | {"max": float(sim.max()) if len(sim) else 0.0},
    }
    return keep, report


def main() -> None:
    utf8_console()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--dir", type=Path, default=config.TRAIN_DIR)
    p.add_argument("--test-sim", type=float, default=TEST_SIM)
    p.add_argument("--dup-sim", type=float, default=DUP_SIM)
    a = p.parse_args()
    ps = paths(a.dir)
    examples = read_models(ps["agreed"], TrainExample)
    texts = eval_texts([config.TEST_CANDIDATES, config.TESTSET, config.TEST_DISCARDED])
    keep, report = dedup(examples, texts, test_sim=a.test_sim, dup_sim=a.dup_sim)
    write_models(a.dir / "clean.jsonl", keep)
    (a.dir / "dedup_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
