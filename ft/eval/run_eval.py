"""Kør en model på et labelet datasæt og mål kvalitet, gyldighed, latency og pris.

Eksempler:
  uv run python -m ft.eval.run_eval --model haiku --shots 0
  uv run python -m ft.eval.run_eval --model sonnet --shots 6 --structured
  uv run python -m ft.eval.run_eval --model runpod:Qwen/Qwen3.5-4B --shots 6   # RunPod serverless
  uv run python -m ft.eval.run_eval --table          # samlet tabel over alle kørsler

Kørsler gemmes i outputs/eval/<navn>/ og kan genoptages. Testsættet bruges kun til at måle:
prompts og indstillinger låses, før der køres på det.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from ft import config
from ft.data.io import iter_jsonl, utf8_console
from ft.data.validate import jaccard, shingles
from ft.eval.backends import Completion, make_backend
from ft.eval.metrics import (
    HASTIGHEDER,
    KATEGORIER,
    classification_report,
    field_report,
    percentile,
)
from ft.eval.parse import parse_output
from ft.eval.prompts import FewShot, build_messages, load_fewshot, system_prompt
from ft.schema import Email, Triage

EVAL_DIR = config.ROOT / "outputs" / "eval"
OVERLAP_THRESHOLD = 0.5  # Jaccard på 5-ord-shingles
EST_OUTPUT_TOKENS = 600  # JSON-svar plus lidt tænkning ved effort low


class EvalExample(BaseModel):
    """Det, eval skal bruge fra et labelet eksempel. Øvrige felter ignoreres."""

    model_config = ConfigDict(extra="ignore")

    id: str
    email: Email
    label: Triage


def load_examples(path: Path) -> list[EvalExample]:
    if not path.exists():
        raise SystemExit(f"Datasættet findes ikke: {path}")
    return [EvalExample.model_validate(d) for _, d in iter_jsonl(path)]


def fewshot_overlap(shots: list[FewShot], examples: list[EvalExample]) -> list[tuple[str, str]]:
    """Par (few-shot-id, eksempel-id), der ligner hinanden for meget."""
    hits = []
    shot_sh = [(s.id, shingles(s.email.tekst)) for s in shots]
    for ex in examples:
        ex_sh = shingles(ex.email.tekst)
        for sid, sh in shot_sh:
            if jaccard(sh, ex_sh) >= OVERLAP_THRESHOLD:
                hits.append((sid, ex.id))
    return hits


def _row(ex: EvalExample, c: Completion | None, error: str = "") -> dict[str, Any]:
    if c is None:
        return {"id": ex.id, "text": "", "json_ok": False, "schema_ok": False, "pred": {},
                "input_tokens": 0, "output_tokens": 0, "latency_s": None,
                "served_model": "", "stop_reason": "", "error": error}
    p = parse_output(c.text)
    return {
        "id": ex.id,
        "text": c.text,
        "json_ok": p.json_ok,
        "schema_ok": p.schema_ok,
        "pred": {"kategori": p.kategori, "hastighed": p.hastighed,
                 "felter": {k: (v.isoformat() if hasattr(v, "isoformat") else v)
                            for k, v in p.felter.items()}},
        "input_tokens": c.input_tokens,
        "output_tokens": c.output_tokens,
        "latency_s": c.latency_s,
        "served_model": c.served_model,
        "stop_reason": c.stop_reason,
        "error": p.error,
    }


def summarize(
    rows: list[dict[str, Any]], examples: list[EvalExample], backend: Any
) -> dict[str, Any]:
    by_id = {r["id"]: r for r in rows}
    gold = [ex for ex in examples if ex.id in by_id]
    preds = [by_id[ex.id]["pred"] for ex in gold]
    n = len(gold)
    kat = classification_report([g.label.kategori.value for g in gold],
                                [p.get("kategori") for p in preds], KATEGORIER)
    has = classification_report([g.label.hastighed.value for g in gold],
                                [p.get("hastighed") for p in preds], HASTIGHEDER)
    felt = field_report([g.label.felter.model_dump() for g in gold],
                        [p.get("felter", {}) for p in preds])
    lat = [r["latency_s"] for r in rows if r["latency_s"] is not None]
    tin = sum(r["input_tokens"] for r in rows)
    tout = sum(r["output_tokens"] for r in rows)
    price_key = getattr(backend, "price_key", None)
    cost = config.cost_usd(price_key, tin, tout) if price_key in config.PRICES_USD_PER_MTOK \
        else None
    requested = getattr(backend, "model", "")
    return {
        "n": n,
        "kategori_macro_f1": kat["macro_f1"],
        "hastighed_macro_f1": has["macro_f1"],
        "felter_micro_f1": felt["micro_f1"],
        "felter_f1": {k: v["f1"] for k, v in felt["per_field"].items()},
        "json_ok_rate": sum(r["json_ok"] for r in rows) / n if n else 0.0,
        "schema_ok_rate": sum(r["schema_ok"] for r in rows) / n if n else 0.0,
        "errors": sum(bool(r["error"]) and not r["json_ok"] for r in rows),
        "latency_p50_s": percentile(lat, 50),
        "latency_p95_s": percentile(lat, 95),
        "latency_mean_s": statistics.fmean(lat) if lat else None,
        "tokens_in_per_call": tin / n if n else 0,
        "tokens_out_per_call": tout / n if n else 0,
        "usd_total": cost,
        "usd_per_1000_calls": cost / n * 1000 if cost is not None and n else None,
        "served_by_fallback": sum(bool(r["served_model"]) and r["served_model"] != requested
                                  for r in rows),
        "stop_reasons": dict(sorted(
            {s: sum(r["stop_reason"] == s for r in rows)
             for s in {r["stop_reason"] for r in rows}}.items())),
        "kategori": kat,
        "hastighed": has,
        "felter": felt,
    }


def run(
    name: str,
    backend: Any,
    examples: list[EvalExample],
    shots: list[FewShot],
    out_dir: Path,
    workers: int = 8,
    max_usd: float = 5.0,
) -> dict[str, Any]:
    overlap = fewshot_overlap(shots, examples)
    if overlap:
        raise SystemExit(f"Few-shot-eksempler ligner eval-mails: {overlap}. Afbryder.")

    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.jsonl"
    rows = [d for _, d in iter_jsonl(pred_path)] if pred_path.exists() else []
    done = {r["id"] for r in rows}
    todo = [ex for ex in examples if ex.id not in done]

    system = system_prompt()
    price_key = getattr(backend, "price_key", None)
    priced = price_key in config.PRICES_USD_PER_MTOK
    if priced and todo:
        chars = len(system) + sum(len(m["content"]) for m in build_messages(todo[0].email, shots))
        est = config.cost_usd(price_key, len(todo) * chars // 3, len(todo) * EST_OUTPUT_TOKENS)
        print(f"{len(todo)} kald mangler. Skønnet pris ${est:.2f} "
              f"(ca. {est * config.USD_TO_DKK:.0f} kr.).")
        if est > max_usd:
            raise SystemExit(f"Skønnet overstiger --max-usd {max_usd}. Afbryder.")

    (out_dir / "config.json").write_text(json.dumps(
        {"name": name, "backend": backend.describe(), "shots": [s.id for s in shots],
         "n_examples": len(examples)}, ensure_ascii=False, indent=2), encoding="utf-8")

    spent = 0.0
    with ThreadPoolExecutor(max_workers=workers) as pool, pred_path.open(
        "a", encoding="utf-8"
    ) as f:
        futures = {pool.submit(backend.complete, system, build_messages(ex.email, shots)): ex
                   for ex in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            ex = futures[fut]
            try:
                row = _row(ex, fut.result())
            except Exception as e:  # noqa: BLE001 - et fejlet kald tæller som ugyldigt svar
                row = _row(ex, None, error=f"kald: {type(e).__name__}: {e}")
                print(f"FEJL {ex.id}: {row['error']}", file=sys.stderr)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            rows.append(row)
            if priced:
                spent += config.cost_usd(price_key, row["input_tokens"], row["output_tokens"])
            if i % 25 == 0 or i == len(todo):
                print(f"{i}/{len(todo)}  ${spent:.3f}")
            if priced and spent > max_usd:
                print("Budgettet er brugt. Stopper.", file=sys.stderr)
                for other in futures:
                    other.cancel()
                break

    summary = summarize(rows, examples, backend)
    summary["name"] = name
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _fmt(v: Any, pct: bool = False, digits: int = 2) -> str:
    if v is None:
        return "–"
    return f"{v * 100:.1f} %" if pct else f"{v:.{digits}f}"


def table(eval_dir: Path = EVAL_DIR) -> str:
    lines = [
        ("| Kørsel | n | Kategori makro-F1 | Hastighed makro-F1 | Felter F1 | Gyldig JSON | "
         "Gyldigt schema | Latency p50 (s) | $ / 1.000 kald |"),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for path in sorted(eval_dir.glob("*/summary.json")):
        s = json.loads(path.read_text(encoding="utf-8"))
        lines.append(
            f"| {s['name']} | {s['n']} | {_fmt(s['kategori_macro_f1'])} | "
            f"{_fmt(s['hastighed_macro_f1'])} | {_fmt(s['felter_micro_f1'])} | "
            f"{_fmt(s['json_ok_rate'], pct=True)} | {_fmt(s['schema_ok_rate'], pct=True)} | "
            f"{_fmt(s['latency_p50_s'])} | {_fmt(s['usd_per_1000_calls'], digits=3)} |"
        )
    return "\n".join(lines)


def main() -> None:
    utf8_console()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--model", help="sonnet, haiku, opus, glm, gemma, runpod:<id> eller local:<id>")
    p.add_argument("--shots", type=int, default=0, help="antal few-shot-eksempler (0-6)")
    p.add_argument("--structured", action="store_true",
                   help="tving JSON-schema (structured outputs / constrained decoding)")
    p.add_argument("--effort", default="low", help="kun Claude: low, medium, high")
    p.add_argument("--data", type=Path, default=config.TESTSET)
    p.add_argument("--limit", type=int, default=None, help="kun de første N eksempler")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-usd", type=float, default=5.0)
    p.add_argument("--name", default=None)
    p.add_argument("--table", action="store_true", help="vis samlet tabel og stop")
    a = p.parse_args()

    if a.table:
        print(table())
        return
    if not a.model:
        p.error("--model mangler")

    examples = load_examples(a.data)[: a.limit]
    shots = load_fewshot()[: a.shots]
    backend = make_backend(a.model, structured=a.structured, effort=a.effort)
    mode = "schema" if a.structured else "prompt"
    name = a.name or f"{a.model.replace('/', '_').replace(':', '-')}_{a.shots}shot_{mode}"
    if a.data != config.TESTSET:
        name += f"_{a.data.stem}"
    s = run(name, backend, examples, shots, EVAL_DIR / name, a.workers, a.max_usd)
    print(json.dumps({k: v for k, v in s.items() if k not in ("kategori", "hastighed", "felter")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
