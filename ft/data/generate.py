"""Fase 3: træningsdata fra åbne lærer-modeller (aldrig Claude, se README).

Trin, der hver kan genoptages:
  generate  GLM-5.3-Flash skriver mails ud fra seedede specifikationer (samme fordeling som
            testsættet, andre seeds).
  label     GLM og Gemma-4-31B labeler hver mail blindt, uden at se specifikationen, med samme
            prompt som i eval.
  agree     Mails, hvor de to er enige om kategori, hastighed og alle felter, beholdes med GLM's
            label. Resten kasseres.

Alle kald tælles i data/train/spend.json, og intet trin starter, hvis det samlede forbrug for
fase 3 vil gå over loftet (config.PHASE3_MAX_USD).

  uv run python -m ft.data.generate all --n 200            # pilot: mål pris og enighed
  uv run python -m ft.data.generate all --n 12500          # fuld kørsel
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import threading
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from ft import config
from ft.data.generate_testset import GUIDE_PATH, sample_spec, spec_prompt
from ft.data.io import append_model, read_models, utf8_console, write_models
from ft.eval.backends import OpenAICompatBackend
from ft.eval.metrics import field_equal
from ft.eval.parse import parse_output
from ft.eval.prompts import build_messages, load_fewshot, system_prompt
from ft.schema import FIELD_NAMES, Email, Triage, strict_json_schema

DEFAULT_SEED = 1000  # testsættet bruger seed 5; træningsdata skal have andre specifikationer


# --- datamodeller ---------------------------------------------------------

class GenEmail(BaseModel):
    """Det, lærer-modellen skriver. Label laves bagefter, blindt."""

    model_config = ConfigDict(extra="forbid")

    afsender: str
    emne: str
    tekst: str


GEN_SCHEMA = strict_json_schema(GenEmail)


class TrainEmail(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    email: Email
    spec: dict[str, Any]
    model: str


class LabelRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    model: str
    label: Triage | None
    error: str = ""


class TrainExample(BaseModel):
    """Et træningseksempel, som begge lærere var enige om."""

    model_config = ConfigDict(extra="forbid")

    id: str
    email: Email
    label: Triage
    spec: dict[str, Any]
    generator: str
    labelers: list[str]


# --- forbrug --------------------------------------------------------------

class SpendLedger:
    """Samlet forbrug for fase 3 på tværs af kørsler. Trådsikker, gemmes efter hvert kald."""

    def __init__(self, path: Path, max_usd: float = config.PHASE3_MAX_USD):
        self.path, self.max_usd = path, max_usd
        self._lock = threading.Lock()
        self.data: dict[str, dict[str, float]] = (
            json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        )

    @property
    def total(self) -> float:
        return sum(v["usd"] for v in self.data.values())

    def add(self, model: str, input_tokens: int, output_tokens: int) -> float:
        usd = config.cost_usd(model, input_tokens, output_tokens)
        with self._lock:
            row = self.data.setdefault(model, {"calls": 0, "input_tokens": 0,
                                               "output_tokens": 0, "usd": 0.0})
            row["calls"] += 1
            row["input_tokens"] += input_tokens
            row["output_tokens"] += output_tokens
            row["usd"] += usd
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
        return usd

    def check(self, estimate: float) -> None:
        if self.total + estimate > self.max_usd:
            raise SystemExit(
                f"Forbrug ${self.total:.2f} + skøn ${estimate:.2f} overstiger loftet for fase 3 "
                f"(${self.max_usd:.0f}). Afbryder."
            )


# Groft skøn pr. kald (input, output). GLM tænker altid, så output inkluderer tænkning.
EST_TOKENS = {
    "generate": (1_200, 1_000),
    ("label", config.TEACHER.model): (2_300, 600),
    ("label", config.CHECKER.model): (2_300, 200),
}


def _parallel(
    items: list[Any],
    fn: Callable[[Any], Any],
    on_result: Callable[[Any, Any], None],
    ledger: SpendLedger,
    workers: int,
) -> int:
    """Kør fn over items, kald on_result for hvert svar, stop hvis loftet nås. Returnerer fejl."""
    failures = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fn, it): it for it in items}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                on_result(futures[fut], fut.result())
            except Exception as e:  # noqa: BLE001 - én fejl skal ikke stoppe resten
                failures += 1
                print(f"FEJL: {type(e).__name__}: {e}", file=sys.stderr)
            if i % 100 == 0 or i == len(items):
                print(f"  {i}/{len(items)}  samlet forbrug ${ledger.total:.2f}")
            if ledger.total > ledger.max_usd:
                print("Loftet for fase 3 er nået. Stopper.", file=sys.stderr)
                for f in futures:
                    f.cancel()
                break
    return failures


# --- trin 1: generér mails ------------------------------------------------

def generation_system_prompt() -> str:
    guide = GUIDE_PATH.read_text(encoding="utf-8")
    return (
        "Du skriver realistiske danske kunde-e-mails til at træne et sorteringssystem. Mailen skal "
        "ligne noget, en rigtig kunde ville sende: varieret sprog, egne formuleringer, ingen "
        "skabeloner. Felter, der skal stå i mailen, skrives naturligt ind i teksten. Brug kun "
        "opdigtede navne, adresser og numre.\n\n"
        "Svar med JSON med nøglerne `afsender`, `emne` og `tekst`.\n\n"
        "Labeling-guiden herunder definerer kategorier og hastighed:\n\n"
        f"{guide}"
    )


def make_generator(client: Any = None) -> OpenAICompatBackend:
    t = config.TEACHER
    return OpenAICompatBackend(t.model, t.base_url, t.api_key_env, structured=True,
                               schema=GEN_SCHEMA, extra_body={"reasoning_effort": "low"},
                               price_key=t.model, client=client, temperature=1.0)


def generate_stage(
    n: int, seed: int, out: Path, ledger: SpendLedger, workers: int = 8, backend: Any = None,
) -> list[TrainEmail]:
    rng = random.Random(seed)
    specs = [(f"g{seed}-{i:05d}", sample_spec(rng)) for i in range(n)]
    done = {e.id for e in read_models(out, TrainEmail)}
    todo = [(cid, s) for cid, s in specs if cid not in done]
    backend = backend or make_generator()
    est = config.cost_usd(backend.price_key, *(len(todo) * t for t in EST_TOKENS["generate"]))
    print(f"generate: {len(todo)} mails mangler, skøn ${est:.2f}")
    ledger.check(est)
    system = generation_system_prompt()
    made: list[TrainEmail] = []

    def call(item: tuple[str, dict[str, Any]]) -> Any:
        return backend.complete(system, [{"role": "user", "content": spec_prompt(item[1])}])

    def on_result(item: tuple[str, dict[str, Any]], c: Any) -> None:
        ledger.add(backend.price_key, c.input_tokens, c.output_tokens)
        cid, spec = item
        gen = GenEmail.model_validate(json.loads(c.text))
        email = Email(afsender=gen.afsender, emne=gen.emne, modtaget=spec["modtaget"],
                      tekst=gen.tekst)
        row = TrainEmail(id=cid, email=email, spec=spec, model=c.served_model)
        append_model(out, row)
        made.append(row)

    failures = _parallel(todo, call, on_result, ledger, workers)
    print(f"generate: {len(made)} nye, {failures} fejl")
    return made


# --- trin 2: blind labeling -----------------------------------------------

def make_labeler(which: str, client: Any = None) -> OpenAICompatBackend:
    m = config.TEACHER if which == "glm" else config.CHECKER
    extra = {"reasoning_effort": "low"} if which == "glm" else None
    return OpenAICompatBackend(m.model, m.base_url, m.api_key_env, structured=True,
                               extra_body=extra, price_key=m.model, client=client)


def label_stage(
    emails: list[TrainEmail], out: Path, backend: Any, ledger: SpendLedger, workers: int = 8,
) -> list[LabelRow]:
    done = {r.id for r in read_models(out, LabelRow)}
    todo = [e for e in emails if e.id not in done]
    est_in, est_out = EST_TOKENS.get(("label", backend.price_key), (2_300, 600))
    est = config.cost_usd(backend.price_key, len(todo) * est_in, len(todo) * est_out)
    print(f"label ({backend.model}): {len(todo)} mangler, skøn ${est:.2f}")
    ledger.check(est)
    system, shots = system_prompt(), load_fewshot()
    made: list[LabelRow] = []

    def call(e: TrainEmail) -> Any:
        return backend.complete(system, build_messages(e.email, shots))

    def on_result(e: TrainEmail, c: Any) -> None:
        ledger.add(backend.price_key, c.input_tokens, c.output_tokens)
        p = parse_output(c.text)
        row = LabelRow(id=e.id, model=c.served_model, label=p.triage, error=p.error)
        append_model(out, row)
        made.append(row)

    failures = _parallel(todo, call, on_result, ledger, workers)
    print(f"label ({backend.model}): {len(made)} nye, {failures} fejl")
    return made


# --- trin 3: enighed ------------------------------------------------------

def disagreements(a: Triage, b: Triage) -> list[str]:
    diff = [k for k in ("kategori", "hastighed") if getattr(a, k) != getattr(b, k)]
    diff += [f for f in FIELD_NAMES
             if not field_equal(f, getattr(a.felter, f), getattr(b.felter, f))]
    return diff


def agree_stage(
    emails: Iterable[TrainEmail], primary: list[LabelRow], secondary: list[LabelRow], out: Path,
) -> dict[str, Any]:
    a = {r.id: r for r in primary}
    b = {r.id: r for r in secondary}
    kept: list[TrainExample] = []
    reasons: Counter[str] = Counter()
    n = 0
    for e in emails:
        if e.id not in a or e.id not in b:
            continue  # ikke labelet af begge endnu
        n += 1
        la, lb = a[e.id].label, b[e.id].label
        if la is None or lb is None:
            reasons["ugyldigt svar"] += 1
            continue
        diff = disagreements(la, lb)
        if diff:
            reasons.update(diff)
            continue
        kept.append(TrainExample(id=e.id, email=e.email, label=la, spec=e.spec,
                                 generator=e.model, labelers=[a[e.id].model, b[e.id].model]))
    write_models(out, kept)
    report = {
        "labelet_af_begge": n,
        "beholdt": len(kept),
        "enighed": len(kept) / n if n else 0.0,
        "uenighed_pr_felt": dict(reasons.most_common()),
        "spec_kategori_matcher": sum(x.label.kategori.value == x.spec["kategori"] for x in kept),
    }
    return report


# --- CLI ------------------------------------------------------------------

def paths(train_dir: Path) -> dict[str, Path]:
    return {
        "emails": train_dir / "generated.jsonl",
        "glm": train_dir / "labels_glm.jsonl",
        "gemma": train_dir / "labels_gemma.jsonl",
        "agreed": train_dir / "agreed.jsonl",
        "report": train_dir / "agree_report.json",
        "spend": train_dir / "spend.json",
    }


def main() -> None:
    utf8_console()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("stage", choices=["generate", "label", "agree", "all", "spend"])
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--dir", type=Path, default=config.TRAIN_DIR)
    a = p.parse_args()

    ps = paths(a.dir)
    ledger = SpendLedger(ps["spend"])
    if a.stage == "spend":
        print(json.dumps(ledger.data, indent=2), f"\nI alt ${ledger.total:.2f} "
              f"af ${ledger.max_usd:.0f}")
        return
    if a.stage in ("generate", "all"):
        generate_stage(a.n, a.seed, ps["emails"], ledger, a.workers)
    emails = read_models(ps["emails"], TrainEmail)
    if a.stage in ("label", "all"):
        for which in ("glm", "gemma"):
            label_stage(emails, ps[which], make_labeler(which), ledger, a.workers)
    if a.stage in ("agree", "all"):
        report = agree_stage(emails, read_models(ps["glm"], LabelRow),
                             read_models(ps["gemma"], LabelRow), ps["agreed"])
        ps["report"].write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Samlet forbrug for fase 3: ${ledger.total:.2f} af ${ledger.max_usd:.0f}")


if __name__ == "__main__":
    main()
