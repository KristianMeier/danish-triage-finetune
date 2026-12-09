"""Generér kandidat-e-mails til testsættet med Claude.

Hver e-mail laves ud fra en tilfældig, seedet specifikation (kategori, hastighed, tone, længde,
branche, felter og "svære" træk som stavefejl og flere emner). Claude returnerer mailen og et
label-forslag. Forslaget er kun et udgangspunkt: alle labels gennemgås og rettes manuelt i
labeling-værktøjet, før en mail kommer i testsættet.

Brug:
    uv run python -m ft.data.generate_testset --n 200 --dry-run
    uv run python -m ft.data.generate_testset --n 200 --max-usd 15
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from ft import config
from ft.data.io import append_model, read_models, utf8_console
from ft.schema import Hastighed, Kategori, TestCandidate, Triage, strict_json_schema

GUIDE_PATH = Path(__file__).resolve().parent.parent / "prompts" / "labeling_guide.md"

# Fordeling for testsættet: balanceret på kategori, realistisk skæv på hastighed.
KATEGORI_VÆGTE = {k: 1.0 for k in Kategori}
HASTIGHED_VÆGTE = {Hastighed.LAV: 0.25, Hastighed.NORMAL: 0.5, Hastighed.HOEJ: 0.25}

TONER = [
    "høflig og venlig",
    "vred og frustreret",
    "meget kortfattet, næsten telegramstil",
    "formel, som et brev",
    "forvirret og usikker på, hvad problemet er",
    "ældre kunde, der ikke er vant til at skrive e-mails",
    "ung og uformel med emojis",
    "sarkastisk",
    "erhvervskunde på vegne af en virksomhed",
]
LÆNGDER = {
    "meget kort (1-2 sætninger)": 0.15,
    "kort (3-5 sætninger)": 0.35,
    "mellem (1-2 afsnit)": 0.35,
    "lang (flere afsnit med irrelevante detaljer)": 0.15,
}
BRANCHER = [
    "webshop med tøj og sko",
    "elektronikbutik",
    "teleselskab (mobil og bredbånd)",
    "elselskab",
    "forsikringsselskab",
    "fitnesscenter med medlemskab",
    "møbelforretning",
    "software-abonnement (SaaS) til små virksomheder",
    "måltidskasser på abonnement",
    "rejsebureau",
    "apotek med webshop",
    "streamingtjeneste",
]
TRÆK = {
    "stavefejl og manglende tegnsætning": 0.30,
    "blander dansk og engelsk": 0.20,
    "flere emner i samme mail (men ét tydeligt hovedanliggende)": 0.25,
    "citerer en tidligere mail fra kundeservice under svaret": 0.15,
    "har en lang signatur med telefonnummer og adresse": 0.20,
    "nævner flere tal, der ligner ordrenumre eller beløb, men kun ét er det rigtige": 0.15,
    "misvisende emnelinje": 0.10,
}
# Sandsynlighed for at et felt står i mailen, afhængigt af kategori.
FELT_SANDSYNLIGHED: dict[str, dict[Kategori, float]] = {
    "ordrenummer": {
        Kategori.FAKTURA: 0.3, Kategori.LEVERING: 0.75, Kategori.REKLAMATION: 0.7,
        Kategori.OPSIGELSE: 0.1, Kategori.TEKNISK: 0.2, Kategori.ANDET: 0.15,
    },
    "kundenummer": {
        Kategori.FAKTURA: 0.6, Kategori.LEVERING: 0.2, Kategori.REKLAMATION: 0.25,
        Kategori.OPSIGELSE: 0.6, Kategori.TEKNISK: 0.4, Kategori.ANDET: 0.25,
    },
    "beløb": {
        Kategori.FAKTURA: 0.85, Kategori.LEVERING: 0.15, Kategori.REKLAMATION: 0.45,
        Kategori.OPSIGELSE: 0.2, Kategori.TEKNISK: 0.05, Kategori.ANDET: 0.1,
    },
    "dato": {
        Kategori.FAKTURA: 0.5, Kategori.LEVERING: 0.6, Kategori.REKLAMATION: 0.4,
        Kategori.OPSIGELSE: 0.55, Kategori.TEKNISK: 0.25, Kategori.ANDET: 0.2,
    },
}


class GeneratedEmail(BaseModel):
    """Det Claude returnerer for én kandidat."""

    model_config = ConfigDict(extra="forbid")

    afsender: str
    emne: str
    tekst: str
    forslag: Triage


GEN_SCHEMA = strict_json_schema(GeneratedEmail)


def _weighted(rng: random.Random, weights: dict[Any, float]) -> Any:
    keys = list(weights)
    return rng.choices(keys, weights=[weights[k] for k in keys], k=1)[0]


def sample_spec(rng: random.Random) -> dict[str, Any]:
    kategori = _weighted(rng, KATEGORI_VÆGTE)
    start = date(2026, 1, 5)
    modtaget = start + timedelta(days=rng.randrange(0, 330))
    return {
        "kategori": kategori.value,
        "hastighed": _weighted(rng, HASTIGHED_VÆGTE).value,
        "tone": rng.choice(TONER),
        "længde": _weighted(rng, LÆNGDER),
        "branche": rng.choice(BRANCHER),
        "træk": [t for t, p in TRÆK.items() if rng.random() < p],
        "felter": [f for f, ps in FELT_SANDSYNLIGHED.items() if rng.random() < ps[kategori]],
        "modtaget": modtaget.isoformat(),
    }


def system_prompt() -> str:
    guide = GUIDE_PATH.read_text(encoding="utf-8")
    return (
        "Du skriver realistiske danske e-mails fra kunder til en virksomheds kundeservice. "
        "Mailene bruges som testsæt til at måle, hvor godt modeller kan triagere kundehenvendelser, "
        "så de skal ligne rigtige mails: naturligt sprog, varierende kvalitet, ingen meta-kommentarer. "
        "Alle navne, numre og adresser er opdigtede.\n\n"
        "Du returnerer også et label-forslag i feltet `forslag`. Det skal følge labeling-guiden "
        "nedenfor nøje og passe til den mail, du faktisk skrev. Hvis mailen endte med at pege på en "
        "anden kategori eller hastighed end specifikationen, følger forslaget mailen.\n\n"
        f"{guide}"
    )


def spec_prompt(spec: dict[str, Any]) -> str:
    felter = ", ".join(spec["felter"]) if spec["felter"] else "ingen"
    mangler = [f for f in FELT_SANDSYNLIGHED if f not in spec["felter"]]
    træk = "\n".join(f"- {t}" for t in spec["træk"]) or "- ingen særlige"
    return (
        "Skriv én kunde-e-mail ud fra denne specifikation.\n\n"
        f"Branche: {spec['branche']}\n"
        f"Hovedanliggende (kategori): {spec['kategori']}\n"
        f"Hastighed: {spec['hastighed']}\n"
        f"Tone: {spec['tone']}\n"
        f"Længde: {spec['længde']}\n"
        f"Modtaget: {spec['modtaget']}\n"
        f"Felter der skal stå eksplicit i mailen: {felter}\n"
        f"Felter der IKKE må stå i mailen: {', '.join(mangler) or 'ingen'}\n"
        f"Særlige træk:\n{træk}\n\n"
        "Variér formatet på numre, beløb og datoer, som rigtige kunder gør. "
        "`afsender` er et opdigtet navn og en e-mailadresse, fx 'Mette Holm <mette.h@mail.dk>'. "
        "`tekst` er selve mailens brødtekst uden emnelinje."
    )


@dataclass
class Result:
    candidate: TestCandidate
    input_tokens: int
    output_tokens: int


def generate_one(client: Any, cid: str, spec: dict[str, Any], model: str) -> Result:
    resp = client.beta.messages.create(
        model=model,
        max_tokens=16000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        system=system_prompt(),
        messages=[{"role": "user", "content": spec_prompt(spec)}],
        output_config={
            "effort": "medium",
            "format": {"type": "json_schema", "schema": GEN_SCHEMA},
        },
    )
    if resp.stop_reason == "refusal":
        raise RuntimeError(f"{cid}: Claude afviste anmodningen ({resp.stop_details})")
    if resp.stop_reason == "max_tokens":
        raise RuntimeError(f"{cid}: svaret blev afkortet (max_tokens)")
    text = next(b.text for b in resp.content if b.type == "text")
    gen = GeneratedEmail.model_validate(json.loads(text))
    candidate = TestCandidate.model_validate(
        {
            "id": cid,
            "email": {
                "afsender": gen.afsender,
                "emne": gen.emne,
                "modtaget": spec["modtaget"],
                "tekst": gen.tekst,
            },
            "kilde": "syntetisk",
            "forslag": gen.forslag,
            "forslag_model": resp.model,
            "spec": spec,
        }
    )
    return Result(candidate, resp.usage.input_tokens, resp.usage.output_tokens)


# Groft skøn pr. mail (system-prompt med guide, spec, thinking og output).
EST_INPUT_TOKENS = 2_500
EST_OUTPUT_TOKENS = 2_000


def estimate_usd(n: int, model: str) -> float:
    return config.cost_usd(model, n * EST_INPUT_TOKENS, n * EST_OUTPUT_TOKENS)


def run(
    n: int,
    seed: int,
    model: str,
    out: Path,
    workers: int,
    max_usd: float,
    dry_run: bool,
    client: Any = None,
) -> list[TestCandidate]:
    rng = random.Random(seed)
    specs = [(f"t{seed}-{i:04d}", sample_spec(rng)) for i in range(n)]
    done = {c.id for c in read_models(out, TestCandidate)}
    todo = [(cid, s) for cid, s in specs if cid not in done]

    est = estimate_usd(len(todo), model)
    print(
        f"{len(todo)} mails mangler ({len(done)} findes allerede). "
        f"Skønnet pris: ${est:.2f} (≈ {est * config.USD_TO_DKK:.0f} kr.) med {model}."
    )
    if dry_run:
        for cid, s in todo[:3]:
            print(f"\n--- {cid} ---\n{spec_prompt(s)}")
        return []
    if est > max_usd:
        sys.exit(f"Skønnet pris overstiger --max-usd {max_usd}. Afbryder.")

    if client is None:
        import anthropic

        client = anthropic.Anthropic()

    made: list[TestCandidate] = []
    spent = 0.0
    failures = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(generate_one, client, cid, s, model): cid for cid, s in todo}
        for fut in as_completed(futures):
            try:
                res = fut.result()
            except Exception as e:  # noqa: BLE001 - én fejlet mail skal ikke stoppe resten
                failures += 1
                print(f"FEJL {futures[fut]}: {e}", file=sys.stderr)
                continue
            append_model(out, res.candidate)
            made.append(res.candidate)
            spent += config.cost_usd(model, res.input_tokens, res.output_tokens)
            print(f"{len(made)}/{len(todo)}  {res.candidate.id}  ${spent:.2f}")
            if spent > max_usd:
                print("Budgettet er brugt. Stopper resten.", file=sys.stderr)
                for f in futures:
                    f.cancel()
                break
    print(f"Færdig: {len(made)} nye, {failures} fejl, faktisk pris ${spent:.2f}. Gemt i {out}")
    return made


def main() -> None:
    utf8_console()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--seed", type=int, default=5)
    p.add_argument("--model", default=config.TESTSET_GENERATOR_MODEL)
    p.add_argument("--out", type=Path, default=config.TEST_CANDIDATES)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-usd", type=float, default=15.0)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    run(a.n, a.seed, a.model, a.out, a.workers, a.max_usd, a.dry_run)


if __name__ == "__main__":
    main()
