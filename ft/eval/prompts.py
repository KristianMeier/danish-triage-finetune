"""Prompts til triage: samme system-prompt og few-shot-eksempler for alle modeller.

Few-shot-eksemplerne i `ft/prompts/fewshot.jsonl` er håndskrevne og ligger uden for testsættet.
`run_eval` tjekker, at de ikke ligner nogen mail i det sæt, der evalueres på.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from ft.data.io import read_models
from ft.schema import Email, Triage, strict_json_schema

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
GUIDE_PATH = PROMPTS_DIR / "labeling_guide.md"
FEWSHOT_PATH = PROMPTS_DIR / "fewshot.jsonl"

TRIAGE_SCHEMA = strict_json_schema(Triage)


class FewShot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    email: Email
    label: Triage


def load_fewshot(path: Path = FEWSHOT_PATH) -> list[FewShot]:
    return read_models(path, FewShot)


def system_prompt() -> str:
    guide = GUIDE_PATH.read_text(encoding="utf-8")
    return (
        "Du sorterer danske kunde-e-mails for en kundeservice. Læs mailen og svar med ét "
        "JSON-objekt og intet andet: ingen forklaring og ingen kodeblok.\n\n"
        "JSON-objektet har præcis disse nøgler:\n"
        '- "kategori": en af "faktura", "levering", "reklamation", "opsigelse", "teknisk", '
        '"andet"\n'
        '- "hastighed": en af "lav", "normal", "høj"\n'
        '- "felter": et objekt med "ordrenummer" (tekst), "kundenummer" (tekst), '
        '"beløb" (tal) og "dato" (ÅÅÅÅ-MM-DD). Står et felt ikke i mailen, er værdien null.\n'
        '- "opsummering": én sætning på dansk.\n\n'
        "Følg labeling-guiden herunder.\n\n"
        f"{guide}"
    )


def format_label(label: Triage) -> str:
    return json.dumps(label.model_dump(mode="json"), ensure_ascii=False)


def build_messages(email: Email, shots: list[FewShot]) -> list[dict[str, str]]:
    """Few-shot som tidligere bruger/assistent-ture, derefter mailen der skal sorteres."""
    messages: list[dict[str, str]] = []
    for s in shots:
        messages.append({"role": "user", "content": s.email.as_prompt()})
        messages.append({"role": "assistant", "content": format_label(s.label)})
    messages.append({"role": "user", "content": email.as_prompt()})
    return messages
