"""Fortolk en models svar som triage-JSON.

Gyldighed måles i to trin: kan svaret læses som JSON, og validerer det mod `Triage`.
Metrikkerne for kategori, hastighed og felter bruger de dele, der hver for sig er gyldige,
så en model, der forstår mailen men laver en formatfejl ét sted, ikke mister alt.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from ft.schema import FIELD_NAMES, Felter, Hastighed, Kategori, Triage

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)  # tankeblokke fra fx Qwen i vLLM


@dataclass
class Parsed:
    json_ok: bool = False
    schema_ok: bool = False
    triage: Triage | None = None
    kategori: str | None = None
    hastighed: str | None = None
    felter: dict[str, Any] = field(default_factory=dict)  # kun gyldige felter
    error: str = ""


def _extract_json(text: str) -> Any:
    text = _FENCE.sub("", _THINK.sub("", text).strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Tekst før eller efter objektet: tag det yderste {...}.
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("intet JSON-objekt i svaret")
    return json.loads(text[start : end + 1])


def _valid_field(name: str, value: Any) -> tuple[bool, Any]:
    probe = {f: None for f in FIELD_NAMES} | {name: value}
    try:
        return True, getattr(Felter.model_validate(probe), name)
    except ValidationError:
        return False, None


def parse_output(text: str) -> Parsed:
    p = Parsed()
    try:
        data = _extract_json(text)
    except (ValueError, json.JSONDecodeError) as e:
        p.error = f"json: {e}"
        return p
    if not isinstance(data, dict):
        p.error = "json: svaret er ikke et objekt"
        return p
    p.json_ok = True

    try:
        p.triage = Triage.model_validate(data)
        p.schema_ok = True
    except ValidationError as e:
        p.error = f"schema: {e.error_count()} fejl"

    if data.get("kategori") in {k.value for k in Kategori}:
        p.kategori = data["kategori"]
    if data.get("hastighed") in {h.value for h in Hastighed}:
        p.hastighed = data["hastighed"]
    felter = data.get("felter")
    if isinstance(felter, dict):
        for name in FIELD_NAMES:
            if name in felter:
                ok, value = _valid_field(name, felter[name])
                if ok:
                    p.felter[name] = value
    return p
