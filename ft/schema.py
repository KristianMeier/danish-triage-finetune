"""Output-schema for dansk kundeservice-triage.

Modellen (Claude eller en lille fine-tunet model) får en e-mail og skal svare med JSON,
der validerer mod `Triage`. Samme schema bruges til testsæt, træningsdata, eval og serving.
"""

from __future__ import annotations

import copy
import re
from datetime import date, datetime
from enum import StrEnum
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Kategori(StrEnum):
    FAKTURA = "faktura"
    LEVERING = "levering"
    REKLAMATION = "reklamation"
    OPSIGELSE = "opsigelse"
    TEKNISK = "teknisk"
    ANDET = "andet"


class Hastighed(StrEnum):
    LAV = "lav"
    NORMAL = "normal"
    HOEJ = "høj"


def _blank_to_none(v: Any) -> Any:
    if isinstance(v, str):
        v = v.strip()
        return v or None
    return v


class Felter(BaseModel):
    """Felter, der står eksplicit i e-mailen. Mangler et felt, er værdien null."""

    model_config = ConfigDict(extra="forbid")

    ordrenummer: str | None = Field(description="Ordrenummer som skrevet i mailen, uden '#'.")
    kundenummer: str | None = Field(description="Kundenummer som skrevet i mailen.")
    beløb: float | None = Field(description="Det beløb sagen handler om, som tal (1299.5).")
    dato: date | None = Field(description="Den dato sagen handler om, ISO-format (ÅÅÅÅ-MM-DD).")

    @field_validator("ordrenummer", "kundenummer", mode="before")
    @classmethod
    def _clean_id(cls, v: Any) -> Any:
        v = _blank_to_none(v)
        if isinstance(v, str):
            v = v.lstrip("#").strip()
            return v or None
        if isinstance(v, int):
            return str(v)
        return v

    @field_validator("beløb", mode="before")
    @classmethod
    def _clean_amount(cls, v: Any) -> Any:
        v = _blank_to_none(v)
        if isinstance(v, str):
            return parse_danish_amount(v)
        return v

    @field_validator("beløb")
    @classmethod
    def _round_amount(cls, v: float | None) -> float | None:
        if v is None:
            return None
        if v < 0:
            raise ValueError("beløb kan ikke være negativt")
        return round(v, 2)

    @field_validator("dato", mode="before")
    @classmethod
    def _clean_date(cls, v: Any) -> Any:
        return _blank_to_none(v)


class Triage(BaseModel):
    """Det samlede svar for én e-mail."""

    model_config = ConfigDict(extra="forbid")

    kategori: Kategori
    hastighed: Hastighed
    felter: Felter
    opsummering: str = Field(
        min_length=10,
        max_length=300,
        description="Én sætning på dansk, der opsummerer henvendelsen.",
    )

    @field_validator("opsummering")
    @classmethod
    def _one_line(cls, v: str) -> str:
        v = v.strip()
        if "\n" in v:
            raise ValueError("opsummering skal være én sætning uden linjeskift")
        return v


class Email(BaseModel):
    """En indkommen kunde-e-mail. `as_prompt()` er den tekst, modellerne ser."""

    model_config = ConfigDict(extra="forbid")

    emne: str
    afsender: str
    modtaget: date
    tekst: str = Field(min_length=1)

    def as_prompt(self) -> str:
        return (
            f"Fra: {self.afsender}\n"
            f"Modtaget: {self.modtaget.isoformat()}\n"
            f"Emne: {self.emne}\n\n"
            f"{self.tekst.strip()}"
        )


class TestCandidate(BaseModel):
    """En e-mail, der venter på manuel labeling. `forslag` er valgfrit (rigtige mails har ingen)."""

    __test__: ClassVar[bool] = False  # navnet starter med "Test"; pytest skal ikke samle den

    model_config = ConfigDict(extra="forbid")

    id: str
    email: Email
    kilde: Literal["syntetisk", "rigtig"]
    forslag: Triage | None = None
    forslag_model: str | None = None
    spec: dict[str, Any] = Field(default_factory=dict)


class LabeledExample(BaseModel):
    """Et manuelt labelet eksempel i testsættet."""

    model_config = ConfigDict(extra="forbid")

    id: str
    email: Email
    label: Triage
    kilde: Literal["syntetisk", "rigtig"]
    forslag_model: str | None = None
    ændret_fra_forslag: dict[str, bool] | None = None
    kommentar: str = ""
    labeled_at: datetime


# ---------------------------------------------------------------------------
# Hjælpere
# ---------------------------------------------------------------------------

_AMOUNT_RE = re.compile(r"-?\d[\d.,\s]*")


def parse_danish_amount(text: str) -> float:
    """Fortolk beløb skrevet på dansk eller engelsk: '1.299,50 kr.', '1299.50', 'kr 450,-'.

    Regel: Står både '.' og ',' i tallet, er det sidst forekommende decimaltegnet.
    Står kun ét af dem: forekommer det flere gange, eller følger der præcis tre cifre,
    er det tusindtalsseparator ('1.299', '1.000.000'); ellers decimaltegn ('49,5', '12.50').
    """
    m = _AMOUNT_RE.search(text.replace(" ", " "))
    if not m:
        raise ValueError(f"kan ikke finde et beløb i {text!r}")
    s = m.group(0).replace(" ", "").rstrip(".,")
    if "," in s and "." in s:
        dec = "," if s.rfind(",") > s.rfind(".") else "."
        thou = "." if dec == "," else ","
        s = s.replace(thou, "").replace(dec, ".")
    elif "," in s or "." in s:
        sep = "," if "," in s else "."
        head, _, tail = s.rpartition(sep)
        if s.count(sep) > 1 or len(tail) == 3:
            s = s.replace(sep, "")
        else:
            s = head + "." + tail
    return float(s)


def strict_json_schema(model: type[BaseModel]) -> dict[str, Any]:
    """JSON Schema til Claude structured outputs (og til constrained decoding senere).

    Inliner $defs/$ref, fjerner title/description/default/format og kræver alle felter,
    så schemaet holder sig til den delmængde, som structured outputs understøtter.
    """
    raw = model.model_json_schema()
    defs = raw.pop("$defs", {})

    def resolve(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                name = node["$ref"].split("/")[-1]
                return resolve(copy.deepcopy(defs[name]))
            out = {
                k: resolve(v)
                for k, v in node.items()
                if k not in {"title", "description", "default", "format", "minLength", "maxLength"}
            }
            if out.get("type") == "object" and "properties" in out:
                out["required"] = list(out["properties"].keys())
                out["additionalProperties"] = False
            return out
        if isinstance(node, list):
            return [resolve(x) for x in node]
        return node

    return resolve(raw)


FIELD_NAMES: tuple[str, ...] = tuple(Felter.model_fields.keys())
