from __future__ import annotations

import json
from datetime import date

import pytest
from conftest import make_triage
from pydantic import ValidationError

from ft.schema import Email, Felter, Triage, parse_danish_amount, strict_json_schema


def test_valid_triage_roundtrips(triage):
    t = Triage.model_validate(triage)
    again = Triage.model_validate_json(t.model_dump_json())
    assert again == t
    assert t.felter.dato == date(2026, 3, 1)


def test_output_json_uses_danish_keys_and_values(triage):
    dumped = json.loads(Triage.model_validate(triage).model_dump_json())
    assert dumped["hastighed"] == "høj"
    assert set(dumped["felter"]) == {"ordrenummer", "kundenummer", "beløb", "dato"}


@pytest.mark.parametrize(
    "bad",
    [
        {"kategori": "spørgsmål"},
        {"hastighed": "akut"},
        {"opsummering": "kort"},
        {"opsummering": "Første linje.\nAnden linje er ikke tilladt her."},
        {"ekstra": "felt"},
    ],
)
def test_invalid_triage_rejected(bad):
    with pytest.raises(ValidationError):
        Triage.model_validate(make_triage(**bad))


def test_felter_are_required_but_nullable():
    with pytest.raises(ValidationError):
        Felter.model_validate({"ordrenummer": None})
    f = Felter(ordrenummer="", kundenummer="  ", beløb="", dato="")
    assert f.model_dump() == {"ordrenummer": None, "kundenummer": None, "beløb": None, "dato": None}


def test_ids_are_cleaned():
    f = Felter(ordrenummer=" #DK-004512 ", kundenummer=88123, beløb=None, dato=None)
    assert f.ordrenummer == "DK-004512"
    assert f.kundenummer == "88123"


def test_negative_amount_rejected():
    with pytest.raises(ValidationError):
        Felter(ordrenummer=None, kundenummer=None, beløb=-5, dato=None)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1.299,50 kr.", 1299.5),
        ("1299.50", 1299.5),
        ("kr 450,-", 450.0),
        ("1.299", 1299.0),
        ("1,299.00 DKK", 1299.0),
        ("49,5", 49.5),
        ("1.000.000", 1_000_000.0),
        ("DKK 12.50", 12.5),
        ("3 499,00 kr", 3499.0),
    ],
)
def test_parse_danish_amount(text, expected):
    assert parse_danish_amount(text) == pytest.approx(expected)


def test_parse_amount_without_number():
    with pytest.raises(ValueError):
        parse_danish_amount("gratis")


def test_email_prompt_contains_headers():
    e = Email(emne="Hej", afsender="A <a@b.dk>", modtaget="2026-01-02", tekst="  Tekst  ")
    assert e.as_prompt() == "Fra: A <a@b.dk>\nModtaget: 2026-01-02\nEmne: Hej\n\nTekst"


def test_strict_json_schema_is_self_contained():
    schema = strict_json_schema(Triage)
    text = json.dumps(schema)
    assert "$ref" not in text and "$defs" not in text and "title" not in text
    assert schema["additionalProperties"] is False
    assert schema["required"] == ["kategori", "hastighed", "felter", "opsummering"]
    felter = schema["properties"]["felter"]
    assert felter["required"] == ["ordrenummer", "kundenummer", "beløb", "dato"]
    assert felter["additionalProperties"] is False
    assert schema["properties"]["kategori"]["enum"] == [
        "faktura", "levering", "reklamation", "opsigelse", "teknisk", "andet",
    ]
