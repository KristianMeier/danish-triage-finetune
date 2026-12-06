from __future__ import annotations

from typing import Any

import pytest


def make_triage(**overrides: Any) -> dict[str, Any]:
    base = {
        "kategori": "faktura",
        "hastighed": "høj",
        "felter": {
            "ordrenummer": None,
            "kundenummer": "K-10293",
            "beløb": 499.0,
            "dato": "2026-03-01",
        },
        "opsummering": "Kunden er trukket to gange for marts og vil have pengene tilbage.",
    }
    base.update(overrides)
    return base


def make_email(tekst: str = "Hej, I har trukket mig to gange for marts. Mvh Mette") -> dict:
    return {
        "emne": "Dobbelt træk",
        "afsender": "Mette Holm <mette@example.dk>",
        "modtaget": "2026-03-04",
        "tekst": tekst,
    }


@pytest.fixture
def triage() -> dict[str, Any]:
    return make_triage()
