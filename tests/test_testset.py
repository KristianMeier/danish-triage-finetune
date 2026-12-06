"""Færdig-kriteriet for fase 1: det rigtige testsæt følger schemaet.

Springes over, indtil data/test/testset.jsonl findes (data/ er ikke i git).
Kør eksplicit med:  uv run pytest -m testset -rs
"""

from __future__ import annotations

import pytest

from ft import config
from ft.data.validate import validate_examples
from ft.schema import Kategori

pytestmark = [
    pytest.mark.testset,
    pytest.mark.skipif(not config.TESTSET.exists(), reason=f"{config.TESTSET} findes ikke endnu"),
]


@pytest.fixture(scope="module")
def validated():
    return validate_examples(config.TESTSET)


def test_all_examples_follow_schema(validated):
    report, _ = validated
    assert report.errors == []


def test_no_duplicates(validated):
    report, _ = validated
    assert report.duplicate_ids == [] and report.duplicate_texts == []


def test_size_and_coverage(validated):
    report, _ = validated
    assert 150 <= report.n <= 250, f"testsættet har {report.n} eksempler, mål er 150-200"
    assert all(report.kategori.get(k.value, 0) > 0 for k in Kategori)
