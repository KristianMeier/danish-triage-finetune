"""Fase 3: generering, blind labeling, enighed, overlap-tjek og split. Ingen netværk."""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import make_triage

from ft import config
from ft.data import generate as gen
from ft.data.dedup import dedup, max_similarity, near_duplicates
from ft.data.io import read_models
from ft.data.split import stratified_split
from ft.eval.backends import make_backend
from ft.schema import Triage


class FakeChat:
    """Lærer: skriver mails og labeler. Kontrol: uenig om hastighed på mails med 'uenig'."""

    def __init__(self, role: str):
        self.role, self.calls = role, []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        user = kw["messages"][-1]["content"]
        if "Skriv én kunde-e-mail" in user:
            n = len(self.calls)
            word = "uenig" if n % 4 == 0 else "enig"
            payload = {"afsender": "Ole <ole@example.dk>", "emne": f"Sag {n}",
                       "tekst": f"Mail nummer {n} om en faktura, {word}, unik tekst {n * 7919}"}
        else:
            hastighed = "lav" if self.role == "checker" and "uenig" in user else "høj"
            payload = make_triage(hastighed=hastighed)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)),
                                     finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=2000, completion_tokens=500), model=kw["model"],
        )


def test_pipeline_generate_label_agree(tmp_path):
    ps = gen.paths(tmp_path)
    ledger = gen.SpendLedger(ps["spend"], max_usd=5)
    teacher = FakeChat("teacher")
    gen.generate_stage(8, 1000, ps["emails"], ledger, workers=2,
                       backend=gen.make_generator(client=teacher))
    emails = read_models(ps["emails"], gen.TrainEmail)
    assert len(emails) == 8 and all(e.id.startswith("g1000-") for e in emails)
    assert teacher.calls[0]["response_format"]["json_schema"]["schema"] == gen.GEN_SCHEMA
    assert teacher.calls[0]["temperature"] == 1.0

    gen.label_stage(emails, ps["glm"], gen.make_labeler("glm", client=FakeChat("teacher")),
                    ledger)
    gen.label_stage(emails, ps["gemma"], gen.make_labeler("gemma", client=FakeChat("checker")),
                    ledger)
    report = gen.agree_stage(emails, read_models(ps["glm"], gen.LabelRow),
                             read_models(ps["gemma"], gen.LabelRow), ps["agreed"])
    agreed = read_models(ps["agreed"], gen.TrainExample)
    n_uenig = sum("uenig" in e.email.tekst for e in emails)
    assert n_uenig > 0
    assert report["beholdt"] == len(agreed) == 8 - n_uenig
    assert report["uenighed_pr_felt"] == {"hastighed": n_uenig}

    # Forbruget er gemt og tæller samme kald som de falske klienter fik.
    spend = json.loads(ps["spend"].read_text())
    assert spend[config.TEACHER.model]["calls"] == 16 and spend[config.CHECKER.model]["calls"] == 8
    # Genoptagelse: intet nyt at lave.
    assert gen.generate_stage(8, 1000, ps["emails"], ledger, backend=gen.make_generator(
        client=teacher)) == []


def test_ledger_refuses_over_cap(tmp_path):
    ledger = gen.SpendLedger(tmp_path / "spend.json", max_usd=1)
    ledger.add(config.TEACHER.model, 1_000_000, 1_000_000)  # $0.65
    with pytest.raises(SystemExit, match="loftet"):
        ledger.check(0.5)
    assert gen.SpendLedger(tmp_path / "spend.json").total == pytest.approx(0.65)


def test_disagreements_compare_fields_leniently():
    a = Triage.model_validate(make_triage())
    b = Triage.model_validate(make_triage(felter={"ordrenummer": None, "kundenummer": "k10293",
                                                  "beløb": 499.0, "dato": "2026-03-01"}))
    assert gen.disagreements(a, b) == []
    c = Triage.model_validate(make_triage(kategori="levering"))
    assert gen.disagreements(a, c) == ["kategori"]


# --- overlap og dubletter -------------------------------------------------

def fake_embed(texts):
    """Samme tekst giver samme vektor; forskellige tekster er næsten ortogonale."""
    vecs = []
    for t in texts:
        seed = int(hashlib.sha1(t.strip().lower().encode()).hexdigest()[:8], 16)
        vecs.append(np.random.default_rng(seed).standard_normal(256))
    m = np.asarray(vecs, dtype=np.float32)
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def _example(i, tekst, kategori="faktura"):
    return gen.TrainExample(
        id=f"g-{i}", email={"emne": "x", "afsender": "a@b.dk", "modtaget": "2026-01-01",
                            "tekst": tekst},
        label=make_triage(kategori=kategori), spec={"kategori": kategori}, generator="glm",
        labelers=["glm", "gemma"],
    )


def test_dedup_removes_test_overlap_and_duplicates():
    test_texts = [f"testmail nummer {i} om noget helt andet end træning" for i in range(10)]
    examples = [
        _example(0, "en helt almindelig træningsmail om en pakke der er forsinket"),
        _example(1, test_texts[3].upper()),  # samme som en testmail
        _example(2, "en helt almindelig træningsmail om en pakke der er forsinket"),  # dublet
        _example(3, "kunden vil opsige sit abonnement fra næste måned tak", "opsigelse"),
    ]
    keep, report = dedup(examples, test_texts, embed_fn=fake_embed)
    assert [e.id for e in keep] == ["g-0", "g-3"]
    assert report["fjernet_ligner_test"] == 1 and report["fjernet_dubletter"] == 1


def test_dedup_requires_test_set():
    with pytest.raises(SystemExit, match="Testsættet mangler"):
        dedup([_example(0, "noget")], [], embed_fn=fake_embed)


def test_similarity_helpers():
    e = fake_embed(["a", "b", "a", "c"])
    assert near_duplicates(e, 0.99) == {2}
    assert max_similarity(e[:1], e[1:2])[0] < 0.5


def test_stratified_split_keeps_proportions_and_is_disjoint():
    examples = [_example(i, f"mail {i}", "faktura" if i % 3 else "teknisk") for i in range(300)]
    train, val = stratified_split(examples, 60, seed=1)
    assert len(train) + len(val) == 300 and not {e.id for e in train} & {e.id for e in val}
    assert sum(e.label.kategori.value == "teknisk" for e in val) == 20
    assert stratified_split(examples, 60, seed=1)[1] == val  # deterministisk


def test_runpod_backend_url(monkeypatch):
    monkeypatch.setenv("RUNPOD_ENDPOINT_ID", "abc123")
    monkeypatch.setenv("RUNPOD_API_KEY", "test")
    b = make_backend("runpod:Qwen/Qwen3.5-4B")
    assert b.base_url == "https://api.runpod.ai/v2/abc123/openai/v1"
    assert b.model == "Qwen/Qwen3.5-4B" and b.price_key is None
