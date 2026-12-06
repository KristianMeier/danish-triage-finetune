"""Generator, validering og labeling-lager, uden netværk (Claude-klienten er en fake)."""

from __future__ import annotations

import json
import random
from types import SimpleNamespace

import pytest
from conftest import make_email, make_triage

from ft.data.generate_testset import GEN_SCHEMA, run, sample_spec, spec_prompt
from ft.data.io import read_models, write_models
from ft.data.validate import validate_examples
from ft.label.store import Store, changed_fields
from ft.schema import LabeledExample, TestCandidate, Triage


class FakeMessages:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        payload = {
            "afsender": "Ole <ole@example.dk>",
            "emne": f"Sag {len(self.calls)}",
            "tekst": f"Hej, dette er mail nummer {len(self.calls)}.",
            "forslag": make_triage(),
        }
        return SimpleNamespace(
            stop_reason="end_turn",
            stop_details=None,
            model=kwargs["model"],
            content=[
                SimpleNamespace(type="thinking", thinking=""),
                SimpleNamespace(type="text", text=json.dumps(payload, ensure_ascii=False)),
            ],
            usage=SimpleNamespace(input_tokens=2000, output_tokens=1000),
        )


class FakeClient:
    def __init__(self):
        self.beta = SimpleNamespace(messages=FakeMessages())


def test_sample_spec_is_deterministic_and_covers_classes():
    a = [sample_spec(random.Random(1)) for _ in range(1)]
    b = [sample_spec(random.Random(1)) for _ in range(1)]
    assert a == b
    rng = random.Random(0)
    specs = [sample_spec(rng) for _ in range(300)]
    assert {s["kategori"] for s in specs} == {
        "faktura", "levering", "reklamation", "opsigelse", "teknisk", "andet",
    }
    assert {s["hastighed"] for s in specs} == {"lav", "normal", "høj"}
    assert "Felter der IKKE må stå i mailen" in spec_prompt(specs[0])


def test_generator_writes_candidates_and_resumes(tmp_path):
    out = tmp_path / "candidates.jsonl"
    client = FakeClient()
    made = run(n=5, seed=1, model="claude-opus-5-5", out=out, workers=2, max_usd=5,
               dry_run=False, client=client)
    assert len(made) == 5
    call = client.beta.messages.calls[0]
    assert call["output_config"]["format"]["schema"] == GEN_SCHEMA
    assert call["fallbacks"] == "default"
    cands = read_models(out, TestCandidate)
    assert {c.id for c in cands} == {f"t1-{i:04d}" for i in range(5)}
    assert all(c.forslag is not None and c.kilde == "syntetisk" for c in cands)
    # Anden kørsel laver ingenting, fordi alle id'er findes.
    again = run(n=5, seed=1, model="claude-opus-5-5", out=out, workers=2, max_usd=5,
                dry_run=False, client=client)
    assert again == [] and len(client.beta.messages.calls) == 5


def test_generator_refuses_when_estimate_exceeds_budget(tmp_path):
    with pytest.raises(SystemExit):
        run(n=200, seed=1, model="claude-opus-5-5", out=tmp_path / "c.jsonl", workers=1,
            max_usd=1, dry_run=False, client=FakeClient())


def test_generator_respects_budget_during_run(tmp_path, monkeypatch):
    import ft.data.generate_testset as gen

    monkeypatch.setattr(gen, "EST_INPUT_TOKENS", 1)  # lad forhåndsskønnet slippe igennem
    monkeypatch.setattr(gen, "EST_OUTPUT_TOKENS", 1)
    out = tmp_path / "c.jsonl"
    client = FakeClient()
    # Hver fake-mail koster 2000*4/1e6 + 1000*20/1e6 = $0.028
    made = run(n=10, seed=2, model="claude-opus-5-5", out=out, workers=1, max_usd=0.05,
               dry_run=False, client=client)
    assert 1 <= len(made) < 10


def _candidate(cid: str, tekst: str) -> TestCandidate:
    return TestCandidate(
        id=cid, email=make_email(tekst), kilde="syntetisk",
        forslag=Triage.model_validate(make_triage()), forslag_model="claude-opus-5-5",
    )


def test_store_label_discard_cycle(tmp_path):
    store = Store(tmp_path / "c.jsonl", tmp_path / "t.jsonl", tmp_path / "d.jsonl")
    c1, c2 = _candidate("a", "første mail om faktura"), _candidate("b", "anden mail om levering")
    write_models(store.candidates_path, [c1, c2])

    rettet = Triage.model_validate(make_triage(kategori="levering"))
    ex = store.save_label(c1, rettet, " ok ")
    assert ex.ændret_fra_forslag["kategori"] is True
    assert ex.ændret_fra_forslag["beløb"] is False
    assert ex.kommentar == "ok"

    store.discard(c2)
    assert set(store.labeled()) == {"a"} and set(store.discarded()) == {"b"}

    # Ombestemmer sig: labeler den kasserede, og kasserer den labelede.
    store.save_label(c2, rettet)
    store.discard(c1)
    assert set(store.labeled()) == {"b"} and set(store.discarded()) == {"a"}


def test_changed_fields_without_forslag():
    assert changed_fields(None, Triage.model_validate(make_triage())) is None


def _labeled(cid: str, tekst: str, kategori: str = "faktura") -> LabeledExample:
    return LabeledExample(
        id=cid, email=make_email(tekst), label=make_triage(kategori=kategori),
        kilde="syntetisk", labeled_at="2026-12-06T10:00:00+01:00",
    )


def test_validate_finds_duplicates_and_errors(tmp_path):
    path = tmp_path / "t.jsonl"
    long_text = " ".join(f"ord{i}" for i in range(60))
    rows = [
        _labeled("a", long_text),
        _labeled("b", long_text.upper()),  # samme tekst efter normalisering
        _labeled("c", long_text + " ekstra"),  # næsten-dublet
        _labeled("d", "helt anden mail om en pakke der ikke er kommet", "levering"),
        _labeled("d", "dublet-id men anden tekst om login der fejler", "teknisk"),
    ]
    write_models(path, rows)
    with path.open("a", encoding="utf-8") as f:
        bad = rows[0].model_dump(mode="json") | {"id": "e"}
        bad["label"]["kategori"] = "ukendt"
        f.write(json.dumps(bad, ensure_ascii=False) + "\n")

    report, examples = validate_examples(path)
    assert not report.ok
    assert len(examples) == 5 and len(report.errors) == 1
    assert report.duplicate_ids == ["d"]
    assert ("a", "b") in report.duplicate_texts
    assert any({x, y} == {"a", "c"} for x, y, _ in report.near_duplicates)
    assert report.kategori["faktura"] == 3
    assert any("opsigelse" in w for w in report.warnings)
    assert "FEJL" in report.format()
