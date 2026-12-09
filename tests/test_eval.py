"""Eval: parsing, metrikker, prompts, backends og kørsel. Ingen netværk (klienterne er fakes)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from conftest import make_email, make_triage

from ft.eval import run_eval
from ft.eval.backends import ClaudeBackend, Completion, OpenAICompatBackend
from ft.eval.metrics import classification_report, field_equal, field_report, percentile
from ft.eval.parse import parse_output
from ft.eval.prompts import TRIAGE_SCHEMA, build_messages, load_fewshot, system_prompt
from ft.schema import Email, Kategori

GOOD = json.dumps(make_triage(), ensure_ascii=False)


# --- parsing ---------------------------------------------------------------

@pytest.mark.parametrize("text", [
    GOOD,
    f"```json\n{GOOD}\n```",
    f"<think>hmm, en faktura</think>\n{GOOD}",
    f"Her er svaret:\n{GOOD}\nHåber det hjælper.",
])
def test_parse_accepts_common_wrappings(text):
    p = parse_output(text)
    assert p.json_ok and p.schema_ok and p.triage is not None
    assert p.kategori == "faktura" and p.felter["beløb"] == 499.0


def test_parse_invalid_json():
    p = parse_output("kategori: faktura")
    assert not p.json_ok and not p.schema_ok and p.kategori is None


def test_parse_keeps_valid_parts_when_schema_fails():
    data = make_triage(opsummering="x" * 400, hastighed="akut")  # to schema-fejl
    data["felter"]["dato"] = "i går"  # ugyldig dato
    p = parse_output(json.dumps(data))
    assert p.json_ok and not p.schema_ok
    assert p.kategori == "faktura" and p.hastighed is None
    assert "dato" not in p.felter and p.felter["kundenummer"] == "K-10293"


# --- metrikker ------------------------------------------------------------

def test_classification_report_counts_invalid_as_wrong():
    gold = ["faktura", "faktura", "levering", "teknisk"]
    pred = ["faktura", None, "levering", "levering"]
    r = classification_report(gold, pred, [k.value for k in Kategori])
    assert r["accuracy"] == 0.5
    assert r["per_label"]["faktura"]["recall"] == 0.5
    assert r["per_label"]["levering"]["precision"] == 0.5
    assert r["per_label"]["teknisk"]["f1"] == 0.0
    # gennemsnit over faktura (0.667), levering (0.667), teknisk (0)
    assert r["macro_f1"] == pytest.approx((2 / 3 + 2 / 3 + 0) / 3)
    assert r["confusion"]["faktura->ugyldig"] == 1


def test_field_report_wrong_value_is_fp_and_fn():
    gold = [{"ordrenummer": "A-1", "beløb": 10.0}, {"ordrenummer": None}, {"ordrenummer": "B2"}]
    pred = [{"ordrenummer": "a1", "beløb": 10.004}, {"ordrenummer": "X9"}, {"ordrenummer": "C3"}]
    r = field_report(gold, pred)
    o = r["per_field"]["ordrenummer"]
    # tp=1 (a1), fp=2 (X9, C3), fn=1 (B2)
    assert o["precision"] == pytest.approx(1 / 3) and o["recall"] == pytest.approx(1 / 2)
    assert r["per_field"]["beløb"]["f1"] == 1.0
    assert r["per_field"]["dato"]["support"] == 0


def test_field_equal_rules():
    assert field_equal("kundenummer", "K-10293", "k 10293")
    assert not field_equal("beløb", 100.0, 100.02)
    assert field_equal("dato", "2026-03-01", "2026-03-01")
    assert field_equal("dato", None, None) and not field_equal("dato", None, "2026-03-01")


def test_percentile():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([5.0], 95) == 5.0


# --- prompts --------------------------------------------------------------

def test_fewshot_covers_every_category_and_validates():
    shots = load_fewshot()
    assert len(shots) == 6
    assert {s.label.kategori.value for s in shots} == {k.value for k in Kategori}


def test_build_messages_alternates_and_ends_with_user():
    shots = load_fewshot()[:2]
    msgs = build_messages(Email.model_validate(make_email("Hvor er min pakke?")), shots)
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant", "user"]
    assert json.loads(msgs[1]["content"])["kategori"] == shots[0].label.kategori.value
    assert "Hvor er min pakke?" in msgs[-1]["content"]
    assert "reklamation" in system_prompt() and "ét JSON-objekt" in system_prompt()


# --- backends -------------------------------------------------------------

class FakeAnthropic:
    def __init__(self, text=GOOD, model=None):
        self.calls = []
        self.text, self.model = text, model
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(
            content=[SimpleNamespace(type="thinking", thinking=""),
                     SimpleNamespace(type="text", text=self.text)],
            usage=SimpleNamespace(input_tokens=1000, output_tokens=100),
            model=self.model or kw["model"], stop_reason="end_turn",
        )


def test_claude_backend_request_shape():
    fake = FakeAnthropic()
    sonnet = ClaudeBackend("claude-sonnet-5-5", structured=True, client=fake)
    c = sonnet.complete("sys", [{"role": "user", "content": "hej"}])
    kw = fake.calls[-1]
    assert kw["fallbacks"] == "default" and kw["betas"] == ["server-side-fallback-2026-07-01"]
    assert kw["output_config"] == {"effort": "low",
                                   "format": {"type": "json_schema", "schema": TRIAGE_SCHEMA}}
    assert "thinking" not in kw and "temperature" not in kw
    assert c.text == GOOD and c.input_tokens == 1000

    ClaudeBackend("claude-haiku-5-5", client=fake).complete("sys", [])
    kw = fake.calls[-1]
    assert "fallbacks" not in kw and "format" not in kw["output_config"]


class FakeOpenAI:
    def __init__(self):
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=GOOD), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=900, completion_tokens=80), model=kw["model"],
        )


def test_openai_backend_request_shape():
    fake = FakeOpenAI()
    b = OpenAICompatBackend("m", "http://x/v1", structured=True,
                            extra_body={"reasoning_effort": "low"}, client=fake)
    c = b.complete("sys", [{"role": "user", "content": "hej"}])
    kw = fake.calls[-1]
    assert kw["messages"][0] == {"role": "system", "content": "sys"}
    assert kw["response_format"]["json_schema"]["schema"] == TRIAGE_SCHEMA
    assert kw["extra_body"] == {"reasoning_effort": "low"} and kw["temperature"] == 0
    assert c.output_tokens == 80


def test_sdk_clients_import():
    """Fanger installationsfejl, fx Windows' grænse på 260 tegn i stier."""
    import anthropic
    import openai

    assert anthropic.Anthropic(api_key="x").beta.messages
    assert openai.OpenAI(api_key="x", base_url="http://localhost:1/v1").chat.completions


# --- kørsel ---------------------------------------------------------------

class ScriptedBackend:
    """Svarer forkert på hver tredje mail og ugyldigt på hver femte."""

    model = "fake"
    price_key = "claude-haiku-5-5"

    def __init__(self):
        self.n = 0

    def describe(self):
        return {"backend": "fake"}

    def complete(self, system, messages):
        self.n += 1
        text = GOOD
        if "#3" in messages[-1]["content"]:
            text = json.dumps(make_triage(kategori="levering"))
        if "#5" in messages[-1]["content"]:
            text = "beklager, det ved jeg ikke"
        return Completion(text, 1000, 100, 0.1 * self.n, "fake", "end_turn")


def _examples(n):
    return [run_eval.EvalExample(id=f"e{i}", email=make_email(f"Faktura-sag nummer #{i} om "
                                                                  f"en dobbelt betaling {i}"),
                                 label=make_triage()) for i in range(1, n + 1)]


def test_run_writes_summary_and_resumes(tmp_path):
    examples = _examples(6)
    backend = ScriptedBackend()
    s = run_eval.run("t", backend, examples, [], tmp_path, workers=1, max_usd=1)
    assert s["n"] == 6
    assert s["json_ok_rate"] == pytest.approx(5 / 6)
    assert s["kategori"]["accuracy"] == pytest.approx(4 / 6)
    assert s["usd_per_1000_calls"] == pytest.approx((1000 * 0.10 + 100 * 0.50) / 1e6 * 1000)
    assert (tmp_path / "summary.json").exists()

    again = run_eval.run("t", backend, examples, [], tmp_path, workers=1, max_usd=1)
    assert backend.n == 6 and again["n"] == 6
    assert "| t | 6 |" in run_eval.table(tmp_path.parent)


def test_run_refuses_fewshot_that_overlaps_eval_set(tmp_path):
    shots = load_fewshot()[:1]
    leak = run_eval.EvalExample(id="leak", email=shots[0].email, label=shots[0].label)
    with pytest.raises(SystemExit, match="ligner"):
        run_eval.run("t", ScriptedBackend(), [leak], shots, tmp_path)
