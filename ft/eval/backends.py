"""Model-backends til eval. Alle har `complete(system, messages) -> Completion`.

- `ClaudeBackend`: Claude via Anthropic-SDK'et (baselines).
- `OpenAICompatBackend`: alt med et OpenAI-kompatibelt chat-endpoint: lærer-modellerne hos
  Mistral og DeepInfra, og de små modeller i vLLM eller Ollama.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

from ft import config
from ft.eval.prompts import TRIAGE_SCHEMA

# Modeller med server-side fallback ved afvisning. Haiku 5.5 har ingen.
_FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5"}


@dataclass
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    served_model: str
    stop_reason: str


class ClaudeBackend:
    def __init__(
        self,
        model: str,
        effort: str = "low",
        structured: bool = False,
        max_tokens: int = 4096,
        client: Any = None,
    ):
        self.model = model
        self.effort = effort
        self.structured = structured
        self.max_tokens = max_tokens
        self.price_key: str | None = model
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client = client

    def describe(self) -> dict[str, Any]:
        return {"backend": "claude", "model": self.model, "effort": self.effort,
                "structured": self.structured}

    def complete(self, system: str, messages: list[dict[str, str]]) -> Completion:
        output_config: dict[str, Any] = {"effort": self.effort}
        if self.structured:
            output_config["format"] = {"type": "json_schema", "schema": TRIAGE_SCHEMA}
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": messages,
            "output_config": output_config,
        }
        if self.model in _FALLBACK_MODELS:
            # Svar fra en fallback-model markeres via served_model og tælles i rapporten.
            kwargs |= {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
        t0 = time.perf_counter()
        resp = self.client.beta.messages.create(**kwargs)
        latency = time.perf_counter() - t0
        text = "".join(b.text for b in resp.content if b.type == "text")
        return Completion(
            text=text,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            latency_s=latency,
            served_model=resp.model,
            stop_reason=resp.stop_reason or "",
        )


class OpenAICompatBackend:
    def __init__(
        self,
        model: str,
        base_url: str,
        api_key_env: str | None = None,
        structured: bool = False,
        max_tokens: int = 8192,
        extra_body: dict[str, Any] | None = None,
        price_key: str | None = None,
        client: Any = None,
        schema: dict[str, Any] | None = None,
        temperature: float = 0,
    ):
        self.model = model
        self.base_url = base_url
        self.structured = structured
        self.schema = schema or TRIAGE_SCHEMA
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.extra_body = extra_body or {}
        self.price_key = price_key
        if client is None:
            from openai import OpenAI

            key = os.environ.get(api_key_env, "") if api_key_env else "ingen-nøgle"
            if api_key_env and not key:
                raise SystemExit(f"{api_key_env} mangler i .env")
            client = OpenAI(base_url=base_url, api_key=key, max_retries=3)
        self.client = client

    def describe(self) -> dict[str, Any]:
        return {"backend": "openai-compat", "model": self.model, "base_url": self.base_url,
                "structured": self.structured, "extra_body": self.extra_body}

    def complete(self, system: str, messages: list[dict[str, str]]) -> Completion:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, *messages],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        if self.structured:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "svar", "schema": self.schema, "strict": True},
            }
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body
        t0 = time.perf_counter()
        resp = self.client.chat.completions.create(**kwargs)
        latency = time.perf_counter() - t0
        choice = resp.choices[0]
        usage = resp.usage
        return Completion(
            text=choice.message.content or "",
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            latency_s=latency,
            served_model=resp.model or self.model,
            stop_reason=choice.finish_reason or "",
        )


LOCAL_BASE_URL = os.environ.get("LOCAL_LLM_BASE_URL", "http://localhost:8000/v1")  # vLLM


def make_backend(name: str, structured: bool = False, effort: str = "low") -> Any:
    """Navne: sonnet, haiku, opus, glm, gemma, runpod:<model-id> eller local:<model-id>."""
    claude = {"sonnet": config.SONNET_MODEL, "haiku": config.HAIKU_MODEL,
              "opus": config.TESTSET_GENERATOR_MODEL}
    if name in claude:
        return ClaudeBackend(claude[name], effort=effort, structured=structured)
    if name in ("glm", "gemma"):
        m = config.TEACHER if name == "glm" else config.CHECKER
        # GLM tænker altid; laveste niveau holder pris og latency nede.
        extra = {"reasoning_effort": "low"} if name == "glm" else None
        return OpenAICompatBackend(m.model, m.base_url, m.api_key_env, structured=structured,
                                   extra_body=extra, price_key=m.model)
    # Qwen3.5 tænker som standard. Til triage slås det fra, så svaret er ren JSON.
    no_think = {"chat_template_kwargs": {"enable_thinking": False}}
    if name.startswith("runpod:"):
        # Serverless vLLM-endpoint på RunPod. Pris beregnes i fase 8 ud fra GPU-tid.
        return OpenAICompatBackend(name.removeprefix("runpod:"), config.runpod_base_url(),
                                   config.RUNPOD_API_KEY_ENV, structured=structured,
                                   extra_body=no_think, price_key=None)
    if name.startswith("local:"):
        return OpenAICompatBackend(name.removeprefix("local:"), LOCAL_BASE_URL,
                                   structured=structured, extra_body=no_think, price_key=None)
    raise SystemExit(f"Ukendt model: {name}")
