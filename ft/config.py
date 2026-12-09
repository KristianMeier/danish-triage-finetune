"""Stier, modelnavne og priser. Nøgler læses fra .env."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
TEST_DIR = DATA_DIR / "test"
TEST_CANDIDATES = TEST_DIR / "candidates.jsonl"
TESTSET = TEST_DIR / "testset.jsonl"
TEST_DISCARDED = TEST_DIR / "discarded.jsonl"

# Claude bruges KUN til testsættet og til baselines, aldrig til data, der trænes på:
# Anthropics Usage Policy forbyder træning på output uden tilladelse (se README).
TESTSET_GENERATOR_MODEL = "claude-opus-5-5"
SONNET_MODEL = "claude-sonnet-5-5"
HAIKU_MODEL = "claude-haiku-5-5"


@dataclass(frozen=True)
class OpenModel:
    """En åben model hos en OpenAI-kompatibel udbyder."""

    model: str  # id hos udbyderen
    hf_id: str  # id på Hugging Face (licens og model card)
    license: str
    base_url: str
    api_key_env: str


# Åbne lærer-modeller (godkendt 2026-12-06). De laver alt, der trænes på: generering og
# labeling i fase 3, datakvalitetseksperimentet i fase 5 og dommer i fase 6.
# Brug IKKE Z.ai's eget API: dets vilkår forbyder træning på output.
TEACHER = OpenModel(
    model="zai-glm-5-3-flash",
    hf_id="zai-org/GLM-5.3-Flash",
    license="MIT",
    base_url="https://api.mistral.ai/v1",
    api_key_env="MISTRAL_API_KEY",
)
# Anden, uafhængig labeling. Eksempler, hvor de to er uenige, kasseres.
CHECKER = OpenModel(
    model="google/gemma-4-31B-it",
    hf_id="google/gemma-4-31B-it",
    license="Apache-2.0",
    base_url="https://api.deepinfra.com/v1/openai",
    api_key_env="DEEPINFRA_API_KEY",
)
PHASE3_MAX_USD = 30.0  # godkendt loft for hele fase 3

# Embeddings til overlap- og dublet-tjek i fase 3 (DeepInfra, OpenAI-kompatibelt).
EMBEDDING_MODEL = "BAAI/bge-m3"
EMBEDDING_BASE_URL = CHECKER.base_url
EMBEDDING_API_KEY_ENV = CHECKER.api_key_env

# GPU-udbyder: RunPod (valgt 2026-12-09). Små modeller serves med et serverless vLLM-endpoint,
# som er OpenAI-kompatibelt. Træning (fase 4+) kører på RunPod-pods.
GPU_PROVIDER = "runpod"
RUNPOD_API_KEY_ENV = "RUNPOD_API_KEY"


def runpod_base_url(endpoint_id: str | None = None) -> str:
    endpoint_id = endpoint_id or os.environ.get("RUNPOD_ENDPOINT_ID", "")
    if not endpoint_id:
        raise SystemExit("RUNPOD_ENDPOINT_ID mangler i .env")
    return f"https://api.runpod.ai/v2/{endpoint_id}/openai/v1"


# Train- og valideringsdata (fase 3). Ligger i data/, som ikke er i git.
TRAIN_DIR = DATA_DIR / "train"

# USD pr. 1M tokens (input, output), hentet 2026-12-06. Claude: API-prislisten.
# GLM: Mistral La Plateforme. Gemma og bge-m3: DeepInfra (hentet 2026-12-09).
PRICES_USD_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    TEACHER.model: (0.15, 0.50),
    CHECKER.model: (0.20, 0.40),
    EMBEDDING_MODEL: (0.01, 0.0),
}

USD_TO_DKK = 6.9  # opdateres, når prisberegningen i fase 8 laves


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    pin, pout = PRICES_USD_PER_MTOK[model]
    return (input_tokens * pin + output_tokens * pout) / 1_000_000
