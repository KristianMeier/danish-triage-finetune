# Dansk kundeservice-triage: lille fine-tunet model mod Claude

**Måler, om en lille fine-tunet open source-model kan sortere danske kunde-e-mails lige så godt som Claude, hurtigere og billigere.**

> **Resultat:** endnu intet. Projektet er i fase 1 af 9, og ingen modeller er trænet eller målt. Resultatsætningen skrives efter fase 8.

Projektet fine-tuner små open source-modeller (ca. 1B, 3–4B og 7–8B) til at læse en dansk kunde-e-mail og svare med JSON:

```json
{
  "kategori": "faktura",
  "hastighed": "høj",
  "felter": {"ordrenummer": null, "kundenummer": "K-10293", "beløb": 499.0, "dato": "2026-03-01"},
  "opsummering": "Kunden er trukket to gange for marts og vil have pengene tilbage."
}
```

Målet er at vise med tal, hvornår en lille, trænet model slår en stor model på kvalitet, hastighed og pris, og hvornår den ikke gør.

## Quickstart

Kræver Python 3.12 og [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/KristianMeier/danish-triage-finetune
cd danish-triage-finetune
uv sync
uv run pytest                     # 46 tests, ingen netværk eller nøgler

cp .env.example .env              # udfyld ANTHROPIC_API_KEY
uv run python -m ft.data.generate_testset --n 200 --dry-run   # vis plan og prisskøn
uv run python -m ft.data.generate_testset --n 200 --max-usd 15
uv run streamlit run ft/label/app.py                          # label testsættet
uv run python -m ft.data.validate data/test/testset.jsonl
```

Flere detaljer under "Fase 1" nedenfor.

## Status

| Fase | Indhold | Status |
|---|---|---|
| 1 | Schema, labeling-guide, testsæt og labeling-værktøj | Kode og tests klar. Testsættet mangler at blive genereret og labelet |
| 2 | Baselines (Claude og små modeller uden træning) | Kode og tests klar. Ikke kørt: venter på testsættet, og de små modeller venter på en GPU |
| 3 | 10.000 træningseksempler ved destillation | Kode og tests klar. Ikke kørt: overlap-tjekket kræver testsættet, og kørslen kræver nøgler til Mistral og DeepInfra |
| 4 | QLoRA-SFT på hver basismodel | Ikke startet |
| 5 | Læringskurve, LoRA-rang, kvantisering, datakvalitet | Ikke startet |
| 6 | DPO | Ikke startet |
| 7 | Fejlanalyse | Ikke startet |
| 8 | Serving med vLLM og pris pr. kald | Ikke startet |
| 9 | Udgivelse på Hugging Face og demo | Ikke startet |

## Samlet resultat

> **Ikke målt endnu.** Tabellen viser, hvad der skal måles. Der står bevidst ingen tal, heller ikke eksempeltal. Den udfyldes i fase 2 (baselines) og fase 4–8 (trænede modeller).

| Model | Makro-F1 | Gyldig JSON | Latency p50 | Pris / 1.000 kald |
|---|---|---|---|---|
| Claude Sonnet few-shot | ikke målt | ikke målt | ikke målt | ikke målt |
| Claude Haiku few-shot | ikke målt | ikke målt | ikke målt | ikke målt |
| Lille model uden træning | ikke målt | ikke målt | ikke målt | ikke målt |
| Lille model + SFT | ikke målt | ikke målt | ikke målt | ikke målt |
| Lille model + SFT + DPO | ikke målt | ikke målt | ikke målt | ikke målt |
| Samme, 4-bit | ikke målt | ikke målt | ikke målt | ikke målt |

## Fase 1: schema og testsæt

**Schema** ligger i [ft/schema.py](ft/schema.py) (`Triage`, `Felter`, `Email`). Det bruges overalt: testsæt, træningsdata, eval og serving. `strict_json_schema()` laver et selvstændigt JSON Schema, som Claude structured outputs (og senere constrained decoding i vLLM) kan bruge.

**Labeling-guiden** i [ft/prompts/labeling_guide.md](ft/prompts/labeling_guide.md) definerer kategorierne, hastighed og hvordan felterne udfyldes. Den indsættes ordret i Claude-prompts, så mennesker og modeller følger samme regler. Ret reglerne dér.

**Testsættet** består af 150–200 e-mails, der labeles manuelt og aldrig bruges til træning eller tuning af hyperparametre.

1. Kandidater: rigtige mails importeres med `ft.data.import_emails` (CSV med `emne, afsender, modtaget, tekst`). Findes der ingen, genereres realistiske mails med `ft.data.generate_testset`. Hver mail laves ud fra en seedet specifikation, der varierer kategori, hastighed, tone, længde, branche, felter og svære træk (stavefejl, blandet dansk/engelsk, flere emner, citerede mails, lokketal).
2. Labeling: alle mails gennemgås i Streamlit-værktøjet, og hver label rettes manuelt. Claudes forslag kan slås fra (blind labeling).
3. Validering: `ft.data.validate` tjekker schema, dubletter, næsten-dubletter og klassebalance. `tests/test_testset.py` er færdig-kriteriet for fasen.

Valg, der beskytter testsættets troværdighed:

- **Testsættet genereres med Claude Opus 5.5, træningsdata senere med en åben lærer-model** (se "Licenser og modelvalg"). Forskellige modelfamilier giver mindre stil-overlap mellem test og træning. Fase 3 tjekker desuden overlap med embeddings.
- **Claudes forslag er en kilde til bias.** Når mennesket starter fra Claudes label, kan testsættet komme til at favorisere Claude i baselines. Værktøjet gemmer derfor, hvilke felter der blev rettet (`ændret_fra_forslag`), så vi kan rapportere, hvor ofte forslaget var forkert, og man kan labele blindt.
- Rigtige mails ligger kun i `data/`, som ikke er i git, og udgives aldrig.

### Kør

```bash
# Pakker hentes fra offentlig PyPI. Peger UV_INDEX_URL på et internt spejl, der ikke svarer:
export UV_INDEX_URL=https://pypi.org/simple   # PowerShell: $env:UV_INDEX_URL="https://pypi.org/simple"
uv sync
cp .env.example .env        # udfyld ANTHROPIC_API_KEY

# 1. Generér kandidater (vis specifikationer og prisskøn først)
uv run python -m ft.data.generate_testset --n 200 --dry-run
uv run python -m ft.data.generate_testset --n 200 --max-usd 15

#    eller importér rigtige mails
uv run python -m ft.data.import_emails mine_mails.csv

# 2. Label
uv run streamlit run ft/label/app.py

# 3. Validér
uv run python -m ft.data.validate data/test/testset.jsonl
uv run pytest
```

Skønnet pris for 200 kandidater med Opus 5.5: ca. $10 (≈ 70 kr.). Scriptet stopper, hvis skønnet eller det faktiske forbrug overstiger `--max-usd`.

## Fase 2: baselines

[ft/eval/run_eval.py](ft/eval/run_eval.py) kører en model på et labelet datasæt og gemmer hvert svar og et resumé i `outputs/eval/<kørsel>/`. Kørsler kan genoptages.

| Model | Navn i `--model` | Hvor |
|---|---|---|
| Claude Sonnet 5.5, Haiku 5.5 | `sonnet`, `haiku` | Anthropic API |
| GLM-5.3-Flash, Gemma-4-31B (lærer og kontrol) | `glm`, `gemma` | Mistral, DeepInfra |
| Små modeller uden træning | `runpod:<model-id>`, fx `runpod:Qwen/Qwen3.5-4B` | Serverless vLLM-endpoint på RunPod (`RUNPOD_API_KEY`, `RUNPOD_ENDPOINT_ID`) |
| Samme, lokalt | `local:<model-id>` | vLLM eller Ollama på `LOCAL_LLM_BASE_URL` (standard `http://localhost:8000/v1`) |

**Måling** ([ft/eval/metrics.py](ft/eval/metrics.py)):

- **Makro-F1** for kategori og hastighed. Et ugyldigt svar tæller som forkert.
- **F1 pr. felt** og samlet (mikro). En forkert værdi tæller både som falsk positiv og falsk negativ. Id'er sammenlignes uden tegn og store bogstaver (`K-10293` = `k10293`), beløb inden for 1 øre.
- **Gyldighed i to trin**: kan svaret læses som JSON, og passer det til schemaet. Kategori, hastighed og felter scores ud fra de dele, der hver for sig er gyldige, så én formatfejl ikke skjuler, om modellen forstod mailen.
- **Latency** p50 og p95 pr. kald, og **pris pr. 1.000 kald** ud fra de faktiske tokens. For de små modeller beregnes prisen først i fase 8 ud fra GPU-tid og throughput.

**Fair sammenligning:**

- Alle modeller får samme system-prompt med labeling-guiden og de samme few-shot-eksempler ([ft/prompts/fewshot.jsonl](ft/prompts/fewshot.jsonl), seks håndskrevne mails, én pr. kategori). Kørslen afbrydes, hvis et few-shot-eksempel ligner en mail i eval-sættet.
- Standard er fri tekst (`prompt`), som måler, om modellen selv kan holde formatet. `--structured` tvinger schemaet igennem med Claude structured outputs eller constrained decoding i vLLM, som man ville gøre i drift. Begge tilstande rapporteres.
- Claude kører med effort `low`, fordi det er en klassifikationsopgave. Sonnet har server-side fallback slået til; svar fra en fallback-model tælles i `served_by_fallback`, så de kan sorteres fra. Haiku 5.5 har ingen fallback.
- De små modeller kører med `temperature=0` og uden Qwens tænkning, så svaret er ren JSON.
- Prompt og indstillinger er låst, før der køres på testsættet. Der tunes ikke på testsættet.

```bash
uv run python -m ft.eval.run_eval --model haiku --shots 0
uv run python -m ft.eval.run_eval --model haiku --shots 6
uv run python -m ft.eval.run_eval --model sonnet --shots 6 --structured
uv run python -m ft.eval.run_eval --model local:Qwen/Qwen3.5-4B --shots 6
uv run python -m ft.eval.run_eval --table        # samlet tabel i markdown
```

Skønnet pris pr. kørsel på 200 mails: Sonnet ca. $1,3–1,7, Haiku under $0,10. Alle otte Claude-baselines (to modeller, 0 og 6 shots, begge tilstande) koster ca. $6,5 (ca. 45 kr.). `--max-usd` (standard 5) stopper en kørsel, der løber løbsk.

## Fase 3: træningsdata

Tre trin i [ft/data/generate.py](ft/data/generate.py), alle med åbne modeller og alle genoptagelige:

1. **generate:** GLM-5.3-Flash skriver mails ud fra seedede specifikationer med samme fordeling som testsættet, men andre seeds (testsættet bruger seed 5, træningsdata seed 1000).
2. **label:** GLM og Gemma-4-31B labeler hver mail *blindt*, uden at se specifikationen, med samme prompt og few-shot som i eval. Så er labels ikke bare en gentagelse af, hvad generatoren fik besked på.
3. **agree:** kun mails, hvor de to modeller er enige om kategori, hastighed og alle fire felter, beholdes (med GLM's label). Rapporten viser enighed pr. felt, og hvor ofte labelen matcher specifikationens kategori.

Derefter fjerner [ft/data/dedup.py](ft/data/dedup.py) træningsmails, der ligner testsættet (cosinus ≥ 0,90 med BAAI/bge-m3-embeddings eller ordoverlap ≥ 0,5), og næsten-dubletter (cosinus ≥ 0,95). Testsættet omfatter alle kandidat-mails, også kasserede, og few-shot-eksemplerne. Rapporten viser fordelingen af lighed mod testsættet, så tærsklen kan efterprøves. Til sidst deler [ft/data/split.py](ft/data/split.py) i train og validering (500), stratificeret efter kategori.

**Budget:** alle kald tælles i `data/train/spend.json`, og et trin starter ikke, hvis forbruget vil gå over loftet på $30. Skøn: ca. $0,40 for en pilot på 200 mails og ca. $23 for 12.500 mails (der genereres ca. 25 % ekstra, fordi uenige eksempler kasseres). Embeddings koster under $0,05.

```bash
uv run python -m ft.data.generate all --n 200     # pilot: mål pris og enighed
uv run python -m ft.data.generate spend           # forbrug indtil nu
uv run python -m ft.data.generate all --n 12500   # fuld kørsel, genbruger piloten
uv run python -m ft.data.dedup
uv run python -m ft.data.split --val 500
```

## Licenser og modelvalg (tjekket 2026-12-06)

### Brug af Claude-genererede data til træning: kræver tilladelse

Anthropics Usage Policy (gældende fra 12. nov. 2026) forbyder at bruge output til at træne en AI-model ("model distillation") uden forudgående tilladelse fra Anthropic. Commercial Terms D.4 forbyder desuden at træne konkurrerende modeller. Ingen af siderne undtager fine-tuning af små, ikke-konkurrerende modeller.
Kilder: <https://www.anthropic.com/legal/aup>, <https://www.anthropic.com/legal/commercial-terms>

**Beslutning (2026-12-06): en åben lærer-model erstatter Claude i alt, der trænes på.**

| Del | Oprindelig plan | Nu |
|---|---|---|
| Testsæt (fase 1) | Claude | Claude Opus 5.5 genererer kandidater, mennesket labeler. Trænes der aldrig på |
| Baselines (fase 2) | Claude Sonnet og Haiku | Uændret, plus lærer-modellen som ekstra baseline |
| Træningsdata (fase 3) | Claude Sonnet genererer og labeler | Åben lærer-model genererer og labeler, med samme selvkontrol (to kørsler, uenige kasseres) |
| Datakvalitet (fase 5) | Labels fra Haiku vs. Sonnet | Labels fra lille vs. stor åben lærer |
| DPO (fase 6) | Claude vælger det bedste svar | Regler (gyldig JSON, korrekte felter) og/eller den åbne lærer som dommer |

En sidegevinst: når testsættet laves af Claude og træningsdata af en anden modelfamilie, ligner de hinanden mindre i stil, og målingen bliver mere ærlig.

**Lærer-modeller (godkendt 2026-12-06, loft $30 for fase 3; sat i [ft/config.py](ft/config.py) som `TEACHER` og `CHECKER`):**

| Rolle | Model | Licens | EuroEval dansk | Udbyder | Pris $/1M (ind/ud) |
|---|---|---|---|---|---|
| Lærer, 1. labeling og generering | `zai-org/GLM-5.3-Flash` (321B MoE, 18B aktive) | MIT | nr. 2 (bedste åbne) | Mistral La Plateforme (`zai-glm-5-3-flash`) | 0,15 / 0,50 |
| 2. labeling (uafhængig kontrol) | `google/gemma-4-31B-it` | Apache-2.0 | nr. 4 | DeepInfra | 0,20 / 0,40 |

- Selvkontrollen bruger **to forskellige modeller** i stedet for samme model to gange. Uenighed mellem to modelfamilier fanger flere fejl end uenighed mellem to kørsler af samme model.
- Hverken MIT- eller Apache-licensen begrænser brugen af output. Mistrals vilkår giver brugeren rettighederne til output, også fra tredjepartsmodeller.
- **Z.ai's eget API må ikke bruges**: vilkårene forbyder at bruge output til at træne eller fine-tune andre modeller. Samme model hos Mistral er ikke underlagt det forbud.
- GLM tænker altid (effort `low` er laveste niveau). Skønnet pris for fase 3 (10.000 mails, generering og to labeling-runder): ca. $16–28. En pilot med 200 mails måler det reelle forbrug, før resten køres.
- Til datakvalitetseksperimentet i fase 5 sammenlignes labels fra GLM-5.3-Flash med labels fra en lille åben model, fx Qwen3.5-9B.

Kilder: EuroEvals danske leaderboard (opdateret 2026-12-01), <https://huggingface.co/zai-org/GLM-5.3-Flash>, <https://gemma.ai/resources/apache-2/>, <https://legal.mistral.ai/terms/additional-terms>, <https://docs.z.ai/legal-agreement/terms-of-use>.

### Kandidater til basismodeller

Ud fra EuroEvals danske leaderboard (opdateret 2026-11-17). Alle er Apache-2.0, så kommerciel brug og udgivelse af en fine-tunet model er tilladt.

| Størrelse | Forslag | Alternativ | Bemærkning |
|---|---|---|---|
| ca. 1–2B | `Qwen/Qwen3.5-2B` | `danish-foundation-models/DFM-Mimir-v1.8` (1,8B) | Mimir scorer bedst på dansk, men har en ny arkitektur (`hrm_text`): uvist om QLoRA/Unsloth virker, og vLLM kan ikke serve LoRA på den |
| ca. 4B | `Qwen/Qwen3.5-4B` | `mistralai/Ministral-3-3B-Instruct-2512` | |
| ca. 8–9B | `Qwen/Qwen3.5-9B` | `google/gemma-4-E4B-it` | Unsloth fraråder 4-bit QLoRA på Qwen3.5 og anbefaler bf16-LoRA (ca. 22 GB ved 9B) |

Værktøj: transformers 5.x (`BitsAndBytesConfig` i stedet for `load_in_4bit`, `processing_class` i stedet for `tokenizer`), trl 1.x, peft 0.22, vLLM 0.34. Endeligt valg træffes i fase 2.

**GPU-udbyder: RunPod** (valgt 2026-12-09). Små modeller serves med RunPods serverless vLLM-worker, som har et OpenAI-kompatibelt endpoint (`https://api.runpod.ai/v2/<endpoint-id>/openai/v1`), så samme eval-kode virker for alle modeller. Træning (fase 4+) kører på RunPod-pods. Pris pr. time (on-demand, Secure Cloud): L40S ca. $1,09, A100 80GB ca. $2,09. Til sammenligning: Modal $1,99 og $2,69.

## Struktur

```
ft/
  schema.py               output-schema og hjælpere
  config.py               stier, modelnavne, priser
  prompts/
    labeling_guide.md
    fewshot.jsonl         håndskrevne few-shot-eksempler (ikke fra testsættet)
  eval/
    run_eval.py           kør en model og gem svar og resumé
    backends.py           Claude og OpenAI-kompatible endpoints (Mistral, DeepInfra, vLLM)
    parse.py              læs svar som triage-JSON
    metrics.py            makro-F1, felt-F1, latency
    prompts.py            system-prompt og few-shot
  data/
    generate_testset.py   kandidat-mails til testsættet med Claude
    import_emails.py      rigtige mails fra CSV
    validate.py           schema, dubletter, klassebalance
    generate.py           fase 3: generering og blind labeling med to åbne lærere
    dedup.py              fase 3: fjern overlap med testsættet og dubletter (embeddings)
    split.py              fase 3: train/val, stratificeret efter kategori
    io.py
  label/
    app.py                Streamlit labeling-værktøj
    store.py              lagring (testbar uden UI)
data/                     ikke i git
tests/
```

Kommer i senere faser: `ft/train/` (fase 4–6), `ft/eval/error_analysis.py` (fase 7), `ft/serve/` og `ft/export/` (fase 8–9).

## Regler

- Nøgler kommer fra `.env` (se `.env.example`), som aldrig committes.
- Testsættet bruges aldrig til træning eller tuning af hyperparametre. Det gør valideringssættet.
- Rigtige e-mails med personoplysninger må aldrig ligge i git eller udgives.
- En træningskørsel, der forventes at koste over 200 kr., kræver godkendelse først.

## Hvad gik galt / kendte begrænsninger

- **Claude kan ikke være lærer.** Planen var at destillere fra Claude Sonnet, men Anthropics vilkår forbyder træning på output uden tilladelse. Opdaget før noget data blev lavet; løst med åbne lærer-modeller (se "Licenser og modelvalg").
- **Windows-konsollen bruger cp1252**, så tegn som "≈" fik kommandolinjeværktøjerne til at gå ned. De skriver nu UTF-8 (`utf8_console()` i [ft/data/io.py](ft/data/io.py)).
- **Pakkerne kunne ikke importeres på Windows.** Med en lang projektsti blev stierne i `.venv` over Windows' grænse på 260 tegn, og `import anthropic` fejlede. Testene fangede det ikke, fordi de brugte en falsk Claude-klient. Nu tjekker `test_sdk_clients_import` det. Løsning: klon til en kort sti, slå lange stier til i Windows, eller læg miljøet et andet sted med `UV_PROJECT_ENVIRONMENT`.
- **Testsættet er syntetisk**, medmindre rigtige mails importeres. Det er lavet af Claude Opus og rettet af et menneske. Det kan stadig favorisere Claude i baselines; `ændret_fra_forslag` viser hvor meget.
