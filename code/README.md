# Are the Campaigns Working? — Marketing Budget Allocation Agent

Tool-calling AI agent and automated evaluator built for **HackerRank Orchestrate (December 2026)** using **Google Gemini (`gemini-2.5-flash`)** via the `google-genai` SDK.

## Architecture

- `main.py` — Thin launcher invoking `src.main`.
- `src/config.py` — Centralized paths, model settings, pricing estimates, and `.env` loading.
- `src/schemas.py` — Pydantic v2 models for requests, tool traces, agent decisions, and compact `output.csv` export.
- `src/tools.py` — Stateless read-only SQLite/`pandas` analytics, dynamic brief lookup, cutoff (`as_of`) filtering, prompt-injection sanitization, and safe `pathlib` media inspection with caching.
- `src/agent.py` — Tool-calling Gemini loop (`get_client_brief`, `query_ad_performance`, `query_ab_comparisons`, `query_video_segments`, `inspect_creative_media`).
- `src/evaluator.py` — Audits required tool calls, budget reconciliation, eligibility/caps/secondary limits, optional LLM-as-a-Judge grounding, and generates `evaluation/evaluation.md` and `evaluation/usage_report.md`.
- `tests/test_pipeline.py` — `pytest` unit and edge-case tests.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r code\requirements.txt
copy .env.example .env
# Edit .env and paste your real GEMINI_API_KEY
```

## Run Commands (from repository root)

```powershell
# 1. Run unit & edge-case tests (no API key needed)
.venv\Scripts\python.exe -m pytest code\tests\test_pipeline.py -v

# 2. Quick smoke test on 2 sample cases
.venv\Scripts\python.exe code\main.py --sample --limit 2 --output sample_smoke.csv

# 3. Full scored run (generates output.csv + evaluation reports + traces)
.venv\Scripts\python.exe code\main.py --llm-judge
```

## Reproducibility & Costs

- Model calls use `temperature=0.1` for low variance, though minor wording nondeterminism can occur.
- Multimodal media inspections are cached under `code/cache/media_notes.json` so each image/video is analyzed once.
- Exact model calls, input/output tokens, and estimated USD costs are written to `evaluation/usage_report.md`.

## Security Notes

- API keys are loaded strictly from `.env` via `python-dotenv` (never hardcoded or logged).
- All media paths are validated with `pathlib.Path.resolve()` against `dataset/` to prevent path traversal.
- Untrusted CSV/SQLite text is sanitized before being placed in LLM prompts.
