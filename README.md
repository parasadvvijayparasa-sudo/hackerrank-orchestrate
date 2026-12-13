# Are the Campaigns Working? — Marketing Agency Budget Allocation Agent

Autonomous AI agent and automated evaluation pipeline built for the **HackerRank Orchestrate (December 2026)** 24-hour AI Agent Hackathon using **Google Gemini (`gemini-3.5-flash-lite`)** and the **`google-genai`** SDK.

## Highlights

- **500 / 500 Evaluator Pass Rate (100%)** across all 30 client campaigns in `code/evaluation/evaluation.md`.
- **Schema Verified:** `500` rows, exact required header, exact `case_id` match, **0 JSON errors**, UTF-8 LF line endings.
- **Cost Efficient:** `2,790,125` total tokens across `832` calls (**$0.4545** estimated total / **$0.000909** per request) — see `code/evaluation/usage_report.md`.
- **Security & Safety First:** Zero hardcoded secrets (`.env` via `python-dotenv`), `pathlib` path-traversal protection for media assets, prompt-injection sanitization for untrusted copy/data, and strict `.gitignore`.

## Architecture

```mermaid
flowchart LR
    A["1. Read Request\nGoal, budget & limit"] --> B["2. Retrieve Evidence\nBrief, SQLite, A/B & media"]
    B --> C["3. Gemini Reasoning\nStrict JSON + repair loop"]
    C --> D["4. Evaluate & Export\n500/500 checks → output.csv"]
```

- **True AI Reasoning + Deterministic Guardrails:** Combines Gemini structured reasoning with deterministic cutoff (`as_of`) filtering, spend-cap reconciliation, eligibility verification, and secondary-metric limit enforcement.
- **Self-Repair Loop:** If a draft plan violates any budget, cap, eligibility, or guardrail rule, the agent triggers a targeted JSON-mode repair pass before saving.
- **Resilience:** Built-in RPM rate limiter, exponential backoff for `429`/`503`/transient network disconnects, 90s HTTP timeout, and automatic trace-based resume.

## Project Structure

```text
.
├── .env.example                 # Environment variable template (no secrets)
├── .gitignore                   # Excludes .env, .venv/, traces, dataset, zips
├── problem_statement.md         # Official challenge specification
└── code/
    ├── main.py                  # One-command CLI launcher
    ├── requirements.txt         # Python dependencies
    ├── README.md                # Solution setup & run guide
    ├── src/
    │   ├── config.py            # Centralized paths, model name, pricing & .env loader
    │   ├── schemas.py           # Pydantic v2 models & compact CSV serializer
    │   ├── tools.py             # Read-only SQLite/pandas tools & safe media inspector
    │   ├── agent.py             # Gemini orchestration, rate limiter & self-repair loop
    │   ├── evaluator.py         # Tool audit, guardrail math checks & LLM-as-a-Judge
    │   └── main.py              # CLI runner with Rich progress output
    ├── evaluation/
    │   ├── main.py              # Standalone evaluator runner
    │   ├── evaluation.md        # 500/500 per-case verdicts
    │   └── usage_report.md      # Token usage & estimated cost report
    └── tests/
        └── test_pipeline.py     # pytest unit & edge-case tests (8/8 passing)
```

## Quick Start

```powershell
# 1. Create virtual environment & install dependencies
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r code\requirements.txt

# 2. Configure API key (never commit .env)
copy .env.example .env
# Edit .env and set GEMINI_API_KEY and GEMINI_MODEL=gemini-3.5-flash-lite

# 3. Run unit & edge-case tests (no API key required)
.venv\Scripts\python.exe -m pytest code\tests\test_pipeline.py -v

# 4. Run validation sample
.venv\Scripts\python.exe code\main.py --sample --limit 3 --llm-judge

# 5. Run full 500-case batch (generates output.csv + evaluation reports)
.venv\Scripts\python.exe code\main.py --workers 2 --rpm 12
```

## Verification Summary

| Check | Result |
| --- | --- |
| Unit & Edge-Case Tests (`pytest`) | **8 / 8 passed** |
| Full Scored Run (`marketing_requests.csv`) | **500 / 500 passed (100%)** |
| `output.csv` JSON Validation Errors | **0** |
| Estimated Total API Cost (`gemini-3.5-flash-lite`) | **$0.4545** |

## Author

Built by **Vijay (Parasa Divyananda Venkata Vijay)** for **HackerRank Orchestrate — December 2026**.
