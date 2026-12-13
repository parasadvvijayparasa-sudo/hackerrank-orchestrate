"""Centralized configuration, paths, model settings, and environment loading."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
CODE_ROOT: Path = REPO_ROOT / "code"
DATASET_DIR: Path = REPO_ROOT / "dataset"
BRIEFS_DIR: Path = DATASET_DIR / "campaign_briefs"
MEDIA_DIR: Path = DATASET_DIR / "media"

MARKETING_REQUESTS_CSV: Path = DATASET_DIR / "marketing_requests.csv"
SAMPLE_REQUESTS_CSV: Path = DATASET_DIR / "sample_marketing_requests.csv"
SAMPLE_OUTPUT_CSV: Path = DATASET_DIR / "sample_output.csv"
DEFAULT_OUTPUT_CSV: Path = REPO_ROOT / "output.csv"

SQLITE_FILES: dict[str, Path] = {
    "ads": DATASET_DIR / "ads.sqlite",
    "case_scopes": DATASET_DIR / "case_scopes.sqlite",
    "ad_limits": DATASET_DIR / "ad_limits.sqlite",
    "delivery_report": DATASET_DIR / "delivery_report.sqlite",
    "outcome_reports": DATASET_DIR / "outcome_reports.sqlite",
    "secondary_reports": DATASET_DIR / "secondary_reports.sqlite",
    "ab_tests": DATASET_DIR / "ab_tests.sqlite",
    "video_segment_metrics": DATASET_DIR / "video_segment_metrics.sqlite",
}

CACHE_DIR: Path = CODE_ROOT / "cache"
MEDIA_CACHE_PATH: Path = CACHE_DIR / "media_notes.json"
TRACES_DIR: Path = CODE_ROOT / "traces"
EVALUATION_DIR: Path = CODE_ROOT / "evaluation"
EVALUATION_REPORT_PATH: Path = EVALUATION_DIR / "evaluation.md"
USAGE_REPORT_PATH: Path = EVALUATION_DIR / "usage_report.md"

OUTPUT_COLUMNS: tuple[str, ...] = (
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
)

ALLOWED_METRIC_STATUSES: tuple[str, ...] = (
    "confirmed",
    "pending",
    "unavailable",
    "partial_window",
    "projected",
)

ALLOWED_IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp")
ALLOWED_VIDEO_EXTENSIONS: tuple[str, ...] = (".mp4", ".mov", ".webm")

# Pricing estimates for gemini-2.5-flash (USD per 1M tokens) used in usage_report.md.
MODEL_PRICING_PER_1M_USD: dict[str, dict[str, float]] = {
    "gemini-3.8-flash": {"input": 0.30, "output": 2.50},
    "gemini-4-hydrogen": {"input": 0.30, "output": 2.50},
    "gemini-3.5-flash-lite": {"input": 0.10, "output": 0.40},
    "gemini-2.5-flash": {"input": 0.30, "output": 2.50},
}

DEFAULT_GEMINI_MODEL: str = "gemini-3.8-flash"
DEFAULT_GEMINI_FALLBACK_MODEL: str = "gemini-4-hydrogen"

BUDGET_TOLERANCE_USD: float = 0.01
MAX_AD_COPY_CHARS: int = 1200


@dataclass(frozen=True)
class RuntimeSettings:
    """Runtime settings loaded strictly from environment variables / `.env`.

    Attributes:
        gemini_api_key: Secret Gemini API key (never logged or serialized).
        gemini_model: Gemini model identifier for reasoning and media inspection.
        max_tool_rounds: Maximum tool-calling iterations per request.
        request_timeout_seconds: Timeout for individual LLM API calls.
    """

    gemini_api_key: str
    gemini_model: str
    gemini_fallback_model: str
    max_tool_rounds: int
    request_timeout_seconds: int


def load_settings(require_api_key: bool = True) -> RuntimeSettings:
    """Load runtime configuration from `.env` and process environment.

    Args:
        require_api_key: If True, raise ValueError when `GEMINI_API_KEY` is missing
            or still set to the placeholder template value.

    Returns:
        Populated RuntimeSettings instance.

    Raises:
        ValueError: If `require_api_key` is True and no valid key is configured.
    """
    load_dotenv(dotenv_path=REPO_ROOT / ".env", override=False)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if require_api_key and (not api_key or api_key == "your_gemini_api_key_here"):
        raise ValueError(
            "GEMINI_API_KEY is missing or still a placeholder. "
            "Copy .env.example to .env and paste your real Gemini API key."
        )
    return RuntimeSettings(
        gemini_api_key=api_key,
        gemini_model=os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL,
        gemini_fallback_model=(
            os.getenv("GEMINI_FALLBACK_MODEL", DEFAULT_GEMINI_FALLBACK_MODEL).strip()
            or DEFAULT_GEMINI_FALLBACK_MODEL
        ),
        max_tool_rounds=int(os.getenv("MAX_TOOL_ROUNDS", "8")),
        request_timeout_seconds=int(os.getenv("REQUEST_TIMEOUT_SECONDS", "90")),
    )


def ensure_runtime_dirs() -> None:
    """Create local cache, trace, and evaluation output directories if missing."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    TRACES_DIR.mkdir(parents=True, exist_ok=True)
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
