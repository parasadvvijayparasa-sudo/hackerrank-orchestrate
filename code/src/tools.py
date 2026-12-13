"""Read-only analytics, brief lookup, A/B testing, and safe media inspection tools."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from .config import (
    ALLOWED_IMAGE_EXTENSIONS,
    ALLOWED_VIDEO_EXTENSIONS,
    BRIEFS_DIR,
    DATASET_DIR,
    MAX_AD_COPY_CHARS,
    MEDIA_CACHE_PATH,
    MEDIA_DIR,
    SQLITE_FILES,
    ensure_runtime_dirs,
)

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_CAMPAIGN_ID_RE = re.compile(r"`(campaign_\d+)`")


def sanitize_untrusted_text(text: Any, max_len: int = MAX_AD_COPY_CHARS) -> str:
    """Clean untrusted CSV/SQLite text before injecting it into LLM prompts.

    Removes control characters and truncates excessive length to mitigate
    prompt injection and context bloat.

    Args:
        text: Raw field value from dataset.
        max_len: Maximum character length allowed.

    Returns:
        Sanitized single-block string.
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    cleaned = _CONTROL_CHARS_RE.sub(" ", str(text))
    cleaned = " ".join(cleaned.split())
    cleaned = cleaned.replace("```", "'''")
    if len(cleaned) > max_len:
        return cleaned[:max_len] + "...[truncated]"
    return cleaned


def resolve_safe_media_path(relative_path: str) -> Path:
    """Resolve a dataset media path and block any path-traversal attempt.

    Args:
        relative_path: Relative path from `ads.sqlite` (`media_path` column).

    Returns:
        Verified absolute Path strictly inside `dataset/media/` or `dataset/`.

    Raises:
        ValueError: If path escapes allowed directories or uses an unsupported suffix.
    """
    cleaned = (relative_path or "").strip().replace("\\", "/")
    if not cleaned:
        raise ValueError("Empty media path.")
    candidate = (DATASET_DIR / cleaned).resolve()
    media_root = MEDIA_DIR.resolve()
    dataset_root = DATASET_DIR.resolve()
    if not candidate.is_relative_to(media_root) and not candidate.is_relative_to(dataset_root):
        raise ValueError(f"Blocked path traversal outside dataset directory: {relative_path}")
    allowed = ALLOWED_IMAGE_EXTENSIONS + ALLOWED_VIDEO_EXTENSIONS
    if candidate.suffix.lower() not in allowed:
        raise ValueError(f"Unsupported media file extension: {candidate.suffix}")
    return candidate


def _load_table(sqlite_key: str, table_name: str) -> pd.DataFrame:
    """Load a SQLite table into a pandas DataFrame using a read-only URI."""
    db_path = SQLITE_FILES[sqlite_key].resolve()
    uri = f"file:{db_path.as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        return pd.read_sql_query(f'SELECT * FROM "{table_name}"', conn)


class CampaignDataStore:
    """In-memory read-only store for all campaign briefs and SQLite tables."""

    def __init__(self) -> None:
        """Load all read-only tables and index campaign briefs by `campaign_id`."""
        self.ads = _load_table("ads", "ads")
        self.case_scopes = _load_table("case_scopes", "case_scopes")
        self.ad_limits = _load_table("ad_limits", "ad_limits")
        self.delivery = _load_table("delivery_report", "delivery_report")
        self.outcomes = _load_table("outcome_reports", "outcome_reports")
        self.secondary = _load_table("secondary_reports", "secondary_reports")
        self.ab_tests = _load_table("ab_tests", "ab_tests")
        self.video_segments = _load_table("video_segment_metrics", "video_segment_metrics")
        self._brief_index: dict[str, Path] = self._index_briefs()
        self._media_cache: dict[str, dict[str, Any]] = self._load_media_cache()

    @staticmethod
    def _index_briefs() -> dict[str, Path]:
        """Map each `campaign_id` found inside `campaign_briefs/*.md` to its file."""
        mapping: dict[str, Path] = {}
        if not BRIEFS_DIR.exists():
            return mapping
        for md_path in sorted(BRIEFS_DIR.glob("*.md")):
            text = md_path.read_text(encoding="utf-8")
            match = _CAMPAIGN_ID_RE.search(text)
            if match:
                mapping[match.group(1)] = md_path
        return mapping

    @staticmethod
    def _load_media_cache() -> dict[str, dict[str, Any]]:
        """Load cached multimodal media descriptions if present."""
        if MEDIA_CACHE_PATH.exists():
            try:
                return json.loads(MEDIA_CACHE_PATH.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                return {}
        return {}

    def save_media_cache(self) -> None:
        """Persist cached media analysis notes to disk."""
        ensure_runtime_dirs()
        MEDIA_CACHE_PATH.write_text(
            json.dumps(self._media_cache, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def get_client_brief(self, campaign_id: str) -> dict[str, Any]:
        """Retrieve the campaign brief markdown for a given `campaign_id`.

        Args:
            campaign_id: Campaign identifier (e.g., `campaign_03`).

        Returns:
            Dict containing `campaign_id`, `source_file`, and sanitized `brief_text`.
        """
        path = self._brief_index.get(campaign_id)
        if not path or not path.exists():
            return {
                "found": False,
                "campaign_id": campaign_id,
                "error": f"No campaign brief found for {campaign_id}.",
            }
        text = path.read_text(encoding="utf-8")
        return {
            "found": True,
            "campaign_id": campaign_id,
            "source_file": path.name,
            "brief_text": sanitize_untrusted_text(text, max_len=2500),
        }

    def _compute_secondary_status(
        self,
        sec_rows: pd.DataFrame,
        as_of: str,
        operator: str,
        limit_pct: float,
    ) -> dict[str, Any]:
        """Compute confirmed or pending secondary metric ratio strictly as of `as_of`."""
        if sec_rows.empty:
            return {"value": None, "status": "unavailable", "meets_limit": None, "report_ids": []}
        published = sec_rows[sec_rows["reported_on"].fillna("") <= as_of]
        settled = published[published["settles_on"].fillna("") <= as_of]
        target = settled if not settled.empty else published
        if target.empty:
            return {"value": None, "status": "pending", "meets_limit": None, "report_ids": []}
        is_settled = not settled.empty
        num = float(target["numerator"].fillna(0).sum())
        den = float(target["denominator"].fillna(0).sum())
        if den <= 0:
            return {
                "value": None,
                "status": "unavailable" if is_settled else "pending",
                "meets_limit": None,
                "numerator": num,
                "denominator": den,
                "report_ids": target["report_id"].astype(str).tolist(),
            }
        pct = round((num / den) * 100.0, 2)
        if not is_settled:
            return {
                "value": pct,
                "status": "pending",
                "meets_limit": None,
                "numerator": num,
                "denominator": den,
                "report_ids": target["report_id"].astype(str).tolist(),
            }
        meets = pct <= limit_pct if operator == "<=" else pct >= limit_pct
        return {
            "value": pct,
            "status": "confirmed",
            "meets_limit": meets,
            "numerator": num,
            "denominator": den,
            "report_ids": target["report_id"].astype(str).tolist(),
        }

    def _resolve_ad_cap(
        self, scope_cap: Any, ad_id: str, scope_id: str, as_of: str
    ) -> dict[str, Any]:
        """Find the strictest applicable spend cap across scope and ad limits."""
        caps: list[float] = []
        if scope_cap is not None and not pd.isna(scope_cap):
            caps.append(float(scope_cap))
        limits = self.ad_limits[
            (self.ad_limits["scope_id"] == scope_id)
            & (self.ad_limits["ad_id"] == ad_id)
            & (self.ad_limits["reported_on"].fillna("") <= as_of)
        ]
        reasons: list[str] = []
        for _, row in limits.iterrows():
            if not pd.isna(row.get("max_spend_usd")):
                caps.append(float(row["max_spend_usd"]))
            if row.get("reason"):
                reasons.append(sanitize_untrusted_text(row["reason"], max_len=200))
        return {
            "effective_max_spend_usd": min(caps) if caps else None,
            "limit_ids": limits["limit_id"].astype(str).tolist(),
            "limit_reasons": reasons,
        }

    def query_ad_performance(
        self,
        case_id: str,
        as_of: str,
        success_event: str,
        secondary_metric: str,
        secondary_operator: str,
        secondary_limit_pct: float,
        objective: str = "cost_per_outcome",
        outcome_value_usd: Optional[float] = None,
        incentive_cost_usd: Optional[float] = None,
    ) -> dict[str, Any]:
        """Return cutoff-filtered performance metrics, eligibility, and caps for a case.

        Args:
            case_id: Request ID from `marketing_requests.csv`.
            as_of: Reporting cutoff date (`YYYY-MM-DD`).
            success_event: Primary qualifying outcome event name.
            secondary_metric: Secondary guardrail metric name.
            secondary_operator: Guardrail comparison operator (`<=` or `>=`).
            secondary_limit_pct: Guardrail threshold percentage.
            objective: One of `cost_per_outcome`, `net_value`, `max_confirmed_outcomes`.
            outcome_value_usd: Optional per-outcome revenue value for `net_value`.
            incentive_cost_usd: Optional per-outcome incentive cost for `net_value`.

        Returns:
            Structured dict of scope-level ad records safe for LLM reasoning.
        """
        scopes = self.case_scopes[self.case_scopes["case_id"] == case_id]
        if scopes.empty:
            return {"case_id": case_id, "as_of": as_of, "records": [], "note": "No scopes found."}

        records: list[dict[str, Any]] = []
        for _, scope in scopes.iterrows():
            scope_id = str(scope["scope_id"])
            eligible = bool(int(scope["eligible"])) if not pd.isna(scope["eligible"]) else False
            delivs = self.delivery[
                (self.delivery["scope_id"] == scope_id)
                & (self.delivery["delivery_date"].fillna("") <= as_of)
            ]
            if delivs.empty:
                records.append(
                    {
                        "scope_id": scope_id,
                        "eligible": eligible,
                        "country": sanitize_untrusted_text(scope.get("country")),
                        "region": sanitize_untrusted_text(scope.get("region")),
                        "audience": sanitize_untrusted_text(scope.get("audience")),
                        "platform": sanitize_untrusted_text(scope.get("platform")),
                        "channel": sanitize_untrusted_text(scope.get("channel")),
                        "language": sanitize_untrusted_text(scope.get("language")),
                        "scope_max_spend_usd": None if pd.isna(scope["max_spend_usd"]) else float(scope["max_spend_usd"]),
                        "delivery_count": 0,
                        "ad_variant_id": None,
                        "note": "No deliveries on or before as_of.",
                    }
                )
                continue

            for ad_id, grp in delivs.groupby("ad_id"):
                ad_id_str = str(ad_id)
                delivery_ids = grp["delivery_id"].astype(str).tolist()
                spend = round(float(grp["spend_usd"].fillna(0).sum()), 2)

                out_rows = self.outcomes[
                    (self.outcomes["delivery_id"].isin(delivery_ids))
                    & (self.outcomes["event"] == success_event)
                    & (self.outcomes["reported_on"].fillna("") <= as_of)
                ]
                settled_out = out_rows[out_rows["settles_on"].fillna("") <= as_of]
                use_out = settled_out if not settled_out.empty else out_rows
                out_status = "confirmed" if not settled_out.empty else ("pending" if not out_rows.empty else "unavailable")
                outcomes_cnt = float(use_out["count"].fillna(0).sum()) if not use_out.empty else None

                primary_val, primary_unit = self._compute_primary_metric(
                    objective=objective,
                    spend=spend,
                    outcomes_cnt=outcomes_cnt,
                    outcome_value_usd=outcome_value_usd,
                    incentive_cost_usd=incentive_cost_usd,
                )

                sec_rows = self.secondary[
                    (self.secondary["delivery_id"].isin(delivery_ids))
                    & (self.secondary["metric"] == secondary_metric)
                ]
                sec_info = self._compute_secondary_status(
                    sec_rows=sec_rows,
                    as_of=as_of,
                    operator=secondary_operator,
                    limit_pct=secondary_limit_pct,
                )

                ad_meta = self.ads[self.ads["ad_id"] == ad_id_str]
                ad_copy = sanitize_untrusted_text(ad_meta.iloc[0]["ad_copy"]) if not ad_meta.empty else ""
                cta = sanitize_untrusted_text(ad_meta.iloc[0]["cta"], max_len=120) if not ad_meta.empty else ""
                media_path = str(ad_meta.iloc[0]["media_path"]) if not ad_meta.empty and not pd.isna(ad_meta.iloc[0]["media_path"]) else ""
                ad_source = str(ad_meta.iloc[0]["ad_source"]) if not ad_meta.empty else ""

                cap_info = self._resolve_ad_cap(scope["max_spend_usd"], ad_id_str, scope_id, as_of)

                records.append(
                    {
                        "scope_id": scope_id,
                        "eligible": eligible,
                        "country": sanitize_untrusted_text(scope.get("country")),
                        "region": sanitize_untrusted_text(scope.get("region")),
                        "audience": sanitize_untrusted_text(scope.get("audience")),
                        "platform": sanitize_untrusted_text(scope.get("platform")),
                        "channel": sanitize_untrusted_text(scope.get("channel")),
                        "language": sanitize_untrusted_text(scope.get("language")),
                        "ad_variant_id": ad_id_str,
                        "ad_source": ad_source,
                        "delivery_ids": delivery_ids,
                        "impressions": int(grp["impressions"].fillna(0).sum()),
                        "clicks": int(grp["clicks"].fillna(0).sum()),
                        "spend_usd": spend,
                        "qualifying_outcomes": outcomes_cnt,
                        "primary_metric": {
                            "name": objective,
                            "value": primary_val,
                            "unit": primary_unit,
                            "status": primary_val is not None and out_status or ("unavailable" if out_status == "confirmed" else out_status),
                        },
                        "secondary_metric": {
                            "name": secondary_metric,
                            "operator": secondary_operator,
                            "limit": secondary_limit_pct,
                            "unit": "percent",
                            **sec_info,
                        },
                        "outcome_report_ids": use_out["report_id"].astype(str).tolist() if not use_out.empty else [],
                        "cap": cap_info,
                        "ad_copy": ad_copy,
                        "cta": cta,
                        "media_path": media_path,
                    }
                )
        return {"case_id": case_id, "as_of": as_of, "records": records}

    @staticmethod
    def _compute_primary_metric(
        objective: str,
        spend: float,
        outcomes_cnt: Optional[float],
        outcome_value_usd: Optional[float],
        incentive_cost_usd: Optional[float],
    ) -> tuple[Optional[float], str]:
        """Compute primary objective value safely without dividing by zero."""
        if outcomes_cnt is None:
            unit = "USD" if objective in ("cost_per_outcome", "net_value") else "outcomes"
            return None, unit
        if objective == "cost_per_outcome":
            if outcomes_cnt <= 0:
                return None, "USD"
            return round(spend / outcomes_cnt, 2), "USD"
        if objective == "max_confirmed_outcomes":
            return round(outcomes_cnt, 2), "outcomes"
        if objective == "net_value":
            if outcome_value_usd is None:
                return round(outcomes_cnt, 2), "outcomes"
            incentive = incentive_cost_usd or 0.0
            net_val = outcomes_cnt * (outcome_value_usd - incentive) - spend
            return round(net_val, 2), "USD"
        return round(outcomes_cnt, 2), "outcomes"

    def query_ab_comparisons(self, case_id: str, as_of: str) -> dict[str, Any]:
        """Return completed A/B comparisons linked to a case's deliveries on or before `as_of`."""
        scopes = self.case_scopes[self.case_scopes["case_id"] == case_id]["scope_id"].astype(str)
        deliv_ids = self.delivery[self.delivery["scope_id"].isin(scopes)]["delivery_id"].astype(str)
        rows = self.ab_tests[
            (self.ab_tests["delivery_id"].isin(deliv_ids))
            & (self.ab_tests["reported_on"].fillna("") <= as_of)
        ]
        if rows.empty:
            return {"case_id": case_id, "as_of": as_of, "comparisons": []}
        comparisons: list[dict[str, Any]] = []
        for comp_id, grp in rows.groupby("comparison_id"):
            arms: list[dict[str, Any]] = []
            for arm_id, arm_grp in grp.groupby("arm_id"):
                arms.append(
                    {
                        "arm_id": str(arm_id),
                        "delivery_ids": arm_grp["delivery_id"].astype(str).tolist(),
                        "assignment_method": sanitize_untrusted_text(arm_grp.iloc[0]["assignment_method"]),
                    }
                )
            comparisons.append(
                {
                    "comparison_id": str(comp_id),
                    "reported_on": str(grp["reported_on"].max()),
                    "changed_element": sanitize_untrusted_text(grp.iloc[0]["changed_element"]),
                    "held_fixed": sanitize_untrusted_text(grp.iloc[0]["held_fixed"]),
                    "arms": arms,
                }
            )
        return {"case_id": case_id, "as_of": as_of, "comparisons": comparisons}

    def query_video_segments(self, delivery_ids: list[str], as_of: str) -> dict[str, Any]:
        """Return timestamp-bounded video engagement metrics on or before `as_of`."""
        rows = self.video_segments[
            (self.video_segments["delivery_id"].isin(delivery_ids))
            & (self.video_segments["reported_on"].fillna("") <= as_of)
        ]
        segments: list[dict[str, Any]] = []
        for _, row in rows.iterrows():
            segments.append(
                {
                    "segment_report_id": str(row["segment_report_id"]),
                    "delivery_id": str(row["delivery_id"]),
                    "start_ms": int(row["segment_start_ms"]),
                    "end_ms": int(row["segment_end_ms"]),
                    "playbacks_at_start": int(row["playbacks_at_start"]),
                    "playbacks_at_end": int(row["playbacks_at_end"]),
                    "cta_clicks": int(row["cta_clicks"]),
                    "reported_on": str(row["reported_on"]),
                }
            )
        return {"segments": segments}

    def inspect_creative_media(
        self,
        media_path: str,
        vlm_client: Optional[Any] = None,
        model_name: str = "gemini-3.5-flash-lite",
    ) -> dict[str, Any]:
        """Safely inspect a local image or video creative using cache or Gemini VLM.

        Args:
            media_path: Relative path under `dataset/` from `ads.sqlite`.
            vlm_client: Optional `google.genai.Client` for multimodal inspection.
            model_name: Gemini model name for VLM calls.

        Returns:
            Dict describing the asset or a clear error if missing/unsafe.
        """
        try:
            resolved = resolve_safe_media_path(media_path)
        except ValueError as exc:
            return {"found": False, "media_path": media_path, "error": str(exc)}

        if not resolved.exists():
            return {"found": False, "media_path": media_path, "error": "Media file not found on disk."}

        cache_key = str(resolved.relative_to(DATASET_DIR.resolve())).replace("\\", "/")
        if cache_key in self._media_cache:
            return {"found": True, "cached": True, **self._media_cache[cache_key]}

        ext = resolved.suffix.lower()
        size_kb = round(resolved.stat().st_size / 1024.0, 1)
        if vlm_client is None:
            return {
                "found": True,
                "cached": False,
                "media_path": cache_key,
                "file_type": ext,
                "size_kb": size_kb,
                "visual_notes": "VLM client not configured; only file metadata is available.",
            }

        from google.genai import types

        mime = "image/jpeg" if ext in (".jpg", ".jpeg") else ("image/png" if ext == ".png" else "video/mp4")
        raw_bytes = resolved.read_bytes()
        prompt = (
            "Describe this ad creative concisely for a marketing analyst. "
            "Include key visible subjects, on-screen text/headline, CTA, product appearance, "
            "and for videos include exact timestamps (MM:SS) when key elements appear."
        )
        response = vlm_client.models.generate_content(
            model=model_name,
            contents=[
                types.Part.from_bytes(data=raw_bytes, mime_type=mime),
                prompt,
            ],
        )
        note = {
            "media_path": cache_key,
            "file_type": ext,
            "size_kb": size_kb,
            "visual_notes": sanitize_untrusted_text(response.text or "", max_len=1500),
        }
        self._media_cache[cache_key] = note
        self.save_media_cache()
        return {"found": True, "cached": False, **note}
