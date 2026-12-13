"""Pydantic v2 schemas for requests, agent decisions, traces, and CSV export."""

from __future__ import annotations

import json
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MetricStatus = Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]
SecondaryOperator = Literal["<=", ">="]
ComparisonStatus = Literal["analyzed", "proposed"]


class ScopeRef(BaseModel):
    """Reference to a delivery scope."""

    model_config = ConfigDict(extra="ignore")
    scope_id: str = Field(..., min_length=1)


class AllocationItem(BaseModel):
    """Single recommended budget allocation."""

    model_config = ConfigDict(extra="ignore")
    ad_variant_id: str = Field(..., min_length=1)
    scope: ScopeRef
    allocation_usd: float = Field(..., ge=0.0)


class PrimaryMetric(BaseModel):
    """Primary optimization metric for an ad and scope."""

    model_config = ConfigDict(extra="ignore")
    name: str
    value: Optional[float] = None
    unit: str
    status: MetricStatus


class SecondaryMetric(BaseModel):
    """Secondary guardrail metric and pass/fail evaluation."""

    model_config = ConfigDict(extra="ignore")
    name: str
    value: Optional[float] = None
    unit: str
    status: MetricStatus
    operator: SecondaryOperator
    limit: float
    meets_limit: Optional[bool] = None


class DecisionMetricItem(BaseModel):
    """Primary and secondary metrics supporting a placement decision."""

    model_config = ConfigDict(extra="allow")
    ad_variant_id: str = Field(..., min_length=1)
    scope: ScopeRef
    primary: PrimaryMetric
    secondary: SecondaryMetric


class CreativeRecommendation(BaseModel):
    """Creative edit, keep, or new-concept recommendation."""

    model_config = ConfigDict(extra="ignore")
    ad_variant_id: Optional[str] = None
    element: str = Field(..., min_length=1)
    proposed_change: str = Field(..., min_length=1)
    reference: str = ""


class ComparisonItem(BaseModel):
    """Completed A/B comparison finding or proposed future A/B test."""

    model_config = ConfigDict(extra="allow")
    status: ComparisonStatus
    comparison_id: Optional[str] = None
    arms: list[str] = Field(default_factory=list)
    varied: list[str] = Field(default_factory=list)
    held_fixed: list[str] = Field(default_factory=list)
    finding: Optional[str] = None
    decision_rule: Optional[str] = None
    estimated_cost_usd: Optional[float] = None
    available_for_test_usd: Optional[float] = None
    fits_budget: Optional[bool] = None
    fits_deadline: Optional[bool] = None

    @field_validator("arms", mode="before")
    @classmethod
    def normalize_arms(cls, value: Any) -> Any:
        """Convert dict arm objects (e.g. {'arm_id': 'arm_01'}) into plain strings."""
        if not isinstance(value, list):
            return value
        normalized: list[str] = []
        for item in value:
            if isinstance(item, dict):
                normalized.append(str(item.get("arm_id") or item.get("name") or item))
            else:
                normalized.append(str(item))
        return normalized


class EvidenceRef(BaseModel):
    """Citation linking a claim to a concrete dataset record or media asset."""

    model_config = ConfigDict(extra="ignore")
    source_id: str = Field(..., min_length=1)
    detail: str = Field(..., min_length=1)


class CampaignPlan(BaseModel):
    """Structured final plan produced by the agent for one marketing request."""

    model_config = ConfigDict(extra="ignore")
    case_id: str = Field(..., min_length=1)
    allocations: list[AllocationItem] = Field(default_factory=list)
    unallocated_budget_usd: float = Field(..., ge=0.0)
    decision_metrics: list[DecisionMetricItem] = Field(default_factory=list)
    creative_recommendations: list[CreativeRecommendation] = Field(default_factory=list)
    comparisons: list[ComparisonItem] = Field(default_factory=list)
    evidence_refs: list[EvidenceRef] = Field(default_factory=list)
    rationale: str = Field(..., min_length=1)

    @field_validator("rationale")
    @classmethod
    def normalize_rationale(cls, value: str) -> str:
        """Collapse internal newlines so CSV cells remain clean and single-line."""
        return " ".join(value.split())

    def allocated_total_usd(self) -> float:
        """Return sum of all rollout allocations in USD."""
        return round(sum(item.allocation_usd for item in self.allocations), 4)

    def to_csv_row(self) -> dict[str, Any]:
        """Serialize this plan into an exact `output.csv` row dict with compact JSON."""

        def dump_compact(items: list[BaseModel]) -> str:
            payload = [item.model_dump(exclude_none=False) for item in items]
            return json.dumps(payload, separators=(",", ":"), ensure_ascii=False)

        unalloc = (
            int(self.unallocated_budget_usd)
            if float(self.unallocated_budget_usd).is_integer()
            else round(self.unallocated_budget_usd, 2)
        )
        return {
            "case_id": self.case_id,
            "allocations_json": dump_compact(self.allocations),
            "unallocated_budget_usd": unalloc,
            "decision_metrics_json": dump_compact(self.decision_metrics),
            "creative_recommendations_json": dump_compact(self.creative_recommendations),
            "comparisons_json": dump_compact(self.comparisons),
            "evidence_refs_json": dump_compact(self.evidence_refs),
            "rationale": self.rationale,
        }


class MarketingRequest(BaseModel):
    """Typed representation of one row from `marketing_requests.csv`."""

    model_config = ConfigDict(extra="ignore")
    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str
    budget_usd: float = Field(..., ge=0.0)
    objective: str
    success_event: str
    outcome_value_usd: Optional[float] = None
    incentive_cost_usd: Optional[float] = None
    secondary_metric: str
    secondary_operator: SecondaryOperator
    secondary_limit_pct: float

    @model_validator(mode="before")
    @classmethod
    def blank_strings_to_none(cls, data: Any) -> Any:
        """Convert empty CSV strings for optional numeric fields into None."""
        if not isinstance(data, dict):
            return data
        cleaned = dict(data)
        for key in ("outcome_value_usd", "incentive_cost_usd"):
            if cleaned.get(key) in ("", None):
                cleaned[key] = None
        return cleaned


class ToolCallTrace(BaseModel):
    """Recorded trace of a single tool invocation during a case run."""

    tool_name: str
    arguments: dict[str, Any]
    ok: bool
    summary: str


class TokenUsage(BaseModel):
    """Token consumption and cost metadata for a model invocation."""

    model: str
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


class CaseTrace(BaseModel):
    """Full auditable trace for one scored or sample case."""

    case_id: str
    campaign_id: str
    tool_calls: list[ToolCallTrace] = Field(default_factory=list)
    usage: TokenUsage
    plan: CampaignPlan
    errors: list[str] = Field(default_factory=list)
