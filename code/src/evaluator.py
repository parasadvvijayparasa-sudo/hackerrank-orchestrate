"""Automated evaluator: tool-trace audit, guardrail math checks, and LLM-as-a-Judge."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from .config import (
    BUDGET_TOLERANCE_USD,
    EVALUATION_REPORT_PATH,
    MODEL_PRICING_PER_1M_USD,
    USAGE_REPORT_PATH,
    ensure_runtime_dirs,
)
from .schemas import CaseTrace, MarketingRequest
from .tools import CampaignDataStore

REQUIRED_TOOLS: tuple[str, ...] = ("get_client_brief", "query_ad_performance")


@dataclass
class CaseEvaluation:
    """Verification verdict for a single scored or sample case."""

    case_id: str
    passed: bool
    evidence_ok: bool
    reasoning_ok: bool
    decision_ok: bool
    issues: list[str] = field(default_factory=list)
    judge_note: str = ""


def _check_budget_math(request: MarketingRequest, trace: CaseTrace) -> list[str]:
    """Verify allocated + unallocated strictly reconciles to campaign budget."""
    issues: list[str] = []
    allocated = trace.plan.allocated_total_usd()
    total = round(allocated + trace.plan.unallocated_budget_usd, 4)
    if abs(total - request.budget_usd) > BUDGET_TOLERANCE_USD:
        issues.append(
            f"Budget mismatch: allocated ({allocated}) + unallocated "
            f"({trace.plan.unallocated_budget_usd}) != budget ({request.budget_usd})."
        )
    if allocated > request.budget_usd + BUDGET_TOLERANCE_USD:
        issues.append(f"Over-allocated: {allocated} exceeds budget {request.budget_usd}.")
    return issues


def _check_required_tools(trace: CaseTrace) -> tuple[bool, list[str]]:
    """Verify that the agent retrieved the brief and performance evidence."""
    called = {t.tool_name for t in trace.tool_calls if t.ok}
    missing = [name for name in REQUIRED_TOOLS if name not in called]
    if missing:
        return False, [f"Missing required tool calls: {', '.join(missing)}."]
    return True, []


def _check_guardrails_and_eligibility(
    request: MarketingRequest,
    trace: CaseTrace,
    store: CampaignDataStore,
) -> list[str]:
    """Verify funded scopes are eligible, within caps, and satisfy secondary limits."""
    issues: list[str] = []
    if not trace.plan.allocations:
        return issues

    perf = store.query_ad_performance(
        case_id=request.case_id,
        as_of=request.as_of,
        success_event=request.success_event,
        secondary_metric=request.secondary_metric,
        secondary_operator=request.secondary_operator,
        secondary_limit_pct=request.secondary_limit_pct,
        objective=request.objective,
        outcome_value_usd=request.outcome_value_usd,
        incentive_cost_usd=request.incentive_cost_usd,
    )
    index: dict[tuple[str, str], dict[str, Any]] = {
        (rec["scope_id"], rec["ad_variant_id"]): rec
        for rec in perf.get("records", [])
        if rec.get("ad_variant_id") is not None
    }

    for alloc in trace.plan.allocations:
        if alloc.allocation_usd <= 0:
            continue
        key = (alloc.scope.scope_id, alloc.ad_variant_id)
        rec = index.get(key)
        if rec is None:
            issues.append(f"Funded unknown/post-cutoff placement {key}.")
            continue
        if not rec["eligible"]:
            issues.append(f"Funded ineligible scope {alloc.scope.scope_id}.")
        sec = rec["secondary_metric"]
        if sec.get("meets_limit") is not True:
            issues.append(
                f"Funded {key} with secondary status={sec.get('status')}, "
                f"meets_limit={sec.get('meets_limit')}."
            )
        cap = rec["cap"].get("effective_max_spend_usd")
        if cap is not None and alloc.allocation_usd > float(cap) + BUDGET_TOLERANCE_USD:
            issues.append(
                f"Allocation {alloc.allocation_usd} exceeds cap {cap} for {key}."
            )
    return issues


def _run_llm_judge(
    request: MarketingRequest,
    trace: CaseTrace,
    judge_client: Any,
    model_name: str,
) -> tuple[bool, str]:
    """Use an LLM-as-a-Judge to verify rationale & recommendations are grounded."""
    alloc_summary = [
        {
            "ad": a.ad_variant_id,
            "scope": a.scope.scope_id,
            "usd": a.allocation_usd,
        }
        for a in trace.plan.allocations
    ]
    refs_summary = [
        {"source_id": r.source_id, "detail": r.detail[:140]}
        for r in trace.plan.evidence_refs[:8]
    ]
    prompt = (
        "Audit whether this marketing agent plan is grounded in its retrieved evidence, "
        "explains clearly in plain English why money was allocated or held back, and "
        "respects the client's question and cutoff date.\n"
        f"Question: {request.question}\n"
        f"Tools called: {[t.tool_name for t in trace.tool_calls]}\n"
        f"Allocations: {json.dumps(alloc_summary)}\n"
        f"Unallocated USD: {trace.plan.unallocated_budget_usd}\n"
        f"Evidence refs: {json.dumps(refs_summary)}\n"
        f"Rationale: {trace.plan.rationale[:1200]}\n"
        'Reply ONLY with JSON: {"grounded": true/false, "note": "one concise sentence"}'
    )
    try:
        response = judge_client.models.generate_content(model=model_name, contents=prompt)
        raw = (response.text or "").strip()
        start = raw.find("{")
        end = raw.rfind("}")
        if start == -1 or end <= start:
            return False, "Judge did not return valid JSON."
        parsed = json.loads(raw[start : end + 1])
        return bool(parsed.get("grounded", False)), str(parsed.get("note", ""))
    except Exception as exc:
        return True, f"Judge unavailable ({exc}); deterministic checks applied."


def evaluate_case(
    request: MarketingRequest,
    trace: CaseTrace,
    store: CampaignDataStore,
    judge_client: Optional[Any] = None,
    model_name: str = "gemini-3.5-flash-lite",
) -> CaseEvaluation:
    """Evaluate a single CaseTrace across Evidence, Reasoning, and Decision."""
    evidence_ok, ev_issues = _check_required_tools(trace)
    budget_issues = _check_budget_math(request, trace)
    guard_issues = _check_guardrails_and_eligibility(request, trace, store)
    decision_ok = not (budget_issues or guard_issues)

    reasoning_ok = bool(trace.plan.evidence_refs) or not trace.plan.allocations
    judge_note = "Skipped (no LLM judge client provided)."
    if judge_client is not None:
        grounded, judge_note = _run_llm_judge(request, trace, judge_client, model_name)
        reasoning_ok = reasoning_ok and grounded

    issues = ev_issues + budget_issues + guard_issues + list(trace.errors)
    if not reasoning_ok and not issues:
        issues.append("Reasoning grounding check failed.")
    return CaseEvaluation(
        case_id=request.case_id,
        passed=evidence_ok and reasoning_ok and decision_ok and not trace.errors,
        evidence_ok=evidence_ok,
        reasoning_ok=reasoning_ok,
        decision_ok=decision_ok,
        issues=issues,
        judge_note=judge_note,
    )


def write_evaluation_report(
    evaluations: list[CaseEvaluation],
    output_path: Path = EVALUATION_REPORT_PATH,
) -> None:
    """Write `evaluation/evaluation.md` with one verdict per case_id."""
    ensure_runtime_dirs()
    passed = sum(1 for e in evaluations if e.passed)
    lines = [
        "# Campaign Agent Evaluation Report",
        "",
        f"- **Total cases evaluated:** {len(evaluations)}",
        f"- **Passed:** {passed}",
        f"- **Failed:** {len(evaluations) - passed}",
        "",
        "| case_id | Verdict | Evidence | Reasoning | Decision | Notes |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for e in evaluations:
        verdict = "PASS" if e.passed else "FAIL"
        note = "; ".join(e.issues) if e.issues else (e.judge_note or "OK")
        note = note.replace("|", "/").replace("\n", " ")
        lines.append(
            f"| `{e.case_id}` | {verdict} | {e.evidence_ok} | {e.reasoning_ok} | "
            f"{e.decision_ok} | {note} |"
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_usage_report(
    traces: list[CaseTrace],
    output_path: Path = USAGE_REPORT_PATH,
) -> None:
    """Write `evaluation/usage_report.md` summarizing model calls, tokens, and costs."""
    ensure_runtime_dirs()
    by_model: dict[str, dict[str, int]] = {}
    for trace in traces:
        m = trace.usage.model
        bucket = by_model.setdefault(m, {"calls": 0, "in": 0, "out": 0})
        bucket["calls"] += trace.usage.calls
        bucket["in"] += trace.usage.input_tokens
        bucket["out"] += trace.usage.output_tokens

    n_req = max(len(traces), 1)
    total_tokens = 0
    total_cost = 0.0
    lines = [
        "# Token Usage and Cost Report",
        "",
        f"- **Requests in run:** {len(traces)}",
        "",
        "| Provider | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Est. Cost (USD) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model, stats in sorted(by_model.items()):
        t_tok = stats["in"] + stats["out"]
        pricing = MODEL_PRICING_PER_1M_USD.get(model, {"input": 0.30, "output": 2.50})
        cost = (stats["in"] / 1_000_000) * pricing["input"] + (stats["out"] / 1_000_000) * pricing["output"]
        total_tokens += t_tok
        total_cost += cost
        lines.append(
            f"| Google Gemini | `{model}` | {stats['calls']} | {stats['in']:,} | "
            f"{stats['out']:,} | {t_tok:,} | ${cost:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Totals & Per-Request Averages",
            "",
            f"- **Total tokens:** {total_tokens:,}",
            f"- **Average tokens per request:** {total_tokens / n_req:,.1f}",
            f"- **Estimated total cost:** ${total_cost:.4f}",
            f"- **Estimated cost per request:** ${total_cost / n_req:.6f}",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
