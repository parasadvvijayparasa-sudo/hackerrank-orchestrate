"""Standalone evaluator runner that audits saved JSON traces under `code/traces/`."""

from __future__ import annotations

import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from src.config import MARKETING_REQUESTS_CSV, TRACES_DIR
from src.evaluator import evaluate_case, write_evaluation_report, write_usage_report
from src.main import load_requests
from src.schemas import CaseTrace
from src.tools import CampaignDataStore


def main() -> int:
    """Re-evaluate all saved case traces and regenerate evaluation & usage reports."""
    store = CampaignDataStore()
    req_map = {r.case_id: r for r in load_requests(MARKETING_REQUESTS_CSV)}
    traces: list[CaseTrace] = []
    evaluations = []
    for path in sorted(TRACES_DIR.glob("*.json")):
        trace = CaseTrace.model_validate_json(path.read_text(encoding="utf-8"))
        req = req_map.get(trace.case_id)
        if req is None:
            continue
        traces.append(trace)
        evaluations.append(evaluate_case(request=req, trace=trace, store=store))
    write_evaluation_report(evaluations)
    write_usage_report(traces)
    print(f"Evaluated {len(evaluations)} saved traces.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
