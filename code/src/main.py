"""CLI entrypoint for validation, evaluation, and full-dataset execution."""

from __future__ import annotations

import argparse
import csv
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from .agent import CampaignAgent
from .config import (
    DEFAULT_OUTPUT_CSV,
    MARKETING_REQUESTS_CSV,
    OUTPUT_COLUMNS,
    SAMPLE_REQUESTS_CSV,
    TRACES_DIR,
    load_settings,
)
from .evaluator import evaluate_case, write_evaluation_report, write_usage_report
from .schemas import CaseTrace, MarketingRequest
from .tools import CampaignDataStore

console = Console()


def _resolve_safe_path(path: Path) -> Path:
    """Resolve a file path and ensure it stays within the current working directory.

    Prevents path-traversal vulnerabilities before opening files for reading or writing.

    Args:
        path: Candidate input or output path.

    Returns:
        Resolved Path guaranteed to reside under `os.path.realpath(os.getcwd())`.

    Raises:
        ValueError: If the resolved path escapes the current working directory.
    """
    base_dir = os.path.realpath(os.getcwd())
    resolved = os.path.realpath(str(path))
    if not resolved.startswith(base_dir + os.sep):
        raise ValueError(
            f"Blocked path outside workspace directory ({base_dir}): {resolved}"
        )
    return Path(resolved)


def load_requests(csv_path: Path, limit: int | None = None) -> list[MarketingRequest]:
    """Load and validate marketing requests from a CSV file."""
    safe_csv_path = _resolve_safe_path(csv_path)
    with safe_csv_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if limit is not None:
        rows = rows[:limit]
    return [MarketingRequest.model_validate(row) for row in rows]


def write_output_csv(traces: list[CaseTrace], output_path: Path) -> None:
    """Write validated plans to UTF-8 LF `output.csv` with exact column order."""
    safe_output_path = _resolve_safe_path(output_path)
    with safe_output_path.open("w", encoding="utf-8", newline="\n") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(OUTPUT_COLUMNS), lineterminator="\n")
        writer.writeheader()
        for trace in traces:
            writer.writerow(trace.plan.to_csv_row())


def _print_summary(total: int, passed: int, output_path: Path) -> None:
    """Display a clean Rich summary table at the end of a run."""
    table = Table(title="Orchestrate Run Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Cases processed", str(total))
    table.add_row("Evaluator passed", f"{passed}/{total}")
    table.add_row("Output CSV", str(output_path))
    console.print(table)


def run_pipeline(
    input_csv: Path,
    output_csv: Path,
    limit: int | None = None,
    use_llm_judge: bool = False,
    workers: int = 2,
    max_rpm: int = 12,
    resume: bool = True,
) -> int:
    """Execute the full agent + evaluator pipeline and write reports."""
    settings = load_settings(require_api_key=True)
    store = CampaignDataStore()
    agent = CampaignAgent(store=store, settings=settings, max_rpm=max_rpm)
    console.print(f"[cyan]Checking model startup:[/cyan] {settings.gemini_model}...")
    startup_reply = agent.verify_model_startup()
    console.print(f"[green]Model ready:[/green] {startup_reply}")
    requests = load_requests(input_csv, limit=limit)

    judge_client = agent.client if use_llm_judge else None

    def _process_one(idx: int, req: MarketingRequest) -> tuple[int, CaseTrace, object]:
        trace_path = TRACES_DIR / f"{req.case_id}.json"
        if resume and trace_path.exists():
            trace = CaseTrace.model_validate_json(trace_path.read_text(encoding="utf-8"))
        else:
            trace = agent.run_case(req, save_trace=True)
        ev = evaluate_case(
            request=req,
            trace=trace,
            store=store,
            judge_client=judge_client,
            model_name=settings.gemini_model,
        )
        return idx, trace, ev

    results_by_idx: dict[int, tuple[CaseTrace, object]] = {}
    with Progress(SpinnerColumn(), TextColumn("{task.description}"), console=console) as progress:
        task = progress.add_task(
            f"Running {len(requests)} requests ({workers} workers, {max_rpm} RPM)...",
            total=len(requests),
        )
        with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
            futures = {
                executor.submit(_process_one, idx, req): req
                for idx, req in enumerate(requests)
            }
            done = 0
            for future in as_completed(futures):
                req = futures[future]
                idx, trace, ev = future.result()
                results_by_idx[idx] = (trace, ev)
                done += 1
                if done % 10 == 0 or done <= 5 or done == len(requests):
                    print(f"[{done}/{len(requests)}] {req.case_id} (calls={trace.usage.calls})", flush=True)
                progress.update(task, description=f"[{done}/{len(requests)}] finished {req.case_id}")
                progress.advance(task)

    ordered = [results_by_idx[i] for i in range(len(requests))]
    traces = [pair[0] for pair in ordered]
    evaluations = [pair[1] for pair in ordered]

    write_output_csv(traces, output_csv)
    write_evaluation_report(evaluations)
    write_usage_report(traces)

    passed = sum(1 for e in evaluations if e.passed)
    _print_summary(len(traces), passed, output_csv)
    return 0


def main() -> int:
    """Parse CLI arguments and launch the pipeline."""
    parser = argparse.ArgumentParser(description="Marketing Agency Budget Allocation Agent")
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Run on sample_marketing_requests.csv instead of the 500 scored requests.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of cases to run (useful for quick smoke tests).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help="Destination path for output.csv.",
    )
    parser.add_argument(
        "--llm-judge",
        action="store_true",
        help="Enable LLM-as-a-Judge grounding checks in evaluator.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Number of concurrent worker threads for batch execution.",
    )
    parser.add_argument(
        "--rpm",
        type=int,
        default=12,
        help="Maximum Gemini API requests per minute (Free Tier limit is 15).",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Re-run cases even if a saved trace exists in code/traces/.",
    )
    args = parser.parse_args()
    input_csv = SAMPLE_REQUESTS_CSV if args.sample else MARKETING_REQUESTS_CSV
    try:
        return run_pipeline(
            input_csv=input_csv,
            output_csv=args.output,
            limit=args.limit,
            use_llm_judge=args.llm_judge,
            workers=args.workers,
            max_rpm=args.rpm,
            resume=not args.no_resume,
        )
    except (ValueError, RuntimeError) as exc:
        console.print(f"[bold red]Startup/Configuration error:[/bold red] {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
