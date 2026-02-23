"""
Flow:

1) plan = Runner.run(planner_agent, question)

2) compute findings deterministically from the dataset using the plan
   - local window anomalies
   - global context (rarity vs entire dataset)
   - baseline summaries (local + global)
   - group summaries (load_type, weekday/weekend)
   - comparison vs previous window (optional)
   - anomaly context: what else was elevated during spikes (vs window baselines)

3) report = Runner.run(report_agent, {question, plan, computed, guardrails})

4) stream progress messages (UI)

5) add trace_id for OpenAI trace viewing
"""

from __future__ import annotations

from typing import Any, Dict, Generator, Optional, Tuple
import sys
import json
from dotenv import load_dotenv

load_dotenv()

import pandas as pd
from agents import Runner, trace, gen_trace_id

from src.tools.data_tools import load_dataset, filter_df
from src.tools.metrics import (
    compute_anomalies,
    compute_correlations,
    baseline_summary,
    group_means,
    add_global_rarity,
    compare_windows,
    anomaly_context,
)
from src.agents.planner_agent import planner_agent
from src.agents.report_agent import report_agent


# ----------------------------
# Helpers
# ----------------------------


def _date_only(s: str) -> bool:
    s = (s or "").strip()
    return len(s) == 10 and s[4] == "-" and s[7] == "-"


def _normalize_ts_bounds(
    start_ts: str | None, end_ts: str | None
) -> Tuple[str | None, str | None]:
    if start_ts and _date_only(start_ts):
        start_ts = start_ts.strip() + " 00:00"
    if end_ts and _date_only(end_ts):
        end_ts = end_ts.strip() + " 23:59"
    return start_ts, end_ts


def _safe_float(x: Any) -> Optional[float]:
    try:
        if x is None:
            return None
        return float(x)
    except Exception:
        return None


def _fmt_ts(ts: pd.Timestamp) -> str:
    return ts.strftime("%Y-%m-%d %H:%M")


def _build_previous_window(f_start: str, f_end: str) -> Tuple[str, str]:
    start = pd.to_datetime(f_start, errors="raise")
    end = pd.to_datetime(f_end, errors="raise")
    if end <= start:
        raise ValueError(
            f"Invalid window: end_ts must be after start_ts (start={f_start}, end={f_end})"
        )

    window_len = end - start
    prev_end = start
    prev_start = start - window_len
    return _fmt_ts(prev_start), _fmt_ts(prev_end)


def build_spike_elevation_section(ctx: list[dict], top_k: int = 3) -> str:
    heading = "## What was elevated during the top spikes"
    if not ctx:
        return (
            f"{heading}\n"
            "anomaly_context unavailable (no matched driver rows for anomalies).\n"
        )

    ctx_sorted = sorted(
        ctx, key=lambda r: float(r.get("usage_kwh", 0.0)), reverse=True
    )[:top_k]

    drivers = [
        "co2_tco2",
        "lagging_reactive_kvarh",
        "leading_reactive_kvarh",
        "lagging_pf",
        "leading_pf",
        "nsm",
    ]

    lines = [heading]
    for i, r in enumerate(ctx_sorted, 1):
        ts = r.get("ts", "unknown")
        usage = r.get("usage_kwh", "unknown")
        lines.append(f"{i}. **{ts}** (usage_kwh={usage})")

        elevated_any = False
        for d in drivers:
            p95_key = f"{d}_p95_window"
            if d in r and p95_key in r:
                v = _safe_float(r.get(d))
                p95 = _safe_float(r.get(p95_key))
                if v is not None and p95 is not None and v > p95:
                    elevated_any = True
                    lines.append(f"   - {d}: {v} > p95({p95})")

        if not elevated_any:
            lines.append("   - No driver variables exceeded window p95 for this spike.")

    return "\n".join(lines) + "\n"


def _clamp_plan(plan, question: str, ui_forced: bool = False):
    """
    Production safety net: do not trust LLM output blindly.

    - Clamp top_n to keep reports readable
    - Prevent invented categorical filters unless user explicitly asked (only if ui_forced=False)
    - Enforce baseline_scope default
    - Normalize date-only boundaries
    """
    if hasattr(plan, "baseline_scope"):
        plan.baseline_scope = "both"

    tn = int(getattr(plan, "top_n", 15) or 15)
    if tn < 10:
        tn = 10
    elif tn > 20:
        tn = 20
    plan.top_n = tn

    if hasattr(plan, "filters") and plan.filters is not None:
        plan.filters.start_ts, plan.filters.end_ts = _normalize_ts_bounds(
            getattr(plan.filters, "start_ts", None),
            getattr(plan.filters, "end_ts", None),
        )

    if hasattr(plan, "comparison") and plan.comparison is not None:
        plan.comparison.start_ts, plan.comparison.end_ts = _normalize_ts_bounds(
            getattr(plan.comparison, "start_ts", None),
            getattr(plan.comparison, "end_ts", None),
        )

    if ui_forced:
        return plan

    q = (question or "").lower()
    if hasattr(plan, "filters") and plan.filters is not None:
        if not any(
            tok in q
            for tok in [
                "load_type",
                "light_load",
                "medium_load",
                "maximum_load",
                "light load",
                "medium load",
                "maximum load",
            ]
        ):
            plan.filters.load_type = None

        if not any(
            tok in q for tok in ["weekday", "weekend", "week status", "week_status"]
        ):
            plan.filters.week_status = None

        if not any(
            d in q
            for d in [
                "monday",
                "tuesday",
                "wednesday",
                "thursday",
                "friday",
                "saturday",
                "sunday",
            ]
        ):
            plan.filters.day_of_week = None

    return plan


def _guardrails_text() -> str:
    return (
        "Hard requirement:\n"
        "Include a section titled exactly:\n"
        "## What was elevated during the top spikes\n\n"
        "Use computed.anomaly_context (top 3 spikes). For each spike, state which driver variables\n"
        "exceeded the window p95 baseline (e.g., lagging_reactive_kvarh > lagging_reactive_kvarh_p95_window).\n\n"
        "For comparisons, quote computed.window_deltas. Do not infer direction.\n"
        "Do not invent numbers.\n"
    )


# ----------------------------
# Core pipeline
# ----------------------------


def _run_pipeline(
    *,
    question: str,
    dataset_path: str | None,
    start_ts: str | None,
    end_ts: str | None,
    load_type: str | None,
    week_status: str | None,
    day_of_week: str | None,
    top_n: int,
    comparison_mode: str,
) -> Generator[Dict[str, Any], None, Dict[str, Any]]:

    def emit(t: str, **kwargs) -> Dict[str, Any]:
        return {"type": t, **kwargs}

    trace_id = gen_trace_id()

    yield emit("status", stage="loading", message="Loading dataset...")

    # IMPORTANT: support upload path
    df = load_dataset(dataset_path)

    yield emit(
        "meta",
        data={
            "trace_id": trace_id,
            "dataset_path_used": dataset_path or "data/raw/Steel_industry_data.csv",
            "dataset_rows": int(df.shape[0]),
            "dataset_cols": int(df.shape[1]),
        },
    )

    with trace("Ops Investigator Trace", trace_id=trace_id):
        yield emit(
            "status", stage="planning", message="Building plan with Planner Agent..."
        )

        plan_result = Runner.run_sync(planner_agent, f"User question: {question}")
        plan = plan_result.final_output

        # UI overrides should win
        ui_forced = any(
            v is not None and str(v).strip() != ""
            for v in [start_ts, end_ts, load_type, week_status, day_of_week]
        )

        if hasattr(plan, "filters") and plan.filters is not None:
            plan.filters.start_ts = start_ts or plan.filters.start_ts
            plan.filters.end_ts = end_ts or plan.filters.end_ts
            plan.filters.load_type = (
                load_type if load_type is not None else plan.filters.load_type
            )
            plan.filters.week_status = (
                week_status if week_status is not None else plan.filters.week_status
            )
            plan.filters.day_of_week = (
                day_of_week if day_of_week is not None else plan.filters.day_of_week
            )

        # override top_n deterministically
        plan.top_n = int(top_n)

        # override comparison deterministically
        if hasattr(plan, "comparison") and plan.comparison is not None:
            plan.comparison.mode = comparison_mode

        plan = _clamp_plan(plan, question, ui_forced=ui_forced)
        yield emit("plan", data=plan.model_dump())

        # Filter window A
        yield emit(
            "status",
            stage="slicing",
            message="Filtering dataset for requested window...",
        )
        f = plan.filters
        df_f = filter_df(
            df,
            start_ts=f.start_ts,
            end_ts=f.end_ts,
            load_type=f.load_type,
            week_status=f.week_status,
            day_of_week=f.day_of_week,
        )

        filtered_rows = int(df_f.shape[0])
        yield emit(
            "meta",
            data={
                "filtered_rows": filtered_rows,
                "filters": plan.model_dump().get("filters", {}),
            },
        )

        if filtered_rows == 0:
            yield emit("error", message="No rows match the selected filters.")
            return {
                "trace_id": trace_id,
                "plan": plan.model_dump(),
                "computed": {"filtered_rows": 0},
                "report": None,
            }

        # Comparison window
        yield emit(
            "status",
            stage="comparison",
            message="Preparing comparison window (if enabled)...",
        )
        cmp = getattr(plan, "comparison", None)
        df_cmp = None
        comparison_info = {"mode": getattr(cmp, "mode", "none")}

        if cmp and cmp.mode == "previous_window" and f.start_ts and f.end_ts:
            prev_start, prev_end = _build_previous_window(f.start_ts, f.end_ts)

            # explicit override if provided
            if getattr(cmp, "start_ts", None) and getattr(cmp, "end_ts", None):
                s2, e2 = _normalize_ts_bounds(cmp.start_ts, cmp.end_ts)
                if s2 and e2:
                    prev_start, prev_end = s2, e2

            df_cmp = filter_df(df, start_ts=prev_start, end_ts=prev_end)
            comparison_info["window_a"] = {"start": f.start_ts, "end": f.end_ts}
            comparison_info["window_b"] = {"start": prev_start, "end": prev_end}

        # Deterministic compute
        yield emit(
            "status",
            stage="analyzing",
            message="Computing anomalies, summaries, correlations...",
        )
        anomalies_df = compute_anomalies(df_f, top_n=plan.top_n)
        corrs = compute_correlations(df_f)
        ctx = anomaly_context(df_f, anomalies_df, tolerance_seconds=120)

        anoms = anomalies_df.copy()
        anoms["ts"] = pd.to_datetime(anoms["ts"], errors="coerce").astype(str)

        anoms = add_global_rarity(anoms, df_global=df)

        # schema normalization (supports your old metrics.py)
        if "global_percentile" not in anoms.columns:
            if "global_percentile_0_100" in anoms.columns:
                anoms["global_percentile"] = anoms["global_percentile_0_100"]
            else:
                anoms["global_percentile"] = None

        def _rarity_label(p):
            try:
                if p is None:
                    return "unknown"
                fp = float(p)
                if fp >= 99.99:
                    return "highest observed (≈≥99.99th)"
                return f"{fp:.2f}th"
            except Exception:
                return "unknown"

        anoms["rarity_label"] = anoms["global_percentile"].apply(_rarity_label)

        local_summary = baseline_summary(df_f)
        global_summary = baseline_summary(df)

        mean_by_load_type = group_means(df_f, "load_type")
        mean_by_week_status = group_means(df_f, "week_status")

        window_comparison = (
            compare_windows(df_f, df_cmp)
            if df_cmp is not None
            else {"mode": comparison_info["mode"]}
        )

        a_p95 = _safe_float(window_comparison.get("a_p95"))
        b_p95 = _safe_float(window_comparison.get("b_p95"))
        a_p99 = _safe_float(window_comparison.get("a_p99"))
        b_p99 = _safe_float(window_comparison.get("b_p99"))

        window_deltas = {
            "mean_delta": window_comparison.get("mean_delta"),
            "mean_pct_change": window_comparison.get("mean_delta_pct"),
            "p95_delta": None if (a_p95 is None or b_p95 is None) else (a_p95 - b_p95),
            "p99_delta": None if (a_p99 is None or b_p99 is None) else (a_p99 - b_p99),
        }

        computed = {
            "filtered_rows": filtered_rows,
            "baseline_scope": getattr(plan, "baseline_scope", "both"),
            "local_summary": local_summary,
            "global_summary": global_summary,
            "mean_usage_by_load_type": mean_by_load_type,
            "mean_usage_by_week_status": mean_by_week_status,
            "top_anomalies": anoms.to_dict(orient="records"),
            "anomaly_context": ctx,
            "correlations": list(corrs.items())[:8],
            "window_comparison": window_comparison,
            "window_deltas": window_deltas,
            "comparison_info": comparison_info,
        }

        yield emit(
            "findings",
            data={
                "top_anomalies": computed["top_anomalies"],
                "correlations": computed["correlations"],
                "window_deltas": computed["window_deltas"],
                "comparison_info": computed["comparison_info"],
            },
        )

        # Report
        yield emit("status", stage="writing", message="Generating report...")
        report_input = json.dumps(
            {
                "question": question,
                "plan": plan.model_dump(),
                "computed": computed,
                "guardrails": _guardrails_text(),
            },
            indent=2,
            default=str,
        )

        report_result = Runner.run_sync(report_agent, report_input)
        report = report_result.final_output

        required_heading = "## What was elevated during the top spikes"
        if required_heading not in report.markdown_report:
            section = build_spike_elevation_section(
                computed.get("anomaly_context", []), top_k=3
            )
            report.markdown_report = report.markdown_report.rstrip() + "\n\n" + section

        yield emit(
            "report",
            data={
                "executive_summary": report.executive_summary,
                "markdown_report": report.markdown_report,
                "follow_ups": report.follow_ups,
            },
        )

        yield emit("status", stage="done", message="Completed.")

        return {
            "trace_id": trace_id,
            "plan": plan.model_dump(),
            "computed": computed,
            "report": {
                "executive_summary": report.executive_summary,
                "markdown_report": report.markdown_report,
                "follow_ups": report.follow_ups,
            },
        }


# ----------------------------
# Public API
# ----------------------------


def run_investigation_stream(
    question: str,
    dataset_path: str | None = None,
    start_ts: str | None = None,
    end_ts: str | None = None,
    load_type: str | None = None,
    week_status: str | None = None,
    day_of_week: str | None = None,
    top_n: int = 20,
    comparison_mode: str = "previous_window",
) -> Generator[Dict[str, Any], None, Dict[str, Any]]:
    return _run_pipeline(
        question=question,
        dataset_path=dataset_path,
        start_ts=start_ts,
        end_ts=end_ts,
        load_type=load_type,
        week_status=week_status,
        day_of_week=day_of_week,
        top_n=top_n,
        comparison_mode=comparison_mode,
    )


def run_investigation(
    question: str,
    dataset_path: str | None = None,
    start_ts: str | None = None,
    end_ts: str | None = None,
    load_type: str | None = None,
    week_status: str | None = None,
    day_of_week: str | None = None,
    top_n: int = 20,
    comparison_mode: str = "previous_window",
) -> Dict[str, Any]:
    gen = run_investigation_stream(
        question=question,
        dataset_path=dataset_path,
        start_ts=start_ts,
        end_ts=end_ts,
        load_type=load_type,
        week_status=week_status,
        day_of_week=day_of_week,
        top_n=top_n,
        comparison_mode=comparison_mode,
    )
    while True:
        try:
            next(gen)
        except StopIteration as e:
            return e.value


# ----------------------------
# CLI
# ----------------------------


def main():
    question = (
        " ".join(sys.argv[1:]).strip() or "Investigate performance and explain drivers."
    )

    gen = run_investigation_stream(question=question)
    while True:
        try:
            ev = next(gen)
            if ev["type"] == "status":
                print(f"[{ev.get('stage')}] {ev.get('message')}")
            elif ev["type"] == "meta":
                d = ev.get("data", {})
                if "trace_id" in d:
                    print(
                        f"Trace: https://platform.openai.com/traces/trace?trace_id={d['trace_id']}"
                    )
            elif ev["type"] == "plan":
                print("\nPlan:")
                print(json.dumps(ev["data"], indent=2))
            elif ev["type"] == "error":
                print("\nERROR:", ev.get("message"))
            elif ev["type"] == "report":
                r = ev["data"]
                print("\n=== Executive Summary ===\n")
                print(r.get("executive_summary", ""))
                print("\n=== Markdown Report ===\n")
                print(r.get("markdown_report", ""))
                print("\n=== Follow-ups ===\n")
                for q in r.get("follow_ups", []) or []:
                    print("-", q)
        except StopIteration:
            break


if __name__ == "__main__":
    main()
