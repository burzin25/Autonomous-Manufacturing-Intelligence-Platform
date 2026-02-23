from __future__ import annotations

import json
import os
import tempfile
from typing import Any, Dict, Generator, Optional, Tuple

import gradio as gr
import pandas as pd

from src.orchestrator import run_investigation_stream


def _safe_json(obj: Any) -> str:
    return json.dumps(obj, indent=2, default=str)


def _text_to_path(text: str, filename: str) -> str:
    path = os.path.join(tempfile.gettempdir(), filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


def _json_to_path(data: dict, filename: str) -> str:
    return _text_to_path(_safe_json(data), filename)


def _df_to_csv_path(df: pd.DataFrame, filename: str = "anomalies.csv") -> str:
    path = os.path.join(tempfile.gettempdir(), filename)
    df.to_csv(path, index=False)
    return path


def build_app() -> gr.Blocks:
    with gr.Blocks(title="Autonomous Energy & Ops Investigator") as demo:
        gr.Markdown(
            "# Autonomous Energy & Ops Investigator\n"
            "Plans → computes deterministically → writes a report. Supports dataset upload or default dataset."
        )

        meta_state = gr.State(value={})
        findings_state = gr.State(value={})

        with gr.Row():
            with gr.Column(scale=4):
                gr.Markdown("## Inputs")

                dataset_file = gr.File(
                    label="Upload dataset CSV (optional)", file_types=[".csv"]
                )
                use_default = gr.Checkbox(
                    label="Use default dataset at data/raw/Steel_industry_data.csv",
                    value=True,
                )

                question = gr.Textbox(
                    label="Question",
                    placeholder="Investigate November 2018 performance. Compare it to October and explain what was elevated during the top spikes.",
                    lines=3,
                )

                with gr.Accordion("Filters", open=True):
                    start_ts = gr.Textbox(
                        label="Start (optional)",
                        placeholder="YYYY-MM-DD or YYYY-MM-DD HH:MM",
                    )
                    end_ts = gr.Textbox(
                        label="End (optional)",
                        placeholder="YYYY-MM-DD or YYYY-MM-DD HH:MM",
                    )

                    load_type = gr.Dropdown(
                        label="Load type",
                        choices=["All", "Light_Load", "Medium_Load", "Maximum_Load"],
                        value="All",
                    )
                    week_status = gr.Dropdown(
                        label="Week status",
                        choices=["All", "Weekday", "Weekend"],
                        value="All",
                    )
                    day_of_week = gr.Dropdown(
                        label="Day of week",
                        choices=[
                            "All",
                            "Monday",
                            "Tuesday",
                            "Wednesday",
                            "Thursday",
                            "Friday",
                            "Saturday",
                            "Sunday",
                        ],
                        value="All",
                    )

                    comparison_mode = gr.Dropdown(
                        label="Comparison mode",
                        choices=["previous_window", "none"],
                        value="previous_window",
                    )

                    top_n = gr.Slider(
                        label="Top anomalies", minimum=5, maximum=50, step=1, value=20
                    )

                with gr.Row():
                    run_btn = gr.Button("Run", variant="primary")
                    stop_btn = gr.Button("Stop", variant="stop")
                    reset_btn = gr.Button("Reset")

            with gr.Column(scale=6):
                gr.Markdown("## Outputs")
                progress = gr.Textbox(label="Progress (streaming)", lines=10)
                report_md = gr.Markdown()

                with gr.Tabs():
                    with gr.Tab("Top Anomalies"):
                        anomalies_df = gr.Dataframe(interactive=False, wrap=True)
                    with gr.Tab("Correlations"):
                        corr_df = gr.Dataframe(interactive=False, wrap=True)

                meta_json = gr.JSON(label="Run metadata")

                with gr.Row():
                    dl_report = gr.File(label="Download report.md")
                    dl_bundle = gr.File(label="Download findings.json")
                    dl_anoms = gr.File(label="Download anomalies.csv")

        def _reset():
            return (
                {},
                {},  # state
                "",
                gr.Markdown.update(value=""),  # progress, report
                gr.Dataframe.update(value=None),
                gr.Dataframe.update(value=None),
                gr.JSON.update(value={}),
                None,
                None,
                None,  # downloads
            )

        def _run(
            file_obj,
            use_default_flag,
            question_text,
            start_text,
            end_text,
            load_type_val,
            week_status_val,
            day_of_week_val,
            comparison_mode_val,
            top_n_val,
        ) -> Generator[
            Tuple[
                dict,
                dict,  # state
                str,
                str,  # progress, report markdown
                Optional[pd.DataFrame],
                Optional[pd.DataFrame],  # anomalies df, corr df
                dict,  # meta json
                Optional[str],
                Optional[str],
                Optional[str],  # downloads
            ],
            None,
            None,
        ]:
            # Choose dataset path
            if file_obj is not None:
                dataset_path = file_obj.name
            else:
                if not use_default_flag:
                    msg = "ERROR: Upload a CSV or enable the default dataset option."
                    yield (
                        {},
                        {},
                        msg,
                        "",
                        None,
                        None,
                        {"error": msg},
                        None,
                        None,
                        None,
                    )
                    return
                dataset_path = None  # orchestrator/data_tools will use default path

            s_ts = (start_text or "").strip() or None
            e_ts = (end_text or "").strip() or None
            lt = None if load_type_val == "All" else load_type_val
            ws = None if week_status_val == "All" else week_status_val
            dow = None if day_of_week_val == "All" else day_of_week_val
            topn = int(top_n_val)

            run_meta: Dict[str, Any] = {
                "ui_inputs": {
                    "dataset_path": dataset_path
                    or "DEFAULT(data/raw/Steel_industry_data.csv)",
                    "start_ts": s_ts,
                    "end_ts": e_ts,
                    "load_type": lt,
                    "week_status": ws,
                    "day_of_week": dow,
                    "comparison_mode": comparison_mode_val,
                    "top_n": topn,
                }
            }
            findings: Dict[str, Any] = {}
            prog_lines: list[str] = []
            markdown_out = ""
            anomalies_table = None
            corr_table = None

            yield (
                run_meta,
                findings,
                "Starting...",
                "",
                None,
                None,
                run_meta,
                None,
                None,
                None,
            )

            for event in run_investigation_stream(
                question=question_text,
                dataset_path=dataset_path,
                start_ts=s_ts,
                end_ts=e_ts,
                load_type=lt,
                week_status=ws,
                day_of_week=dow,
                top_n=topn,
                comparison_mode=comparison_mode_val,
            ):
                et = event.get("type", "status")

                if et == "status":
                    prog_lines.append(
                        f"[{event.get('stage', '')}] {event.get('message', '')}".strip()
                    )

                elif et == "meta":
                    run_meta.update(event.get("data", {}) or {})

                elif et == "plan":
                    run_meta["plan"] = event.get("data", {}) or {}
                    prog_lines.append("[plan] produced")

                elif et == "findings":
                    findings = event.get("data", {}) or {}

                    # anomalies
                    ta = findings.get("top_anomalies")
                    if isinstance(ta, list):
                        anomalies_table = pd.DataFrame(ta)

                    # correlations: list[(feature, corr)]
                    corrs = findings.get("correlations")
                    if (
                        isinstance(corrs, list)
                        and corrs
                        and isinstance(corrs[0], (list, tuple))
                        and len(corrs[0]) == 2
                    ):
                        corr_table = pd.DataFrame(
                            corrs, columns=["feature", "corr_with_usage_kwh"]
                        )
                    elif isinstance(corrs, dict):
                        corr_table = pd.DataFrame(
                            list(corrs.items()),
                            columns=["feature", "corr_with_usage_kwh"],
                        )

                elif et == "report":
                    r = event.get("data", {}) or {}
                    markdown_out = r.get("markdown_report", "") or ""
                    prog_lines.append("[report] generated")

                elif et == "error":
                    prog_lines.append(
                        f"[error] {event.get('message', 'Unknown error')}"
                    )

                report_path = (
                    _text_to_path(markdown_out, "report.md") if markdown_out else None
                )
                bundle_path = (
                    _json_to_path(
                        {"meta": run_meta, "findings": findings}, "findings.json"
                    )
                    if (run_meta or findings)
                    else None
                )
                anoms_path = (
                    _df_to_csv_path(anomalies_table, "anomalies.csv")
                    if isinstance(anomalies_table, pd.DataFrame)
                    and len(anomalies_table)
                    else None
                )

                yield (
                    run_meta,
                    findings,
                    "\n".join(prog_lines[-80:]),
                    markdown_out,
                    anomalies_table,
                    corr_table,
                    run_meta,
                    report_path,
                    bundle_path,
                    anoms_path,
                )

        run_event = run_btn.click(
            fn=_run,
            inputs=[
                dataset_file,
                use_default,
                question,
                start_ts,
                end_ts,
                load_type,
                week_status,
                day_of_week,
                comparison_mode,
                top_n,
            ],
            outputs=[
                meta_state,
                findings_state,
                progress,
                report_md,
                anomalies_df,
                corr_df,
                meta_json,
                dl_report,
                dl_bundle,
                dl_anoms,
            ],
            show_progress=False,
        )

        stop_btn.click(fn=None, inputs=None, outputs=None, cancels=[run_event])
        reset_btn.click(
            fn=_reset,
            inputs=[],
            outputs=[
                meta_state,
                findings_state,
                progress,
                report_md,
                anomalies_df,
                corr_df,
                meta_json,
                dl_report,
                dl_bundle,
                dl_anoms,
            ],
            show_progress=False,
        )

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch(server_name="127.0.0.1", server_port=7860, theme=gr.themes.Soft())
