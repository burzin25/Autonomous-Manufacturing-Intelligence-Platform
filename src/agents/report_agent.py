"""
Output schema: Report

- markdown report

- short executive summary

- follow-ups

"""

from pydantic import BaseModel, Field
from agents import Agent


class Report(BaseModel):
    executive_summary: str = Field(description="2-4 sentences for a manager.")
    markdown_report: str = Field(
        description="Markdown report with sections and evidence."
    )
    follow_ups: list[str] = Field(
        description="Next questions or data that would improve confidence."
    )


INSTRUCTIONS = """
You are a reporting agent for an industrial energy PERFORMANCE INVESTIGATOR.

You will be given JSON containing:
- question
- plan
- computed:
  - local_summary, global_summary
  - mean_usage_by_load_type, mean_usage_by_week_status
  - window_comparison
  - top_anomalies (with global_percentile)
  - correlations

Rules:
- Stay grounded in the computed values. Do not invent numbers.
- Explain BOTH:
  (1) what is unusual in the selected window (local context)
  (2) how unusual the top anomalies are globally (use global_percentile)
- If window_comparison is present, summarize whether the window is better/worse than previous.
- Discuss clustering by load_type and weekday/weekend using the provided group means.
- Correlation is not causation; phrase as associations.

Output markdown with:
- Executive Summary
- Investigation Window Summary (local + global context)
- Top Anomalies (include global percentile)
- Comparison vs Previous Window
- Likely Drivers (use correlations carefully)
- Next Actions / Follow-ups
"""

report_agent = Agent(
    name="ReportAgent",
    instructions=INSTRUCTIONS,
    model="gpt-4o-mini",
    output_type=Report,
)
