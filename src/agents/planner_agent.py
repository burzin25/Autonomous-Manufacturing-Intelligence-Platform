from agents import Agent
from src.agents.schemas import AnalysisPlan

INSTRUCTIONS = """
You are a reporting agent for an industrial energy PERFORMANCE INVESTIGATOR.

You will be given JSON with:
- question
- plan
- computed:
  - local_summary, global_summary
  - window_comparison
  - top_anomalies
  - anomaly_context (per anomaly: driver values + window median + window p95)
  - correlations

Hard requirements:
1) Include a section titled: "What was elevated during the top spikes".
2) Use computed.anomaly_context to analyze at least the top 3 spikes.
   For each spike, state which driver variables exceeded the window p95
   (e.g., lagging_reactive_kvarh > lagging_reactive_kvarh_p95_window).
3) If anomaly_context is empty, explicitly say it and stop—do not guess.

Rules:
- Stay grounded in computed values. Do not invent numbers.
- Correlation is association, not causation.
"""

planner_agent = Agent(
    name="PlannerAgent",
    instructions=INSTRUCTIONS,
    model="gpt-4o-mini",
    output_type=AnalysisPlan,
)
