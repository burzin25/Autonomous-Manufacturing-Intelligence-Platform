from pydantic import BaseModel, Field
from typing import Optional, Literal, List


class Filters(BaseModel):
    start_ts: Optional[str] = Field(default=None, description="e.g. 2018-11-01")
    end_ts: Optional[str] = Field(default=None, description="e.g. 2018-11-30 23:59")
    load_type: Optional[Literal["Light_Load", "Medium_Load", "Maximum_Load"]] = None
    week_status: Optional[Literal["Weekday", "Weekend"]] = None
    day_of_week: Optional[
        Literal[
            "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"
        ]
    ] = None


class Comparison(BaseModel):
    mode: Literal["none", "previous_window"] = "previous_window"
    # Optional overrides
    start_ts: Optional[str] = None
    end_ts: Optional[str] = None


class AnalysisPlan(BaseModel):
    intent: Literal["performance_investigation", "anomaly_investigation"] = (
        "performance_investigation"
    )
    top_n: int = Field(default=15, ge=5, le=50)

    filters: Filters = Field(default_factory=Filters)

    baseline_scope: Literal["local", "global", "both"] = "both"

    comparison: Comparison = Field(default_factory=Comparison)

    explain: List[
        Literal[
            "top_anomalies",
            "correlations",
            "baseline_summary",
            "by_load_type_summary",
            "weekday_vs_weekend_summary",
            "window_comparison",
        ]
    ] = Field(
        default_factory=lambda: [
            "top_anomalies",
            "baseline_summary",
            "window_comparison",
            "by_load_type_summary",
            "weekday_vs_weekend_summary",
            "correlations",
        ]
    )
