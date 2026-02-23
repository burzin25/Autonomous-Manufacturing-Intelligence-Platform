"""
- load_dataset(path) -> DataFrame

- clean_schema(df) -> df (parse timestamps, normalize column names)

- slice(df, start, end, filters) (load type, weekday/weekend, day of week)
"""

from pathlib import Path
import pandas as pd
from typing import Optional
import re


COLUMN_MAP = {
    "date": "ts",
    "Usage_kWh": "usage_kwh",
    "Lagging_Current_Reactive.Power_kVarh": "lagging_reactive_kvarh",
    "Leading_Current_Reactive_Power_kVarh": "leading_reactive_kvarh",
    "CO2(tCO2)": "co2_tco2",
    "Lagging_Current_Power_Factor": "lagging_pf",
    "Leading_Current_Power_Factor": "leading_pf",
    "NSM": "nsm",
    "WeekStatus": "week_status",
    "Day_of_week": "day_of_week",
    "Load_Type": "load_type",
}


def load_dataset(csv_path: str | None = None) -> pd.DataFrame:
    # default path based on your folder structure
    path = Path(csv_path) if csv_path else Path("data/raw/Steel_industry_data.csv")
    df = pd.read_csv(path)

    df = df.rename(columns=COLUMN_MAP)

    # parse timestamp: DD/MM/YYYY HH:MM
    df["ts"] = pd.to_datetime(df["ts"], format="%d/%m/%Y %H:%M", errors="raise")

    df = df.sort_values("ts").reset_index(drop=True)

    # derived fields
    df["date"] = df["ts"].dt.date
    df["hour"] = df["ts"].dt.hour
    df["is_weekend"] = df["week_status"].astype(str).str.lower().eq("weekend")

    return df


def _to_naive_ts(x: str) -> pd.Timestamp:
    """
    Parse a string to Timestamp and drop timezone if present.
    Handles inputs like '2018-11-01T00:00:00Z' from the planner.
    """
    ts = pd.to_datetime(x, utc=True)
    # convert to tz-naive in UTC (drops tz info)
    return ts.tz_convert(None)


_DATE_ONLY = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _normalize_start(x: str) -> str:
    return x + " 00:00:00" if _DATE_ONLY.match(x.strip()) else x


def _normalize_end(x: str) -> str:
    return x + " 23:59:59" if _DATE_ONLY.match(x.strip()) else x


def filter_df(
    df,
    start_ts: Optional[str] = None,
    end_ts: Optional[str] = None,
    load_type: Optional[str] = None,
    week_status: Optional[str] = None,
    day_of_week: Optional[str] = None,
):
    out = df

    if start_ts:
        start = _to_naive_ts(_normalize_start(start_ts))
        out = out[out["ts"] >= start]

    if end_ts:
        end = _to_naive_ts(_normalize_end(end_ts))
        out = out[out["ts"] <= end]

    if load_type:
        out = out[out["load_type"].str.lower() == load_type.strip().lower()]

    if week_status:
        out = out[out["week_status"].str.lower() == week_status.strip().lower()]

    if day_of_week:
        out = out[out["day_of_week"].str.lower() == day_of_week.strip().lower()]

    return out.reset_index(drop=True)
