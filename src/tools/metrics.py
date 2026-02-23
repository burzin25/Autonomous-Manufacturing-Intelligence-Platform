import numpy as np
import pandas as pd


def robust_zscore(series: pd.Series) -> pd.Series:
    median = series.median()
    mad = (series - median).abs().median()

    if mad == 0 or np.isnan(mad):
        return pd.Series(np.zeros(len(series)), index=series.index)

    return 0.6745 * (series - median) / mad


def compute_anomalies(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """
    Top N anomalies in usage_kwh using robust z-score (MAD-based), computed on the provided df.
    """
    d = df.dropna(subset=["usage_kwh"]).copy()
    if d.empty:
        return pd.DataFrame(
            columns=["ts", "usage_kwh", "z", "load_type", "week_status", "day_of_week"]
        )

    d["z"] = robust_zscore(d["usage_kwh"]).abs()
    d = d.sort_values("z", ascending=False).head(top_n)

    cols = ["ts", "usage_kwh", "z", "load_type", "week_status", "day_of_week"]
    return d[cols]


def compute_correlations(df: pd.DataFrame) -> dict:
    """
    Correlation of usage_kwh with other numeric drivers, sorted by absolute value.
    """
    d = df.dropna(subset=["usage_kwh"]).copy()
    if d.empty:
        return {}

    numeric_cols = [
        "lagging_reactive_kvarh",
        "leading_reactive_kvarh",
        "co2_tco2",
        "lagging_pf",
        "leading_pf",
        "nsm",
    ]

    results = {}
    for col in numeric_cols:
        if col in d.columns:
            s = d[col]
            if s.notna().sum() < 10:
                continue
            results[col] = float(d["usage_kwh"].corr(s))

    return dict(sorted(results.items(), key=lambda kv: abs(kv[1]), reverse=True))


def baseline_summary(df: pd.DataFrame) -> dict:
    d = df.dropna(subset=["usage_kwh"]).copy()
    if d.empty:
        return {
            "rows": 0,
            "usage_mean": None,
            "usage_median": None,
            "usage_std": None,
            "usage_p95": None,
            "usage_p99": None,
        }
    return {
        "rows": int(d.shape[0]),
        "usage_mean": float(d["usage_kwh"].mean()),
        "usage_median": float(d["usage_kwh"].median()),
        "usage_std": float(d["usage_kwh"].std(ddof=1)),
        "usage_p95": float(d["usage_kwh"].quantile(0.95)),
        "usage_p99": float(d["usage_kwh"].quantile(0.99)),
    }


def group_means(df: pd.DataFrame, group_col: str) -> dict:
    d = df.dropna(subset=["usage_kwh"]).copy()
    if d.empty or group_col not in d.columns:
        return {}
    return (
        d.groupby(group_col)["usage_kwh"].mean().sort_values(ascending=False).to_dict()
    )


def add_global_rarity(
    anomalies_df: pd.DataFrame, df_global: pd.DataFrame
) -> pd.DataFrame:
    """
    Adds global percentile rank (0-100) for each anomaly usage value relative to the entire dataset.
    Example: 99.9 means ~99.9th percentile.
    """
    g = df_global.dropna(subset=["usage_kwh"]).copy()
    out = anomalies_df.copy()

    if g.empty or out.empty:
        out["global_percentile_0_100"] = out["global_percentile_0_100"].clip(
            upper=99.99
        )
        return out

    g = g.sort_values("usage_kwh")
    vals = g["usage_kwh"].to_numpy()
    n = len(vals)

    out["global_percentile_0_100"] = out["usage_kwh"].apply(
        lambda v: float(np.searchsorted(vals, v, side="right") / n * 100.0)
    )
    return out


def compare_windows(df_a: pd.DataFrame, df_b: pd.DataFrame) -> dict:
    """
    Compare usage distribution A vs B with simple deltas.
    """
    if df_b is None:
        return {"note": "No comparison window provided."}

    a = df_a.dropna(subset=["usage_kwh"])
    b = df_b.dropna(subset=["usage_kwh"])

    if a.empty or b.empty:
        return {"note": "Insufficient data for comparison."}

    a_mean = float(a["usage_kwh"].mean())
    b_mean = float(b["usage_kwh"].mean())

    delta = a_mean - b_mean
    pct = (delta / b_mean * 100.0) if b_mean != 0 else np.nan

    return {
        "window_a_rows": int(a.shape[0]),
        "window_b_rows": int(b.shape[0]),
        "window_a_usage_mean": a_mean,
        "window_b_usage_mean": b_mean,
        "mean_delta": float(delta),
        "mean_delta_pct": float(pct),
        "a_p95": float(a["usage_kwh"].quantile(0.95)),
        "b_p95": float(b["usage_kwh"].quantile(0.95)),
        "a_p99": float(a["usage_kwh"].quantile(0.99)),
        "b_p99": float(b["usage_kwh"].quantile(0.99)),
    }


def anomaly_context(
    df_window: pd.DataFrame, anomalies_df: pd.DataFrame, tolerance_seconds: int = 60
) -> list[dict]:
    """
    For each anomaly timestamp, attach driver values from the nearest timestamp in df_window
    within a tolerance. This avoids exact-match failures due to tz/format/precision issues.
    """
    drivers = [
        "co2_tco2",
        "lagging_reactive_kvarh",
        "leading_reactive_kvarh",
        "lagging_pf",
        "leading_pf",
        "nsm",
    ]
    drivers = [c for c in drivers if c in df_window.columns]

    if df_window.empty or anomalies_df.empty or not drivers:
        return []

    # Baselines for context
    baselines_median = {c: float(df_window[c].median()) for c in drivers}
    baselines_p95 = {c: float(df_window[c].quantile(0.95)) for c in drivers}

    a = anomalies_df[["ts", "usage_kwh"]].copy()
    w = df_window[["ts"] + drivers].copy()

    a["ts_dt"] = pd.to_datetime(a["ts"], errors="coerce")
    w["ts_dt"] = pd.to_datetime(w["ts"], errors="coerce")

    a = a.dropna(subset=["ts_dt"]).sort_values("ts_dt")
    w = w.dropna(subset=["ts_dt"]).sort_values("ts_dt")

    if a.empty or w.empty:
        return []

    merged = pd.merge_asof(
        a,
        w,
        on="ts_dt",
        direction="nearest",
        tolerance=pd.Timedelta(seconds=tolerance_seconds),
    )

    # keep rows where at least one driver matched
    merged = merged.dropna(subset=drivers, how="all")

    rows = []
    for _, r in merged.iterrows():
        entry = {
            "ts": str(r["ts_dt"]),
            "usage_kwh": float(r["usage_kwh"]),
        }
        for c in drivers:
            if pd.notna(r.get(c)):
                entry[c] = float(r[c])
                entry[f"{c}_median_window"] = baselines_median[c]
                entry[f"{c}_p95_window"] = baselines_p95[c]
        rows.append(entry)

    return rows
