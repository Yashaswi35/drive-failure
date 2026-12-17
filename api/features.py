"""Feature builder shared by the API and batch scoring. Mirrors src/features.py exactly:
values are taken from the last row, 7-day and 30-day changes are row lags on daily data,
up30 counts day-over-day increases in the last 30 rows, and s194_vs30 compares today's
temperature with the 30-row average."""
from __future__ import annotations

import pandas as pd

COUNTERS = [5, 187, 188, 197, 198, 199]
OTHER = [9, 12, 192, 193, 194, 241, 242]
FEATURES = ([f"s{c}{sfx}" for c in COUNTERS for sfx in ["", "_d7", "_d30", "_up30"]]
            + ["age_years", "s12", "s192", "s193", "s194", "s194_vs30", "capacity_tb"])


def build_features(days: pd.DataFrame, capacity_bytes: float) -> dict:
    """days: one row per day, oldest first, columns smart_<id>_raw. Uses the last row as 'today'."""
    d = days.reset_index(drop=True)
    last = len(d) - 1
    f: dict[str, float] = {}
    for c in COUNTERS:
        col = f"smart_{c}_raw"
        x = pd.to_numeric(d.get(col), errors="coerce") if col in d else pd.Series([float("nan")] * len(d))
        f[f"s{c}"] = x.iloc[last]
        f[f"s{c}_d7"] = x.iloc[last] - x.iloc[last - 7] if last >= 7 else float("nan")
        f[f"s{c}_d30"] = x.iloc[last] - x.iloc[last - 30] if last >= 30 else float("nan")
        inc = (x > x.shift(1)).astype(int)
        f[f"s{c}_up30"] = float(inc.iloc[max(0, last - 29): last + 1].sum())
    for c in OTHER:
        col = f"smart_{c}_raw"
        f[f"s{c}"] = pd.to_numeric(d[col], errors="coerce").iloc[last] if col in d else float("nan")
    t = pd.to_numeric(d["smart_194_raw"], errors="coerce") if "smart_194_raw" in d else pd.Series([float("nan")])
    f["s194_vs30"] = t.iloc[last] - t.iloc[max(0, last - 29): last + 1].mean()
    f["age_years"] = f["s9"] / (24 * 365)
    f["capacity_tb"] = round(capacity_bytes / 1e12)
    return {k: f[k] for k in FEATURES}
