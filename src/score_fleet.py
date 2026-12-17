"""Weekly batch scoring: rank the fleet and write the replacement queue an operations team would work.

Also fixes the API's tier thresholds from the test-period score distribution (fleet-weighted):
  top_0.1pct -> 'Replace this week' (about 300 drives per week in a 300K-drive fleet)
  top_1pct   -> 'Watch list'
And measures what working the queue would have delivered in the test period.

Writes models/thresholds.json, outputs/replacement_queue_latest.csv, outputs/weekly_queue_results.csv
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def weighted_quantile(x, w, q):
    o = np.argsort(x); x, w = np.asarray(x)[o], np.asarray(w)[o]
    c = np.cumsum(w) / w.sum()
    return float(x[np.searchsorted(c, q)])


def main() -> None:
    te = pd.read_parquet(ROOT / "outputs/test_scores.parquet")
    thr = {"top_0.1pct": weighted_quantile(te.p_xgb, te.weight, 0.999),
           "top_1pct": weighted_quantile(te.p_xgb, te.weight, 0.99)}
    (ROOT / "models/thresholds.json").write_text(json.dumps(thr, indent=2))

    rows = []
    for d, g in te.groupby("date"):
        q = g[g.p_xgb >= thr["top_0.1pct"]]
        rows.append({"week_of": d.date(), "queue_drives_fleet": q.weight.sum(),
                     "true_failures_in_queue": int(q.y.sum()),
                     "failures_next_30d_fleet": int(g.y.sum()),
                     "precision": (q.y * q.weight).sum() / q.weight.sum() if len(q) else 0.0})
    wk = pd.DataFrame(rows)
    wk.to_csv(ROOT / "outputs/weekly_queue_results.csv", index=False)

    last = te[te.date == te.date.max()].sort_values("p_xgb", ascending=False)
    q = last[last.p_xgb >= thr["top_1pct"]].copy()
    q["tier"] = np.where(q.p_xgb >= thr["top_0.1pct"], "Replace this week", "Watch list")
    q[["serial_number", "model", "datacenter", "tier", "p_xgb", "s5", "s197", "s198", "s187", "s188", "age_years"]] \
        .rename(columns={"p_xgb": "fail_30d_probability"}).to_csv(ROOT / "outputs/replacement_queue_latest.csv", index=False)
    print(json.dumps(thr, indent=2))
    print(wk.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
