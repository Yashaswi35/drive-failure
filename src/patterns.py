"""Sequence analysis and association rules on drive warning signals (US data centers, 2025).

Warning event = the first day a drive's error counter rises within the window.
Sequence analysis: for each failed drive, the order of warning events in the 60 days before failure,
how much lead time the first warning gives, and how often the same ordered pattern appears in healthy
drives (fleet-weighted), so each pattern gets a hit rate, not just a count.
Association rules: drive-level items (which counters rose this year, age, heat) mined Apriori-style for
rules that predict failure, with fleet-weighted support, confidence and lift.

Writes outputs/sequence_patterns.csv, outputs/lead_time_summary.json, outputs/association_rules.csv
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
NAMES = {5: "Reallocated sectors", 187: "Uncorrectable errors", 188: "Command timeouts",
         197: "Pending sectors", 198: "Offline uncorrectable", 199: "Interface CRC errors"}
SHORT = {5: "REALLOC", 187: "UNCORR", 188: "TIMEOUT", 197: "PENDING", 198: "OFFLINE", 199: "CRC"}
HEALTHY_WEIGHT = 50


def main() -> None:
    con = duckdb.connect(str(ROOT / "data/drives.duckdb"), read_only=True)
    ev = con.execute(f"""
        select serial_number, fail_date, max(smart_194_raw) as max_temp, max(smart_9_raw) / 8760.0 as age_years,
               {', '.join(f"min(case when inc{c} = 1 and (fail_date is null or date >= fail_date - interval 60 day) then date end) as first_{c}" for c in NAMES)},
               {', '.join(f"max(inc{c}) as any_{c}" for c in NAMES)}
        from stage1
        group by serial_number, fail_date
    """).df()
    con.close()
    ev["failed"] = ev.fail_date.notna().astype(int)
    ev["w"] = np.where(ev.failed == 1, 1, HEALTHY_WEIGHT)

    # ---------- Sequence analysis ----------
    def seq_of(r):
        firsts = [(r[f"first_{c}"], SHORT[c]) for c in NAMES if pd.notna(r[f"first_{c}"])]
        return " > ".join(n for _, n in sorted(firsts)[:3]) if firsts else "(no warning)"
    ev["sequence"] = ev.apply(seq_of, axis=1)
    f = ev[ev.failed == 1].copy()
    first_warn = f[[f"first_{c}" for c in NAMES]].min(axis=1)
    f["lead_days"] = (pd.to_datetime(f.fail_date) - pd.to_datetime(first_warn)).dt.days
    silent = (f.sequence == "(no warning)").mean()
    lead = {"failed_drives": int(len(f)),
            "share_with_no_warning_60d": float(silent),
            "share_with_warning_60d": float(1 - silent),
            "median_lead_days_when_warned": float(f.lead_days.median()),
            "share_warned_7plus_days_ahead": float((f.lead_days >= 7).mean())}
    (OUT / "lead_time_summary.json").write_text(json.dumps(lead, indent=2))

    pat = ev[ev.sequence != "(no warning)"].groupby("sequence").apply(lambda g: pd.Series({
        "failed_drives": int(g.failed.sum()),
        "fleet_drives_with_pattern": float(g.w.sum()),
        "fail_rate_given_pattern": float((g.failed * g.w).sum() / g.w.sum()),
    })).reset_index()
    base = (ev.failed * ev.w).sum() / ev.w.sum()
    pat["lift_vs_fleet"] = pat.fail_rate_given_pattern / base
    pat["share_of_failures"] = pat.failed_drives / len(f)
    pat = pat[pat.failed_drives >= 15].sort_values("failed_drives", ascending=False)
    pat.to_csv(OUT / "sequence_patterns.csv", index=False)

    # ---------- Association rules (Apriori-style, fleet-weighted) ----------
    items = {f"{SHORT[c]} rose": ev[f"any_{c}"].fillna(0) > 0 for c in NAMES}
    items["Age 5+ years"] = ev.age_years.fillna(0) >= 5
    items["Ran hot (max temp in top 10%)"] = ev.max_temp > np.nanquantile(ev.max_temp, 0.9)
    I = pd.DataFrame(items)
    W = ev.w.values; y = ev.failed.values; total = W.sum()
    rules = []
    for k in (1, 2, 3):
        for combo in itertools.combinations(I.columns, k):
            m = I[list(combo)].all(axis=1).values
            sup = W[m].sum() / total
            if sup < 0.001:          # minimum support: 0.1% of the fleet
                continue
            conf = (W[m] * y[m]).sum() / W[m].sum()
            rules.append({"antecedent": " AND ".join(combo), "items": k, "support_fleet": sup,
                          "confidence_fail": conf, "lift": conf / base,
                          "failed_drives_covered": int(y[m].sum())})
    rules = pd.DataFrame(rules).sort_values("lift", ascending=False)
    rules.to_csv(OUT / "association_rules.csv", index=False)

    print(json.dumps(lead, indent=2))
    print(f"fleet base failure rate (2025, US sample, weighted): {base:.4f}")
    print(pat.head(8).round(4).to_string(index=False))
    print(rules.head(10).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
