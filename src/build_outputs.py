"""Build the readout numbers, Tableau extracts, and the self-contained dashboard."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def main() -> None:
    comp = pd.read_csv(OUT / "model_comparison.csv")
    te = pd.read_parquet(OUT / "test_scores.parquet")
    lead = json.loads((OUT / "lead_time_summary.json").read_text())
    seq = pd.read_csv(OUT / "sequence_patterns.csv").sort_values("failed_drives", ascending=False).head(6)
    rules = pd.read_csv(OUT / "association_rules.csv")
    rules = rules[rules["items"] <= 2].head(6)
    imp = pd.read_csv(OUT / "xgb_feature_importance.csv", index_col=0)["gain"].head(8)
    weekly = pd.read_csv(OUT / "weekly_queue_results.csv")
    fleet = pd.read_csv(ROOT / "data/interim/fleet_daily_summary.csv", names=["date", "drives", "failures"])
    fleet["month"] = fleet.date.str[:7]
    monthly = fleet.groupby("month").agg(failures=("failures", "sum"), drives=("drives", "mean")).reset_index()

    base = float((te.y * te.weight).sum() / te.weight.sum())
    x = comp[(comp.model == "XGBoost") & (comp.budget_share == 0.001)].iloc[0]
    r = comp[(comp.model.str.startswith("Rule")) & (comp.budget_share == 0.001)].iloc[0]
    stats = {
        "test_window": "Oct 6 to Nov 24, 2025 (weekly Monday scoring)",
        "failing_drives_test": int(x.failing_drives),
        "alerts_per_week": float(x.alerts_per_week),
        "xgb_catch_rate": float(x.drive_catch_rate), "xgb_caught": int(x.drives_caught),
        "xgb_precision": float(x.precision), "base_rate": base, "precision_lift": float(x.precision / base),
        "xgb_median_lead_days": float(x.median_lead_days),
        "rule_catch_rate": float(r.drive_catch_rate), "rule_caught": int(r.drives_caught),
        "xgb_vs_rule": float(x.drives_caught / r.drives_caught),
        **{f"lead_{k}": v for k, v in lead.items()},
    }
    (OUT / "results.json").write_text(json.dumps(stats, indent=2))

    tab = OUT / "tableau"; tab.mkdir(exist_ok=True)
    for name, df in [("model_comparison", comp), ("sequence_patterns", seq), ("association_rules", rules),
                     ("weekly_queue", weekly), ("fleet_monthly", monthly), ("feature_importance", imp.reset_index())]:
        df.to_csv(tab / f"{name}.csv", index=False)

    md = [f"# Results: drive failure early warning (US data centers, 2025)", "",
          f"Test window: {stats['test_window']}. Fleet-weighted (healthy drives sampled 1 in 50).", "",
          "## Model comparison at the same alert volume (top 0.1% of the fleet each week)", "",
          comp[comp.budget_share == 0.001][["model", "pr_auc_fleet", "alerts_per_week", "precision",
                                            "drives_caught", "failing_drives", "drive_catch_rate", "median_lead_days"]]
          .round(3).to_markdown(index=False), "",
          f"Base rate of failing within 30 days: {base:.4%} of drive-weeks. XGBoost alerts are right "
          f"{x.precision:.1%} of the time, {x.precision / base:.0f}x the base rate.", "",
          "## Warning signals before failure (sequence analysis)", "",
          f"- {lead['share_with_no_warning_60d']:.0%} of failed drives showed no rise in any error counter in the 60 days before failing.",
          f"- When there was a warning, the median lead time was {lead['median_lead_days_when_warned']:.0f} days.", "",
          seq.round(3).to_markdown(index=False), "",
          "## Association rules (fleet-weighted, descriptive)", "", rules.round(4).to_markdown(index=False), "",
          "## Weekly replacement queue in the test period", "", weekly.round(3).to_markdown(index=False)]
    (OUT / "RESULTS.md").write_text("\n".join(md) + "\n")

    data = {"stats": stats,
            "comp": comp.to_dict("records"),
            "seq": seq.to_dict("records"), "rules": rules.to_dict("records"),
            "imp": [{"f": k, "g": float(v)} for k, v in imp.items()],
            "weekly": weekly.to_dict("records"), "monthly": monthly.to_dict("records")}
    tpl = (ROOT / "dashboard/template.html").read_text()
    chartjs = (ROOT / "dashboard/vendor/chart.umd.js").read_text()
    html = tpl.replace("/*__DATA__*/null", json.dumps(data, default=str)).replace("/*__CHARTJS__*/", chartjs)
    (ROOT / "dashboard/index.html").write_text(html)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
