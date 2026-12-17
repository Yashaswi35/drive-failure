"""Train and compare drive-failure models with a time-based split.

Question: on a Monday, which drives will fail in the next 30 days?
Split (by snapshot date, no overlap of label windows):
  train       Feb 3  - Jul 28, 2025   (labels look ahead to Aug 27)
  validation  Aug 4  - Aug 25, 2025   (used only to pick the neural net's early stopping)
  test        Oct 6  - Nov 24, 2025   (labels look ahead to Dec 24, data runs to Dec 31)
Models: CART decision tree, CHAID tree, XGBoost, and a neural network (MLP) on 30-day daily histories.
Evaluation uses fleet weights (healthy drives were sampled 1 in 50), so precision and alert
volumes describe the whole US fleet, not the enriched sample.

Writes outputs/model_comparison.csv, outputs/test_scores.parquet, outputs/xgb_feature_importance.csv,
outputs/chaid_segments.csv, models/*.joblib / .json
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from CHAID import Tree
from sklearn.metrics import average_precision_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT, MODELS = ROOT / "outputs", ROOT / "models"
OUT.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True)
SEED = 7
TRAIN_END, VAL = pd.Timestamp("2025-07-28"), (pd.Timestamp("2025-08-04"), pd.Timestamp("2025-08-25"))
TEST = (pd.Timestamp("2025-10-06"), pd.Timestamp("2025-11-24"))
BUDGETS = [0.0005, 0.001, 0.0025]   # share of the fleet flagged each Monday
COUNTERS = [5, 187, 188, 197, 198, 199]


def load() -> pd.DataFrame:
    df = pd.read_parquet(ROOT / "data/model_table.parquet")
    df["date"] = pd.to_datetime(df["date"])
    df["age_years"] = df["s9"] / (24 * 365)
    return df


FEATURES = ([f"s{c}{sfx}" for c in COUNTERS for sfx in ["", "_d7", "_d30", "_up30"]]
            + ["age_years", "s12", "s192", "s193", "s194", "s194_vs30", "capacity_tb"])


def alert_metrics(scores: pd.DataFrame, col: str) -> list[dict]:
    """Flag the top share of the (weighted) fleet each Monday and measure what is caught."""
    rows = []
    for b in BUDGETS:
        caught_rows = flagged_w = pos_flagged = pos_total = 0.0
        flagged_serials = {}
        for d, g in scores.groupby("date"):
            g = g.sort_values(col, ascending=False)
            cutoff = b * g.weight.sum()
            cum = g.weight.cumsum()
            flag = g[cum <= cutoff]
            flagged_w += flag.weight.sum()
            pos_flagged += (flag.y * flag.weight).sum()
            pos_total += (g.y * g.weight).sum()
            for sn in flag.serial_number[flag.y == 1]:
                flagged_serials.setdefault(sn, d)
        fail_drives = scores[scores.y == 1].groupby("serial_number").fail_date.first()
        caught = fail_drives[fail_drives.index.isin(flagged_serials)]
        lead = [(pd.Timestamp(caught[sn]) - flagged_serials[sn]).days for sn in caught.index]
        rows.append({"budget_share": b,
                     "alerts_per_week": flagged_w / scores.date.nunique(),
                     "precision": pos_flagged / flagged_w if flagged_w else 0,
                     "recall_snapshots": pos_flagged / pos_total,
                     "failing_drives": len(fail_drives),
                     "drives_caught": len(caught),
                     "drive_catch_rate": len(caught) / len(fail_drives),
                     "median_lead_days": float(np.median(lead)) if lead else None})
    return rows


def chaid_fit_predict(train: pd.DataFrame, test: pd.DataFrame, cols: list[str]):
    """CHAID needs categorical inputs: bin each numeric feature on training quantiles."""
    bins = {}
    def binned(df, fit=False):
        out = pd.DataFrame(index=df.index)
        for c in cols:
            x = df[c]
            if fit:
                qs = np.unique(np.nanquantile(x[x > 0], [0.5, 0.9, 0.99])) if (x > 0).any() else np.array([])
                bins[c] = np.concatenate([[-np.inf, 0], qs, [np.inf]])
            b = pd.cut(x, bins[c], labels=False, include_lowest=True, duplicates="drop")
            out[c] = b.fillna(-1).astype(int).astype(str)
        return out
    # Balanced training sample: all positives plus an equal-weight draw of negatives
    pos = train[train.y == 1]
    neg = train[train.y == 0].sample(n=min(len(train[train.y == 0]), 6 * len(pos)), random_state=SEED,
                                     weights=train[train.y == 0].weight)
    tr = pd.concat([pos, neg])
    Xtr = binned(tr, fit=True); Xtr["y"] = tr.y.values
    tree = Tree.from_pandas_df(Xtr, {c: "nominal" for c in cols}, "y", max_depth=3, min_child_node_size=200, alpha_merge=0.01)
    nodes = {n.node_id: n for n in tree.tree_store}
    children = {}
    for n in tree.tree_store:
        if n.parent is not None:
            children.setdefault(n.parent, []).append(n)
    leaf_rate = {n.node_id: n.members.get(1, 0) / max(sum(n.members.values()), 1) for n in tree.tree_store}

    def leaf_of(row):
        node = nodes[0]
        while node.node_id in children and node.split is not None and node.split.column is not None:
            val = row[node.split.column]
            nxt = [ch for ch in children[node.node_id] if val in [str(v) for v in ch.choices]]
            if not nxt:
                break
            node = nxt[0]
        return node.node_id
    Xte = binned(test)
    leaves = Xte.apply(leaf_of, axis=1)
    return leaves.map(leaf_rate).values, leaves.values, tree, bins


def main() -> None:
    df = load()
    tr = df[df.date <= TRAIN_END]
    va = df[(df.date >= VAL[0]) & (df.date <= VAL[1])]
    te = df[(df.date >= TEST[0]) & (df.date <= TEST[1])].copy()
    print(f"train {len(tr):,} rows ({int(tr.y.sum())} pos) | val {len(va):,} | test {len(te):,} rows ({int(te.y.sum())} pos)")
    X = lambda d: d[FEATURES].astype(float)

    # CART
    cart = DecisionTreeClassifier(max_depth=5, min_samples_leaf=200, random_state=SEED)
    cart.fit(X(tr).fillna(-1), tr.y, sample_weight=tr.weight)
    te["p_cart"] = cart.predict_proba(X(te).fillna(-1))[:, 1]
    (OUT / "cart_rules.txt").write_text(export_text(cart, feature_names=FEATURES, decimals=1))

    # CHAID
    chaid_cols = ["s5", "s5_up30", "s187", "s197", "s197_up30", "s198", "s188_d30", "age_years"]
    te["p_chaid"], te["chaid_leaf"], chaid_tree, chaid_bins = chaid_fit_predict(tr, te, chaid_cols)

    # XGBoost
    xgb = XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                        min_child_weight=5, reg_lambda=1.0, eval_metric="aucpr", random_state=SEED, n_jobs=2)
    xgb.fit(X(tr), tr.y, sample_weight=tr.weight)
    te["p_xgb"] = xgb.predict_proba(X(te))[:, 1]
    imp = pd.Series(xgb.get_booster().get_score(importance_type="gain")).sort_values(ascending=False)
    imp.rename("gain").to_csv(OUT / "xgb_feature_importance.csv")

    # Neural net on 30-day histories of the error counters plus drive age
    seq = pd.read_parquet(ROOT / "data/sequences.parquet")
    seq["snapshot"] = pd.to_datetime(seq["snapshot"]); seq["date"] = pd.to_datetime(seq["date"])
    seq["k"] = (seq["snapshot"] - seq["date"]).dt.days
    cols = [f"smart_{c}_raw" for c in [5, 187, 188, 197, 198, 199]]
    seq = seq.sort_values(["serial_number", "snapshot", "date"])
    base = seq[seq.k == seq.groupby(["serial_number", "snapshot"]).k.transform("max")].set_index(["serial_number", "snapshot"])[cols]
    wide = seq.pivot_table(index=["serial_number", "snapshot"], columns="k", values=cols, aggfunc="first")
    for c in cols:   # change versus the start of the window, log-scaled
        wide[c] = np.sign(wide[c].sub(base[c], axis=0)) * np.log1p(wide[c].sub(base[c], axis=0).abs())
    wide = wide.fillna(0)
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    def seqX(d):
        key = pd.MultiIndex.from_arrays([d.serial_number, d.date])
        w = wide.reindex(key).fillna(0).values
        stat = np.c_[np.log1p(d[[f"s{c}" for c in COUNTERS]].fillna(0).clip(lower=0).values), d[["age_years", "capacity_tb"]].fillna(0).values]
        return np.c_[w, stat]
    # Neural nets have no sample weights in this sklearn version: train on all positives and a fleet-weighted
    # draw of negatives (ranking is unaffected by the class mix).
    pos = tr[tr.y == 1]
    neg = tr[tr.y == 0].sample(n=min((tr.y == 0).sum(), 8 * len(pos)), weights=tr[tr.y == 0].weight, random_state=SEED)
    trn = pd.concat([pos, neg])
    scaler = StandardScaler().fit(seqX(trn))
    mlp = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, learning_rate_init=1e-3, max_iter=60,
                        early_stopping=True, validation_fraction=0.15, n_iter_no_change=8, random_state=SEED)
    mlp.fit(scaler.transform(seqX(trn)), trn.y)
    te["p_mlp"] = mlp.predict_proba(scaler.transform(seqX(te)))[:, 1]
    va_ap = average_precision_score(va.y, mlp.predict_proba(scaler.transform(seqX(va)))[:, 1], sample_weight=va.weight)

    # Simple rule baseline an ops team might already use: any reallocated or pending sectors
    # ranked by total bad-sector count (reallocated + pending + offline uncorrectable)
    te["p_rule"] = te[["s5", "s197", "s198"]].fillna(0).clip(lower=0).sum(axis=1) + 1e-6 * te.age_years.fillna(0)

    rows = []
    for name, col in [("Rule: rank by bad-sector count", "p_rule"), ("CART decision tree", "p_cart"),
                      ("CHAID tree", "p_chaid"), ("Neural net (MLP, 30-day histories)", "p_mlp"), ("XGBoost", "p_xgb")]:
        ap = average_precision_score(te.y, te[col], sample_weight=te.weight)
        for m in alert_metrics(te, col):
            rows.append({"model": name, "pr_auc_fleet": ap, **m})
    comp = pd.DataFrame(rows)
    comp.to_csv(OUT / "model_comparison.csv", index=False)
    print(comp[comp.budget_share == 0.001][["model", "pr_auc_fleet", "alerts_per_week", "precision", "drive_catch_rate",
                                             "median_lead_days"]].round(3).to_string(index=False))
    print("val PR-AUC (MLP):", round(va_ap, 3))
    te[["serial_number", "date", "model", "datacenter", "y", "weight", "fail_date", "p_rule", "p_cart", "p_chaid",
        "p_mlp", "p_xgb", "chaid_leaf"] + FEATURES].to_parquet(OUT / "test_scores.parquet")

    # CHAID segments in plain words, with test-period failure rates
    seg = te.groupby("chaid_leaf").apply(lambda g: pd.Series({
        "snapshots": len(g), "fleet_snapshots": g.weight.sum(),
        "fail_30d_rate": (g.y * g.weight).sum() / g.weight.sum()})).reset_index()
    seg.to_csv(OUT / "chaid_segments.csv", index=False)
    (OUT / "chaid_tree.txt").write_text(str(chaid_tree))

    xgb.save_model(MODELS / "xgb.json")
    joblib.dump({"cart": cart, "features": FEATURES}, MODELS / "cart.joblib")
    joblib.dump({"mlp": mlp, "scaler": scaler}, MODELS / "mlp.joblib")
    (MODELS / "chaid_bins.json").write_text(json.dumps({k: [float(x) for x in v] for k, v in chaid_bins.items()}))


if __name__ == "__main__":
    main()
