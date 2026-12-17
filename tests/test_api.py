"""API contract tests plus a parity test: the API's feature builder must reproduce the SQL pipeline."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.app import app
from api.features import FEATURES, build_features

ROOT = Path(__file__).resolve().parents[1]
client = TestClient(app)


def history(n=40, pending_jump=False):
    days = []
    for i in range(n):
        smart = {"smart_5_raw": 0, "smart_187_raw": 0, "smart_188_raw": 0, "smart_197_raw": 0, "smart_198_raw": 0,
                 "smart_199_raw": 0, "smart_9_raw": 30000 + 24 * i, "smart_12_raw": 10, "smart_192_raw": 5,
                 "smart_193_raw": 100, "smart_194_raw": 30, "smart_241_raw": None, "smart_242_raw": None}
        if pending_jump and i >= n - 10:
            smart.update({"smart_197_raw": 8 * (i - n + 11), "smart_5_raw": 16 * (i - n + 11), "smart_198_raw": 8 * (i - n + 11),
                          "smart_187_raw": 3 * (i - n + 11), "smart_188_raw": 2 * (i - n + 11)})
        days.append({"date": str(pd.Timestamp("2025-10-01") + pd.Timedelta(days=i))[:10], "smart": smart})
    return {"serial_number": "TEST123", "capacity_bytes": 16e12, "days": days}


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_rejects_short_history():
    r = client.post("/score", json=history(n=10))
    assert r.status_code == 422


def test_degrading_drive_scores_higher_than_healthy():
    healthy = client.post("/score", json=history()).json()
    bad = client.post("/score", json=history(pending_jump=True)).json()
    assert bad["fail_30d_probability"] > 10 * healthy["fail_30d_probability"]
    assert healthy["tier"] == "Normal"
    assert bad["tier"] in ("Replace this week", "Watch list")
    assert len(bad["reasons"]) >= 1


@pytest.mark.skipif(not (ROOT / "data/drives.duckdb").exists(), reason="pipeline database not built")
def test_feature_parity_with_pipeline():
    import duckdb
    con = duckdb.connect(str(ROOT / "data/drives.duckdb"), read_only=True)
    mt = con.execute("""select * from model_table where serial_number in
                        (select serial_number from model_table where y = 1 and s197 > 0 limit 3)
                        and date >= date '2025-04-01' limit 6""").df()
    checked = 0
    for _, row in mt.iterrows():
        days = con.execute(f"""select * from days where serial_number = '{row.serial_number}'
                               and date <= date '{row.date}' order by date""").df()
        if len(days) < 31 or days.date.diff().dt.days.iloc[1:].max() != 1:
            continue   # parity is defined on unbroken daily histories
        f = build_features(days, row.capacity_bytes)
        for k in FEATURES:
            a, b = f[k], row[k] if k in row else row["s9"] / 8760 if k == "age_years" else np.nan
            if k == "age_years":
                b = row["s9"] / (24 * 365)
            assert (pd.isna(a) and pd.isna(b)) or abs(a - b) < 1e-6, (k, a, b)
        checked += 1
    con.close()
    assert checked >= 1
