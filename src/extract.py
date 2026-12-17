"""Stream Backblaze Drive Stats daily CSVs (folders or zips) and keep a modeling sample.

Pass 1: collect every serial number that failed in the period.
Pass 2: keep the full daily history of (a) every failed drive and (b) a deterministic
        ~2% sample of drives that did not fail, with the SMART attributes used for modeling.
Writes data/interim/drive_days_sample.csv.gz and data/interim/fleet_daily_summary.csv
"""
import csv, gzip, io, json, sys, time, zipfile, zlib
from pathlib import Path
import pandas as pd

SRC = [Path(p) for p in sys.argv[1:]]
OUT = Path(__file__).resolve().parents[1] / "data/interim"
OUT.mkdir(parents=True, exist_ok=True)
SMART = [1, 5, 7, 9, 10, 12, 187, 188, 189, 192, 193, 194, 197, 198, 199, 240, 241, 242]
BASE = ["date", "serial_number", "model", "capacity_bytes", "failure", "datacenter"]
COLS = BASE + [f"smart_{i}_raw" for i in SMART]

def day_files():
    for s in SRC:
        if s.is_dir():
            for f in sorted(s.rglob("*.csv")):
                if not f.name.startswith("._"):
                    yield f.name, (lambda f=f: open(f, "rb"))
        elif s.suffix == ".zip":
            z = zipfile.ZipFile(s)
            for n in sorted(z.namelist()):
                if n.endswith(".csv") and "__MACOSX" not in n and not Path(n).name.startswith("._"):
                    yield Path(n).name, (lambda n=n, z=z: z.open(n))

def read(opener, usecols):
    with opener() as fh:
        head = fh.readline().decode().strip().split(",")
    cols = [c for c in usecols if c in head]
    with opener() as fh:
        return pd.read_csv(fh, usecols=cols, low_memory=False)

files = list(day_files())
STATE = OUT / "state.json"
st = json.loads(STATE.read_text()) if STATE.exists() else {"phase": 1, "i": 0}
T0, BUDGET = time.time(), float(__import__("os").environ.get("BUDGET", "150"))
print(len(files), "daily files, resuming", st, flush=True)

def keep(sn):  # deterministic 2% sample of all drives
    return zlib.crc32(str(sn).encode()) % 50 == 0

if st["phase"] == 1:
    with open(OUT / "failed_serials.txt", "a") as ff, open(OUT / "fleet_daily_summary.csv", "a") as fs:
        while st["i"] < len(files) and time.time() - T0 < BUDGET:
            name, op = files[st["i"]]
            d = read(op, ["date", "serial_number", "failure"])
            for sn in d.loc[d.failure == 1, "serial_number"]:
                ff.write(f"{sn}\n")
            fs.write(f"{d.date.iloc[0]},{len(d)},{int(d.failure.sum())}\n")
            st["i"] += 1
    if st["i"] >= len(files):
        st = {"phase": 2, "i": 0}
    STATE.write_text(json.dumps(st)); print("state", st, flush=True)

if st["phase"] == 2 and time.time() - T0 < BUDGET:
    failed = set((OUT / "failed_serials.txt").read_text().split())
    with gzip.open(OUT / "drive_days_sample.csv.gz", "at") as out:
        while st["i"] < len(files) and time.time() - T0 < BUDGET:
            name, op = files[st["i"]]
            d = read(op, COLS)
            d = d[d.serial_number.isin(failed) | d.serial_number.map(keep)]
            for c in COLS:
                if c not in d.columns: d[c] = pd.NA
            d[COLS].to_csv(out, index=False, header=(st["i"] == 0))
            st["i"] += 1
    if st["i"] >= len(files):
        st = {"phase": 3, "i": 0}
    STATE.write_text(json.dumps(st)); print("state", st, "failed", len(failed), flush=True)
if st["phase"] == 3:
    print("DONE", flush=True)
