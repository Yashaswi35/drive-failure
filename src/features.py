"""Build the modeling table from the extracted drive-day sample.

Steps (DuckDB SQL):
  1. Keep US data centers only (phx1, sac0, sac2, iad1).
  2. Find each drive's first failure date and drop any rows after it.
  3. Compute SMART features at each drive-day: current value, change over the last 7 and 30 days,
     and days in the last 30 with an increase, for the error counters that matter.
  4. Keep one snapshot per drive per week (Mondays): the day an operations team would score the fleet.
  5. Label: will the drive fail in the next 1 to 30 days?
  6. Weight: every failed drive is in the sample, healthy drives are a 2% hash sample,
     so healthy rows get weight 50 to represent the fleet.

Writes data/model_table.parquet and data/sequences.parquet (30-day histories for the neural net).
"""
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
US_DCS = ("phx1", "sac0", "sac2", "iad1")
COUNTERS = [5, 187, 188, 197, 198, 199]       # error counters: reallocated, uncorrectable, timeouts, pending, offline, CRC
OTHER = [9, 12, 192, 193, 194, 241, 242]      # age hours, power cycles, retracts, load cycles, temperature, LBAs written/read
HEALTHY_WEIGHT = 50                           # 1 in 50 healthy drives sampled


def main() -> None:
    con = duckdb.connect(str(ROOT / "data/drives.duckdb"))
    con.execute(f"""
        create or replace table raw as
        select * from read_csv('{ROOT}/data/interim/drive_days_sample.csv.gz', header = true, sample_size = -1)
        where datacenter in {US_DCS}
    """)
    con.execute("""
        create or replace table first_fail as
        select serial_number, min(date) as fail_date from raw where failure = 1 group by 1
    """)
    con.execute("""
        create or replace table days as
        select r.*, f.fail_date
        from raw r left join first_fail f using (serial_number)
        where f.fail_date is null or r.date <= f.fail_date
    """)

    win = "partition by serial_number order by date"
    # Stage 1: day-over-day increase flags and lagged values (window functions cannot be nested)
    stage1 = []
    for c in COUNTERS:
        col = f"smart_{c}_raw"
        stage1 += [f"case when {col} > lag({col}) over ({win}) then 1 else 0 end as inc{c}",
                   f"lag({col}, 7) over ({win}) as lag7_{c}",
                   f"lag({col}, 30) over ({win}) as lag30_{c}"]
    con.execute(f"create or replace table stage1 as select *, {', '.join(stage1)} from days")
    feats = []
    for c in COUNTERS:
        col = f"smart_{c}_raw"
        feats += [f"{col} as s{c}", f"{col} - lag7_{c} as s{c}_d7", f"{col} - lag30_{c} as s{c}_d30",
                  f"sum(inc{c}) over ({win} rows between 29 preceding and current row) as s{c}_up30"]
    for c in OTHER:
        feats.append(f"smart_{c}_raw as s{c}")
    feats.append(f"smart_194_raw - avg(smart_194_raw) over ({win} rows between 29 preceding and current row) as s194_vs30")
    con.execute(f"""
        create or replace table feat_daily as
        select serial_number, date, model, capacity_bytes, datacenter, fail_date,
               datediff('day', date, fail_date) as days_to_failure,
               {', '.join(feats)}
        from stage1
    """)
    # increases counted on day 1 are artifacts of the window start: fine, lag() is null there so the case is 0

    con.execute(f"""
        create or replace table model_table as
        select *,
               case when days_to_failure between 1 and 30 then 1 else 0 end as y,
               case when fail_date is null then {HEALTHY_WEIGHT} else 1 end as weight,
               case when fail_date is null then 0 else 1 end as drive_failed_2025,
               round(capacity_bytes / 1e12) as capacity_tb,
               split_part(model, ' ', 1) as model_prefix
        from feat_daily
        where dayofweek(date) = 1                -- Mondays
          and date >= date '2025-02-03'          -- 30 days of history behind every snapshot
          and (days_to_failure is null or days_to_failure >= 1)
    """)
    con.execute(f"copy model_table to '{ROOT}/data/model_table.parquet' (format parquet)")

    # 30-day daily histories of the error counters, for the sequence neural net
    seq_cols = ", ".join(f"smart_{c}_raw" for c in [5, 187, 188, 197, 198, 199, 194])
    con.execute(f"""
        copy (
            select d.serial_number, m.date as snapshot, d.date, {seq_cols}
            from days d
            join model_table m on m.serial_number = d.serial_number
                 and d.date between m.date - interval 29 day and m.date
        ) to '{ROOT}/data/sequences.parquet' (format parquet)
    """)
    print(con.execute("""
        select count(*) rows, count(distinct serial_number) drives, sum(y) positives,
               count(distinct case when drive_failed_2025 = 1 then serial_number end) failed_drives,
               sum(weight) fleet_weighted_rows
        from model_table
    """).df().to_string(index=False))
    con.close()


if __name__ == "__main__":
    main()
