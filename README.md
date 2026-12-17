# Drive Failure Early Warning

Predicts which hard drives in a data center fleet will fail in the next 30 days, so operations can replace them before data is at risk. Built on Backblaze Drive Stats: daily SMART health readings for every drive in Backblaze's US data centers during 2025.

**Open `dashboard/index.html`** for the results dashboard. `outputs/RESULTS.md` has every number.

## What it found (held-out test, Oct 6 to Nov 24, 2025)

| Question | Answer |
|---|---|
| How many failures can be caught? | Flagging the top 0.1% of the fleet each Monday (about 294 drives a week), XGBoost flagged **247 of 738 failing drives (33.5%)** before they failed. The median warning was **15 days**. |
| Is that better than a simple rule? | Ranking drives by bad-sector count catches 48 (6.5%) at the same alert volume, so the model catches **5.1x** as many failures. |
| How often is an alert right? | 19.5% of alerts were drives that failed within 30 days. The base rate is 0.09%, so alerts are **211x** more likely to be right than a random pick. |
| Which models did I compare? | At the same alert volume: XGBoost 33.5%, neural net on 30-day histories 22.5%, CART 22.0%, CHAID 15.6%, bad-sector rule 6.5%. |
| What warns before a failure? | Rising pending sectors and uncorrectable errors dominate. Drives whose pending sectors rose and were then reallocated failed at **30x** the fleet rate. |
| What can't be predicted? | **22%** of failed drives showed no rise in any error counter in the 60 days before failing. No SMART-based model can catch those. |

## How it works

```
Backblaze daily CSVs (365 days, about 120M drive-days)
   │  src/extract.py   streams the zips, keeps every 2025 failure + a 1-in-50 hash sample of healthy drives
   ▼
data/interim/drive_days_sample.csv.gz   (3.07M drive-days)
   │  src/features.py  DuckDB SQL: US data centers only, 7- and 30-day changes, days-rising counts,
   │                   weekly Monday snapshots, label = fails in next 1-30 days, fleet weights
   ▼
model_table (354,643 snapshots, 9,710 drives, 3,472 failures)
   ├─ src/train.py        CART, CHAID, XGBoost, neural net (MLP on 30-day daily histories), rule baseline
   ├─ src/patterns.py     sequence analysis of warning signals + Apriori-style association rules
   ├─ src/score_fleet.py  weekly replacement queue and API risk tiers
   └─ src/build_outputs.py  dashboard, RESULTS.md, Tableau extracts
api/app.py   FastAPI: POST /score with 31+ days of SMART readings -> probability, tier, top reasons (SHAP)
```

### Design choices
- **Time-based split, no overlap.** The model trains on Feb–Jul snapshots, validates on Aug and is tested on Oct–Nov, and no label windows cross between them.
- **Fleet weighting.** Healthy drives were sampled 1 in 50, so each one carries a weight of 50. This makes precision and alert counts describe the real fleet, not the sample.
- **Evaluated at an alert budget.** Operations teams can only swap so many drives a week, so every model is compared at the same weekly alert volume. ROC-AUC alone would hide that trade-off.
- **API and pipeline compute identical features.** A test checks that the API's feature builder matches the SQL pipeline on real drive histories.

## Run it

```bash
pip install -r requirements.txt
python src/extract.py <path to data_Q1_2025 folder or zip> <Q2> <Q3> <Q4>   # resumable, time-boxed chunks
python src/features.py && python src/train.py && python src/patterns.py
python src/score_fleet.py && python src/build_outputs.py
python -m pytest -q
uvicorn api.app:app --reload   # then POST to /score
```

Get the data from the Backblaze Drive Stats page: data_Q1_2025.zip through data_Q4_2025.zip.

## Limits
- SMART counters differ by manufacturer. Some, such as 187 and 188, are mostly reported by Seagate.
- Association rules count signals at any point in 2025, so they describe failing drives rather than forecast them.
- In the sequence analysis, healthy drives get a full year to show a pattern, while failed drives get 60 days. That makes the pattern fail rates conservative.
- The neural net is a scikit-learn MLP on 30-day histories, not a recurrent network.

Source: Backblaze Drive Stats (MIT License). Cite Backblaze as the source of the data.
