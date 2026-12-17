# Results: drive failure early warning (US data centers, 2025)

Test window: Oct 6 to Nov 24, 2025 (weekly Monday scoring). Fleet-weighted (healthy drives sampled 1 in 50).

## Model comparison at the same alert volume (top 0.1% of the fleet each week)

| model                              |   pr_auc_fleet |   alerts_per_week |   precision |   drives_caught |   failing_drives |   drive_catch_rate |   median_lead_days |
|:-----------------------------------|---------------:|------------------:|------------:|----------------:|-----------------:|-------------------:|-------------------:|
| Rule: rank by bad-sector count     |          0.015 |           270.5   |       0.041 |              48 |              738 |              0.065 |                 18 |
| CART decision tree                 |          0.066 |           269.125 |       0.136 |             162 |              738 |              0.22  |                 16 |
| CHAID tree                         |          0.035 |           275.125 |       0.094 |             115 |              738 |              0.156 |                 18 |
| Neural net (MLP, 30-day histories) |          0.057 |           278.875 |       0.115 |             166 |              738 |              0.225 |                 14 |
| XGBoost                            |          0.124 |           294.25  |       0.195 |             247 |              738 |              0.335 |                 15 |

Base rate of failing within 30 days: 0.0923% of drive-weeks. XGBoost alerts are right 19.5% of the time, 211x the base rate.

## Warning signals before failure (sequence analysis)

- 22% of failed drives showed no rise in any error counter in the 60 days before failing.
- When there was a warning, the median lead time was 42 days.

| sequence                    |   failed_drives |   fleet_drives_with_pattern |   fail_rate_given_pattern |   lift_vs_fleet |   share_of_failures |
|:----------------------------|----------------:|----------------------------:|--------------------------:|----------------:|--------------------:|
| PENDING                     |             402 |                        3302 |                     0.122 |           9.977 |               0.104 |
| PENDING > REALLOC           |             261 |                         711 |                     0.367 |          30.083 |               0.068 |
| REALLOC > UNCORR            |             246 |                         996 |                     0.247 |          20.241 |               0.064 |
| OFFLINE > PENDING > REALLOC |             211 |                        1061 |                     0.199 |          16.297 |               0.055 |
| REALLOC > OFFLINE > PENDING |             176 |                         626 |                     0.281 |          23.04  |               0.046 |
| REALLOC > PENDING           |             165 |                         465 |                     0.355 |          29.079 |               0.043 |

## Association rules (fleet-weighted, descriptive)

| antecedent                    |   items |   support_fleet |   confidence_fail |    lift |   failed_drives_covered |
|:------------------------------|--------:|----------------:|------------------:|--------:|------------------------:|
| TIMEOUT rose AND OFFLINE rose |       2 |          0.0021 |            0.7028 | 57.5963 |                     473 |
| TIMEOUT rose AND PENDING rose |       2 |          0.0021 |            0.7028 | 57.5963 |                     473 |
| UNCORR rose AND TIMEOUT rose  |       2 |          0.0037 |            0.6101 | 49.9937 |                     704 |
| REALLOC rose AND TIMEOUT rose |       2 |          0.0038 |            0.5033 | 41.2463 |                     608 |
| UNCORR rose AND OFFLINE rose  |       2 |          0.0063 |            0.3988 | 32.6814 |                     796 |
| UNCORR rose AND PENDING rose  |       2 |          0.0063 |            0.3988 | 32.6814 |                     796 |

## Weekly replacement queue in the test period

| week_of    |   queue_drives_fleet |   true_failures_in_queue |   failures_next_30d_fleet |   precision |
|:-----------|---------------------:|-------------------------:|--------------------------:|------------:|
| 2025-10-06 |                  186 |                       61 |                       336 |       0.328 |
| 2025-10-13 |                  347 |                       65 |                       349 |       0.187 |
| 2025-10-20 |                  284 |                       61 |                       334 |       0.215 |
| 2025-10-27 |                  240 |                       62 |                       316 |       0.258 |
| 2025-11-03 |                  182 |                       61 |                       286 |       0.335 |
| 2025-11-10 |                  457 |                       47 |                       243 |       0.103 |
| 2025-11-17 |                  399 |                       44 |                       205 |       0.11  |
| 2025-11-24 |                  339 |                       37 |                       166 |       0.109 |
