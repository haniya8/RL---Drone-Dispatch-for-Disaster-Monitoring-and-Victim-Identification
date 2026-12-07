| experiment | n_seeds | victim_report_rate | coverage_fraction | mean_victim_delay | duplicate_ratio | collision | drones_depleted | steps | return |
|---|---|---|---|---|---|---|---|---|---|
| depleted_100_300k | 1 | 0.645 ± 0.000 | 0.777 ± 0.000 | 2.179 ± 0.000 | 0.629 ± 0.000 | 15.940 ± 0.000 | 3.000 ± 0.000 | 53.020 ± 0.000 | 13.395 ± 0.000 |
| depleted_60_300k | 1 | 0.670 ± 0.000 | 0.810 ± 0.000 | 1.464 ± 0.000 | 0.705 ± 0.000 | 19.480 ± 0.000 | 3.000 ± 0.000 | 46.840 ± 0.000 | 9.744 ± 0.000 |
| earlyend_0.5_300k | 3 | 0.695 ± 0.027 | 0.820 ± 0.049 | 1.543 ± 0.258 | 0.630 ± 0.053 | 13.880 ± 5.295 | 2.993 ± 0.012 | 51.867 ± 8.253 | 32.165 ± 25.448 |
| earlyend_1.0_300k | 3 | 0.667 ± 0.016 | 0.740 ± 0.011 | 1.952 ± 0.616 | 0.693 ± 0.011 | 15.133 ± 1.534 | 3.000 ± 0.000 | 50.673 ± 2.616 | 16.057 ± 11.188 |

MAPPO rows: mean ± std across training seeds of per-seed test means. † baselines: mean ± std across test episodes (no training seeds).
