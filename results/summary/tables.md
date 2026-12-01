**Table 1. Normalised MAE (%) on the 2024-2026 test period (lower is better)**

| Region | Persistence | SN | Ridge | HGB | LightGBM | ExtraTrees | RF | ENS | DHGB | DENS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CAL | 21.9 | 13.9 | 12.7 | 14.8 | 14.7 | 14.2 | 14.5 | 13.0 | 13.6 | 12.4 |
| MIDA | 8.4 | 7.0 | 6.1 | 6.7 | 7.0 | 6.9 | 6.9 | 6.2 | 6.3 | 6.0 |
| MIDW | 11.3 | 10.0 | 8.8 | 10.1 | 10.2 | 9.9 | 10.0 | 9.2 | 9.3 | 8.8 |
| NE | 10.3 | 10.9 | 9.3 | 9.6 | 9.4 | 9.2 | 9.3 | 9.1 | 9.4 | 9.1 |
| NW | 16.1 | 11.0 | 10.4 | 16.5 | 17.0 | 15.0 | 15.3 | 12.7 | 15.1 | 12.1 |
| NY | 8.3 | 7.8 | 6.5 | 6.7 | 6.6 | 6.5 | 6.6 | 6.4 | 6.6 | 6.3 |
| SE | 9.0 | 6.1 | 5.9 | 6.5 | 6.8 | 6.4 | 6.4 | 6.1 | 6.2 | 5.9 |
| TEX | 25.3 | 19.9 | 20.2 | 21.3 | 21.2 | 21.3 | 21.0 | 20.5 | 20.2 | 19.8 |
| **Mean** | **13.8** | **10.8** | **10.0** | **11.5** | **11.6** | **11.2** | **11.3** | **10.4** | **10.8** | **10.1** |

**Table 2. Mean over regions: normalised RMSE (%), within-window rank agreement (Spearman rho, Kendall tau for 24 h and 48 h windows) and mix saving (%)**

| Method | nRMSE | rho24 | tau24 | rho48 | tau48 | Mix saving |
| --- | --- | --- | --- | --- | --- | --- |
| Persistence | 17.5 | 0.000 | 0.000 | 0.000 | 0.000 | 0.01 |
| SN | 14.2 | 0.595 | 0.469 | 0.557 | 0.424 | 8.95 |
| Ridge | 12.7 | 0.598 | 0.476 | 0.553 | 0.420 | 8.60 |
| HGB | 14.8 | 0.545 | 0.432 | 0.519 | 0.394 | 7.60 |
| LightGBM | 14.9 | 0.554 | 0.437 | 0.527 | 0.399 | 7.94 |
| ExtraTrees | 14.3 | 0.565 | 0.444 | 0.535 | 0.403 | 8.48 |
| RF | 14.5 | 0.563 | 0.442 | 0.532 | 0.401 | 8.52 |
| ENS | 13.2 | 0.594 | 0.475 | 0.557 | 0.425 | 8.35 |
| DHGB | 13.9 | 0.605 | 0.477 | 0.572 | 0.433 | 9.03 |
| DENS | 12.8 | 0.625 | 0.497 | 0.586 | 0.446 | 9.23 |

**Table 3. Emissions saved (%) against running immediately; workload mix, 0.25 h restart overhead, overhead-aware scheduler and oracle**

| Region | Oracle | SN | Ridge | HGB | LightGBM | ExtraTrees | RF | ENS | DHGB | DENS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CAL | 27.15 | 23.02 | 23.47 | 23.16 | 23.05 | 23.01 | 23.04 | 23.44 | 23.55 | 23.63 |
| MIDA | 6.66 | 3.16 | 3.02 | 1.91 | 2.24 | 2.07 | 2.27 | 2.55 | 3.38 | 3.29 |
| MIDW | 9.55 | 3.32 | 3.18 | 1.15 | 1.21 | 1.52 | 1.39 | 1.86 | 3.26 | 3.34 |
| NE | 10.38 | 3.16 | 4.75 | 3.57 | 3.87 | 3.81 | 3.69 | 4.50 | 4.07 | 4.75 |
| NW | 18.38 | 14.65 | 15.35 | 15.36 | 15.32 | 15.24 | 15.36 | 15.47 | 15.22 | 15.41 |
| NY | 7.04 | 2.51 | 2.96 | 2.71 | 2.98 | 2.62 | 2.63 | 2.96 | 3.10 | 3.15 |
| SE | 9.13 | 5.58 | 6.63 | 6.52 | 6.33 | 6.23 | 6.27 | 6.75 | 6.32 | 6.57 |
| TEX | 24.71 | 16.19 | 9.45 | 6.43 | 8.54 | 13.35 | 13.51 | 9.29 | 13.32 | 13.72 |
| **Mean** | **14.13** | **8.95** | **8.60** | **7.60** | **7.94** | **8.48** | **8.52** | **8.35** | **9.03** | **9.23** |

**Table 4. LightGBM (validation-selected primary) against each other method on the workload mix: mean paired gain (percentage points), regions better / worse by the 95% block-bootstrap interval, and by null-centred bootstrap p-value after Holm correction across all 80 paired tests reported in the three paired-comparison tables**

| Comparator | Mean gain (pp) | Better / worse (95% interval) | Better / worse (Holm) |
| --- | --- | --- | --- |
| SN | -1.01 | 4 / 3 | 2 / 3 |
| Ridge | -0.66 | 0 / 5 | 0 / 4 |
| HGB | +0.34 | 4 / 1 | 3 / 0 |
| ExtraTrees | -0.54 | 2 / 2 | 1 / 1 |
| RF | -0.58 | 1 / 1 | 1 / 1 |
| ENS | -0.41 | 0 / 6 | 0 / 5 |
| DHGB | -1.09 | 0 / 4 | 0 / 4 |
| DENS | -1.29 | 0 / 6 | 0 / 5 |

**Table 5. LightGBM minus SN, workload mix (pp, 95% moving-block bootstrap interval, 7-day blocks, global-Holm p-value)**

| Region | Gain | 95% interval | Holm p |
| --- | --- | --- | --- |
| CAL | +0.03 | [-0.30, +0.35] | 1.000 |
| MIDA | -0.92 | [-1.35, -0.51] | 0.020 |
| MIDW | -2.12 | [-2.90, -1.39] | 0.020 |
| NE | +0.71 | [+0.24, +1.14] | 0.095 |
| NW | +0.67 | [+0.46, +0.88] | 0.020 |
| NY | +0.47 | [+0.14, +0.80] | 0.231 |
| SE | +0.75 | [+0.47, +1.03] | 0.020 |
| TEX | -7.65 | [-8.77, -6.62] | 0.020 |

**Table 5b. Seasonal-residual forecasters minus SN, workload mix: per-region gain (pp), 95% interval and global-Holm p-value**

| Method | Region | Gain | 95% interval | Holm p |
| --- | --- | --- | --- | --- |
| DHGB | CAL | +0.53 | [+0.28, +0.77] | 0.020 |
| DHGB | MIDA | +0.22 | [+0.00, +0.42] | 1.000 |
| DHGB | MIDW | -0.06 | [-0.41, +0.28] | 1.000 |
| DHGB | NE | +0.91 | [+0.50, +1.29] | 0.020 |
| DHGB | NW | +0.57 | [+0.38, +0.77] | 0.020 |
| DHGB | NY | +0.59 | [+0.31, +0.87] | 0.020 |
| DHGB | SE | +0.74 | [+0.56, +0.93] | 0.020 |
| DHGB | TEX | -2.87 | [-3.70, -2.11] | 0.020 |
| DENS | CAL | +0.61 | [+0.38, +0.84] | 0.020 |
| DENS | MIDA | +0.13 | [-0.10, +0.34] | 1.000 |
| DENS | MIDW | +0.02 | [-0.32, +0.36] | 1.000 |
| DENS | NE | +1.59 | [+1.25, +1.90] | 0.020 |
| DENS | NW | +0.76 | [+0.57, +0.97] | 0.020 |
| DENS | NY | +0.64 | [+0.38, +0.91] | 0.020 |
| DENS | SE | +0.99 | [+0.79, +1.20] | 0.020 |
| DENS | TEX | -2.47 | [-3.18, -1.79] | 0.020 |

**Table 6. By job class, mean over regions: saving (%), mean wait (h) and interruptions per job**

| Class | Oracle | SN | LightGBM | Wait SN | Wait LightGBM | Wait oracle | Intr SN | Intr LightGBM | Intr oracle |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ETL (1 h, 12 h window) | 11.34 | 8.01 | 6.95 | 5.3 | 5.1 | 5.3 | 0.00 | 0.00 | 0.00 |
| Batch (4 h, 24 h) | 13.67 | 10.07 | 8.36 | 10.0 | 9.7 | 10.0 | 0.00 | 0.00 | 0.00 |
| Training (8 h, 48 h, resumable) | 14.70 | 8.51 | 7.86 | 18.7 | 20.7 | 21.7 | 0.39 | 0.05 | 0.17 |

**Table 7. 90% upper bounds around the LightGBM forecast, test period: marginal coverage (mean, range over regions), coverage of the whole 48 h trajectory, mean half-width (lbs/kWh) and mix saving when scheduling on the upper bound (point forecast: 7.94%)**

| Calibration | Coverage % (mean) | Range over regions | Trajectory coverage % | Half-width | Saving when scheduling on bound (%) |
| --- | --- | --- | --- | --- | --- |
| Static | 80.8 | 72.3 to 85.4 | 29.1 | 0.124 | 7.80 |
| Rolling | 88.8 | 86.6 to 89.6 | 44.4 | 0.151 | 7.77 |
| Adaptive | 90.0 | 89.9 to 90.0 | 47.3 | 0.168 | 7.39 |
| Quantile GB (q=0.9) | 89.1 | 86.0 to 94.2 | 53.6 |  | 8.75 |

**Table 8. Training job (8 h, 48 h window, resumable), saving (%) vs restart overhead (h-equivalent), mean over regions**

| Overhead | SN | Ridge | HGB | LightGBM | ExtraTrees | RF | ENS | DHGB | DENS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 9.97 | 9.67 | 8.30 | 8.62 | 9.16 | 9.19 | 9.29 | 9.79 | 10.12 |
| 0.1 | 9.07 | 8.65 | 7.66 | 8.02 | 8.50 | 8.55 | 8.37 | 9.14 | 9.35 |
| 0.25 | 8.51 | 8.14 | 7.50 | 7.86 | 8.32 | 8.38 | 8.06 | 8.87 | 8.99 |
| 0.5 | 8.47 | 8.07 | 7.48 | 7.83 | 8.31 | 8.36 | 8.03 | 8.84 | 8.94 |
| 1.0 | 8.61 | 8.08 | 7.49 | 7.83 | 8.31 | 8.36 | 8.03 | 8.84 | 8.94 |

**Table 9. Duration-by-window grid (L hours, window W hours, contiguous or resumable), saving (%), mean over regions**

| Setting | Oracle | SN | LightGBM | DENS |
| --- | --- | --- | --- | --- |
| L1 W6 contig | 6.36 | 4.32 | 4.04 | 4.56 |
| L2 W6 contig | 4.98 | 3.48 | 3.35 | 3.70 |
| L2 W6 susp | 4.98 | 3.48 | 3.35 | 3.70 |
| L4 W6 contig | 2.33 | 1.71 | 1.66 | 1.81 |
| L4 W6 susp | 2.33 | 1.70 | 1.66 | 1.81 |
| L1 W12 contig | 11.34 | 8.01 | 6.95 | 8.14 |
| L2 W12 contig | 10.22 | 7.39 | 6.56 | 7.54 |
| L2 W12 susp | 10.22 | 7.39 | 6.56 | 7.54 |
| L4 W12 contig | 7.96 | 5.98 | 5.44 | 6.10 |
| L4 W12 susp | 7.97 | 5.95 | 5.45 | 6.10 |
| L8 W12 contig | 3.47 | 2.71 | 2.42 | 2.70 |
| L8 W12 susp | 3.58 | 2.67 | 2.46 | 2.72 |
| L1 W24 contig | 15.83 | 10.54 | 8.83 | 10.71 |
| L2 W24 contig | 15.12 | 10.46 | 8.77 | 10.55 |
| L2 W24 susp | 15.12 | 10.46 | 8.77 | 10.55 |
| L4 W24 contig | 13.67 | 10.07 | 8.36 | 9.98 |
| L4 W24 susp | 13.69 | 10.06 | 8.36 | 9.98 |
| L8 W24 contig | 10.33 | 8.02 | 6.66 | 7.78 |
| L8 W24 susp | 10.72 | 8.27 | 6.84 | 8.01 |
| L12 W24 contig | 6.53 | 4.94 | 4.20 | 4.79 |
| L12 W24 susp | 7.47 | 5.54 | 4.79 | 5.41 |
| L1 W48 contig | 19.46 | 10.51 | 9.59 | 11.39 |
| L2 W48 contig | 18.81 | 10.44 | 9.52 | 11.24 |
| L2 W48 susp | 18.81 | 10.45 | 9.52 | 11.24 |
| L4 W48 contig | 17.46 | 10.07 | 9.13 | 10.69 |
| L4 W48 susp | 17.47 | 10.06 | 9.12 | 10.69 |
| L8 W48 contig | 14.40 | 8.66 | 7.83 | 8.95 |
| L8 W48 susp | 14.70 | 8.51 | 7.86 | 8.99 |
| L12 W48 contig | 10.82 | 6.05 | 5.74 | 6.29 |
| L12 W48 susp | 12.50 | 7.84 | 6.65 | 7.76 |

**Table 10. Training job with a cap on interruptions: saving (%) and interruptions per job, mean over regions**

| Max interruptions | Oracle | SN | LightGBM | Intr oracle | Intr SN | Intr LightGBM |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 14.40 | 8.66 | 7.83 | 0.00 | 0.00 | 0.00 |
| 1 | 14.70 | 8.51 | 7.86 | 0.17 | 0.38 | 0.05 |
| 2 | 14.70 | 8.51 | 7.86 | 0.17 | 0.39 | 0.05 |
| 4 | 14.70 | 8.51 | 7.86 | 0.17 | 0.39 | 0.05 |

**Table 11. Expanding-window validation (models trained on targets before each fold year): mean mix saving (%) per fold, mean over folds, and mean nMAE (%); the primary method is the best non-baseline method on the mean saving**

| Method | Saving 2020 | Saving 2021 | Saving 2022 | Mean saving | Mean nMAE |
| --- | --- | --- | --- | --- | --- |
| SN | 7.43 | 5.86 | 5.73 | 6.34 | 9.28 |
| Ridge | 8.56 | 7.02 | 6.74 | 7.44 | 8.29 |
| HGB | 8.70 | 7.34 | 7.11 | 7.72 | 8.49 |
| LightGBM | 8.81 | 7.34 | 7.21 | 7.79 | 8.49 |
| ExtraTrees | 8.67 | 7.25 | 6.97 | 7.63 | 8.33 |
| RF | 8.66 | 7.19 | 6.95 | 7.60 | 8.29 |
| ENS | 8.83 | 7.34 | 7.03 | 7.73 | 8.15 |
| DHGB | 8.72 | 7.32 | 7.02 | 7.69 | 8.27 |
| DENS | 8.79 | 7.31 | 6.98 | 7.69 | 8.03 |
| Oracle | 12.09 | 10.75 | 10.91 | 11.25 |  |

**Table 12. Association with workload-mix saving across the nine methods, computed within each region and averaged over regions (Pearson, Spearman), and for differences from SN pooled over regions; 95% intervals from a 7-day moving-block bootstrap over days (1,000 resamples). Methods are closely related and regions are correlated, so these are descriptive**

| Predictor of saving | Within-region Pearson | Within-region Spearman | Difference from SN, pooled |
| --- | --- | --- | --- |
| Spearman rho, 24 h window | +0.92 [+0.88, +0.93] | +0.83 [+0.79, +0.89] | +0.85 [+0.81, +0.88] |
| Spearman rho, 48 h window | +0.92 [+0.89, +0.94] | +0.82 [+0.79, +0.89] | +0.87 [+0.84, +0.90] |
| nMAE | -0.48 [-0.54, -0.39] | -0.51 [-0.61, -0.40] | -0.14 [-0.28, -0.01] |

**Table 17. Workload-mix saving (%) by test year, mean over regions (models frozen at the end of 2022); the last column is LightGBM minus SN in percentage points**

| Year | Oracle | SN | Ridge | LightGBM | DHGB | DENS | LightGBM minus SN |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2024 | 12.40 | 7.02 | 7.24 | 7.26 | 7.51 | 7.55 | +0.23 |
| 2025 | 13.67 | 8.49 | 8.03 | 7.37 | 8.41 | 8.69 | -1.12 |
| 2026 | 17.37 | 12.41 | 11.48 | 10.03 | 12.19 | 12.51 | -2.38 |

**Table 13. Sensitivity to the information-availability rule: mean workload-mix saving (%) over regions and primary-method nMAE (%). Oracle uses realised intensities and is unaffected**

| Information rule | Oracle | SN | Ridge | HGB | LightGBM | ExtraTrees | RF | ENS | DHGB | DENS | nMAE LightGBM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Main: EIA release times (point in time) | 14.13 | 8.95 | 8.60 | 7.60 | 7.94 | 8.48 | 8.52 | 8.35 | 9.03 | 9.23 | 11.6 |
| EIA CI/generation release; day-ahead forecast supplied the day before | 14.13 | 8.95 | 8.77 | 7.69 | 8.15 | 8.75 | 8.53 | 8.39 | 9.39 | 9.46 | 11.5 |
| CI/generation through previous hour; day-ahead forecast supplied the day before | 14.13 | 9.10 | 9.11 | 8.78 | 9.17 | 9.16 | 9.20 | 9.31 | 10.01 | 10.02 | 9.9 |
| Previous label and residual rules (reference) | 14.13 | 8.95 | 8.60 | 7.51 | 7.96 | 8.60 | 8.59 | 8.28 | 9.12 | 9.31 | 11.7 |
| Earlier rule (information at the origin hour; day-ahead forecast supplied the day before) | 14.13 | 9.02 | 8.96 | 9.26 | 9.39 | 9.30 | 9.25 | 9.49 | 10.08 | 10.05 | 9.8 |

**Table 14. LightGBM minus SN under each information rule: mean gain (pp) and regions better / worse by the 95% block-bootstrap interval**

| Information rule | Mean gain (pp) | Better / worse |
| --- | --- | --- |
| Main: EIA release times (point in time) | -1.01 | 4 / 3 |
| EIA CI/generation release; day-ahead forecast supplied the day before | -0.80 | 4 / 3 |
| CI/generation through previous hour; day-ahead forecast supplied the day before | +0.07 | 4 / 3 |
| Previous label and residual rules (reference) | -0.99 | 4 / 3 |
| Earlier rule (information at the origin hour; day-ahead forecast supplied the day before) | +0.37 | 5 / 3 |

**Table 16. Annual-refit sensitivity: workload-mix saving (%) with models frozen at the end of 2022 / refit each January on all earlier targets (same features, models and availability rules)**

| Region | SN | Ridge | HGB | LightGBM | ENS | DHGB | DENS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CAL | 23.02 / 23.02 | 23.47 / 23.51 | 23.16 / 23.51 | 23.05 / 23.55 | 23.44 / 23.63 | 23.55 / 23.74 | 23.63 / 23.67 |
| MIDA | 3.16 / 3.16 | 3.02 / 3.37 | 1.91 / 3.52 | 2.24 / 3.70 | 2.55 / 3.51 | 3.38 / 3.83 | 3.29 / 3.71 |
| MIDW | 3.32 / 3.32 | 3.18 / 3.42 | 1.15 / 3.29 | 1.21 / 3.40 | 1.86 / 3.49 | 3.26 / 3.95 | 3.34 / 3.86 |
| NE | 3.16 / 3.16 | 4.75 / 4.81 | 3.57 / 4.77 | 3.87 / 5.00 | 4.50 / 5.11 | 4.07 / 4.67 | 4.75 / 4.95 |
| NW | 14.65 / 14.65 | 15.35 / 15.36 | 15.36 / 15.44 | 15.32 / 15.55 | 15.47 / 15.44 | 15.22 / 15.42 | 15.41 / 15.43 |
| NY | 2.51 / 2.51 | 2.96 / 3.11 | 2.71 / 3.55 | 2.98 / 3.82 | 2.96 / 3.44 | 3.10 / 3.56 | 3.15 / 3.49 |
| SE | 5.58 / 5.58 | 6.63 / 6.67 | 6.52 / 6.90 | 6.33 / 6.98 | 6.75 / 6.89 | 6.32 / 6.77 | 6.57 / 6.82 |
| TEX | 16.19 / 16.19 | 9.45 / 15.72 | 6.43 / 16.97 | 8.54 / 17.10 | 9.29 / 17.11 | 13.32 / 17.57 | 13.72 / 17.47 |
| **Mean** | **8.95 / 8.95** | **8.60 / 9.50** | **7.60 / 9.74** | **7.94 / 9.89** | **8.35 / 9.83** | **9.03 / 9.94** | **9.23 / 9.92** |

**Table 15. Battery-storage sensitivity under annual refit: saving (%) without / with the battery generation share as an additional predictor (regions that report battery storage). Battery data exist only from 2025, so the predictor can act only in the 2026 refit**

| Region | SN | Ridge | LightGBM | DHGB | DENS |
| --- | --- | --- | --- | --- | --- |
| CAL | 23.02 / 23.02 | 23.51 / 23.51 | 23.55 / 23.58 | 23.74 / 23.73 | 23.67 / 23.67 |
| MIDW | 3.32 / 3.32 | 3.42 / 3.42 | 3.40 / 4.00 | 3.95 / 4.17 | 3.86 / 4.04 |
| NE | 3.16 / 3.16 | 4.81 / 4.81 | 5.00 / 4.87 | 4.67 / 4.60 | 4.95 / 4.93 |
| NW | 14.65 / 14.65 | 15.36 / 15.37 | 15.55 / 15.56 | 15.42 / 15.40 | 15.43 / 15.41 |
| SE | 5.58 / 5.58 | 6.67 / 6.67 | 6.98 / 6.95 | 6.77 / 6.77 | 6.82 / 6.84 |
| TEX | 16.19 / 16.19 | 15.72 / 15.72 | 17.10 / 17.17 | 17.57 / 17.64 | 17.47 / 17.59 |

**Table 18. Previous versus final label and residual rules (same models, same data; only training-label release cut-offs and conformal residual availability changed): mean workload-mix saving (%) over regions**

| Method | Previous | Final | Change (pp) |
| --- | --- | --- | --- |
| Oracle | 14.13 | 14.13 | +0.00 |
| SN | 8.95 | 8.95 | +0.00 |
| Ridge | 8.60 | 8.60 | +0.00 |
| HGB | 7.51 | 7.60 | +0.10 |
| LightGBM | 7.96 | 7.94 | -0.02 |
| ExtraTrees | 8.60 | 8.48 | -0.12 |
| RF | 8.59 | 8.52 | -0.07 |
| ENS | 8.28 | 8.35 | +0.07 |
| DHGB | 9.12 | 9.03 | -0.09 |
| DENS | 9.31 | 9.23 | -0.07 |

**Table 19. Conformal upper bounds, previous versus final label and residual rules: marginal coverage (%), whole-trajectory coverage (%) and workload-mix saving (%) when scheduling on the upper bound**

| Method | Marginal previous | Marginal final | Trajectory previous | Trajectory final | Saving previous | Saving final |
| --- | --- | --- | --- | --- | --- | --- |
| Static | 80.6 | 80.8 | 28.4 | 29.1 | 7.85 | 7.80 |
| Rolling | 88.7 | 88.8 | 43.5 | 44.4 | 7.81 | 7.77 |
| Adaptive | 90.0 | 90.0 | 45.2 | 47.3 | 7.45 | 7.39 |

**Table 20. Annual-refit sensitivity, previous versus final label and residual rules: mean workload-mix saving (%)**

| Method | Previous | Final |
| --- | --- | --- |
| SN | 8.95 | 8.95 |
| Ridge | 9.50 | 9.50 |
| LightGBM | 9.85 | 9.89 |
| DHGB | 9.92 | 9.94 |
| DENS | 9.93 | 9.92 |
