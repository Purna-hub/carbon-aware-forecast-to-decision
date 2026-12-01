# Release-time information availability

Causal preprocessing (no look-ahead in the arithmetic) is not the same as operational availability (the value had been published when the forecast was issued). Earlier analysis rounds satisfied the first requirement and not the second. The protocol used here defines a release time for every input.

Timestamps are EIA-930 "UTC time at end of hour". ET is America/New_York with daylight-saving time; all dates and the 11:00 release use real tz rules (`Series.et_release` in `src/cac.py`).

| Input | Rule (`--ci eia --df eia`, main analysis) | EIA basis |
| --- | --- | --- |
| Carbon intensity of consumed electricity (all lags, rolling mean and sd) | Hour u usable from 11:00 ET on the day after the ET calendar day containing u | Generation by source for yesterday typically available by 11:00 ET today; intensity is computed from generation and interchange |
| Generation shares (and battery share in the `--bat` run) | Same | Same |
| Actual demand | Through the hour before the origin | About one hour reporting delay |
| Day-ahead demand forecast, target hour T | Usable from 11:00 ET on the ET day containing T | Day-ahead forecast for each hour of today typically available by 11:00 ET today |
| Previous-day forecast / demand at the same hour | Same rule as the series they come from (newest same-hour value that satisfies it) | |
| Calendar fields of the target hour | Known in advance | |
| Persistence, seasonal naive | Newest usable hour; same hour of day on the newest usable day | Same rule as intensity |
| Targets, oracle | Realised intensity, never a feature | |

Consequences (CAL test origins; other regions are similar): the newest usable intensity is 10 to 35 hours old (mean 22), and the day-ahead demand forecast reaches on average 4 hours beyond the origin and not at all for 41% of origins.

Why Eastern dates: for balancing authorities in the Central and Pacific zones an Eastern-date rule releases the latest local hours later than a local-day rule would, so it is conservative.

## Training labels, model fitting and conformal residuals
The same release rule is applied to outcomes, not only to features. Machine-readable form: `config/protocol.json` (generated from `cac.PROTOCOL`, checked by `test_protocol_config_matches_code`).

| Item | Rule |
| --- | --- |
| Fit timestamp | `FIT_TIMES` in `src/cac.py`: 00:00 UTC on 1 January of 2020, 2021, 2022 (validation folds), 2023 (final models), 2024, 2025, 2026 (annual refits) |
| Training origins | Targets of all 48 horizons end before the fit date **and** each label's release time is at or before the fit timestamp (`Series.origins(..., labels_released_by=FIT_TIMES[...])`); the last day or two of targets before each fit are therefore excluded |
| Calibration origins | 2023 origins whose 48 labels were released by 2024-01-01 00:00 UTC (the first test origin) |
| First evaluation origin | At or after the fit timestamp (validation folds and annual refits start on the fit date; test origins start on 2024-01-01 after the 2023-01-01 fit) |
| Rolling and adaptive conformal residuals | Residual of origin p at horizon h is usable at test origin i only if release(target hour p+h) is no later than origin i (`Series.residual_origin_index`); the adaptive update processes every residual released since the previous test origin, in order |
| Conformal quantile | Order statistic: the ceil((n+1)(1-alpha))-th smallest of n finite residuals, capped at the largest, no interpolation (`order_stat`, `order_stat_rows`). It is a calibration device; no coverage guarantee is claimed under temporal dependence and drift |
| Data vintage | Revised EIA vintage downloaded November 2026. Labels are treated as released by the schedule above; revisions and late corrections are not modelled |

## Other rules (sensitivity only)
| Flag | Meaning |
| --- | --- |
| `--df dayahead` | Forecast for UTC day D usable from 16:00 UTC on D-1 (the "strict" day-ahead rule; assumes the balancing authority shares it the day before) |
| `--df relaxed` | Always available (earlier analysis rounds) |
| `--ci lag1` | Intensity and shares through the previous hour (an operator with its own metering) |
| `--ci legacy` | Origin-hour rule of earlier analysis rounds. Not operationally valid; kept so that those features are reproduced exactly (`tests/test_scheduler.py::test_legacy_mode_reproduces_v4_features`) |

## What is not controlled
EIA revises history. The files used are the revised vintage and first-release values are not archived, so the rules control publication delay but not revision. Publication times of individual balancing authorities can differ from EIA's typical schedule.

## Tests (`tests/test_scheduler.py`)
Release times around the March and November transitions; random overwrite of every observation after each input's cutoff must leave the whole feature vector and the seasonal-naive forecast unchanged for every availability mode; changing the newest usable observation must change the features; day-ahead forecast values are masked at every horizon where unreleased; target-level separation of training, calibration and test origins; every training and calibration label released by the fit timestamp and first evaluation origin not before it; unreleased residuals cannot change static, rolling or adaptive conformal quantiles (and released ones can); order-statistic quantiles; protocol.json matches the code; tie-corrected rank metrics against SciPy; DP scheduler against brute force; legacy mode against the earlier origin-hour feature builder.
