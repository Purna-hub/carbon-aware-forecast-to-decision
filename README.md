# Forecast-to-decision evaluation of carbon-aware computing

Code, stored results and tests accompanying the article *Forecast-to-Decision Evaluation of Carbon-Aware Computing: A Multi-Grid Study of Carbon-Intensity Prediction and Workload Scheduling* (submitted to *Sustainable Computing: Informatics and Systems*).

The study evaluates carbon-intensity forecasts by the scheduling decisions they produce, using hourly EIA-930 data for eight US grid regions under a release-time-constrained protocol: every feature, training label and conformal residual is used only after the date on which EIA would have published it. Forecasts are scored by emissions saved relative to running jobs immediately, against an exact perfect-foresight oracle.

## Repository layout
| Path | Content |
| --- | --- |
| `src/cac.py` | Library: release-time feature builder (`Series`), exact overhead-aware scheduler and oracle, evaluation, block bootstrap, tie-corrected rank metrics, conformal quantiles |
| `src/extract.py` | Converts an EIA regional Excel file to a pickle |
| `src/run_region.py` | One region: validation fold (`val2020`, `val2021`, `val2022`) or test stage (all methods, paired bootstrap, ranking agreement, conformal bounds, sensitivity grid, forward check) |
| `src/select_primary.py` | Primary-method selection from the validation folds only |
| `src/run_annual.py` | Annual-refit sensitivity analysis |
| `src/analyze.py` | Tables, figures and headline numbers from the stored regional results |
| `tests/test_scheduler.py` | Unit tests (see below) |
| `config/protocol.json` | Machine-readable protocol: fit timestamps, label-release and residual-release rules, data vintage |
| `docs/AVAILABILITY.md` | Availability matrix for every input and its EIA basis |
| `data/` | Download instructions and SHA-256 manifest for the EIA files (data are not redistributed) |
| `results/val`, `results/test` | Per-region JSON (and per-day `.npz`) for the validation folds and the main test stage |
| `results/sens` | Sensitivity runs: `eia_dayahead`, `lag1_dayahead`, `legacy_dayahead`, `battery`, `annual`, `annual_battery` |
| `results/reference_previous_rules`, `results/reference_origin_hour` | Stored results under earlier availability rules, used only for the comparison tables |
| `results/summary` | `tables.md`, `headline.json` and summary figures |
| `archive/earlier_rounds` | Superseded earlier analysis rounds (see its README) |

## Requirements
Python 3.13 and the pinned packages in `requirements.txt` (NumPy, pandas, SciPy, scikit-learn, LightGBM, Matplotlib, openpyxl). No GPU is needed.

## Reproducing the results
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# download the eight Region_<REGION>.xlsx files into data/ (see data/README.md), then
./run_all.sh          # about 3 hours on a 2-core CPU
```
The stored results allow the final step alone, which regenerates all tables, figures and headline numbers in a few minutes:
```bash
python src/analyze.py results/test results/val results/summary results/sens \
    results/reference_previous_rules results/reference_origin_hour
```
Run the tests with `python tests/test_scheduler.py` (a few minutes).

**Data vintage.** EIA revises published values and extends the files, so a later download gives slightly different numbers. `data/MANIFEST.sha256` lists the checksums of the files used in the article (data to 24 November 2026).

## Protocol summary
Intensity and generation for an Eastern calendar day are usable from 11:00 America/New_York on the next day; actual demand with a one-hour lag; the day-ahead demand forecast from 11:00 America/New_York on the day it covers. Models are fitted at fixed timestamps (1 January of 2020 to 2023 for validation and the final models), using only labels already released at that timestamp. The primary method is chosen on three expanding validation folds. Test origins run every three hours from 2024-01-01 to 2026-10-31, with a forward check from 2026-11-03. Details: `docs/AVAILABILITY.md` and `config/protocol.json`.

## Tests
The tests cover the exact scheduler against brute force, daylight-saving-correct release times, point-in-time availability of every feature column, target-level separation of splits, label and conformal-residual release rules, the finite-sample quantile, tie-corrected rank metrics, and consistency between `config/protocol.json` and the code.

## Scope and limitations
Workloads are illustrative (no job traces or capacity constraints); emissions are average, not marginal, consumption-based intensities; the data are the revised EIA vintage. See Section 8 of the article.

## Licence and citation
MIT licence (see `LICENSE`). EIA data are public; please cite EIA-930. Citation metadata for this repository is in `CITATION.cff`.
