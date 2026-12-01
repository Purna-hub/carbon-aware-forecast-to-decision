#!/usr/bin/env bash
# Reproduce all results (about 3 hours on a 2-core CPU, no GPU). Requires data/Region_<REGION>.xlsx (see data/README.md).
set -euo pipefail
cd "$(dirname "$0")"
REGS="CAL TEX MIDA MIDW NW SE NY NE"
mkdir -p results/{val,test,summary} results/sens/{eia_dayahead,lag1_dayahead,battery,legacy_dayahead,annual,annual_battery}
sha256sum -c data/MANIFEST.sha256 --ignore-missing || echo "WARNING: data differ from the files behind the paper"
for R in $REGS; do python src/extract.py data/Region_$R.xlsx data/$R.pkl; done
python tests/test_scheduler.py
# 1. expanding-window validation folds (method selection only)
for Y in 2020 2021 2022; do for R in $REGS; do python src/run_region.py $R data/$R.pkl results/val/val_${R}_$Y.json val$Y; done; done
python src/select_primary.py results/val > results/val/select.log
PRIMARY=$(python -c "import json;print(json.load(open('results/val/primary.json'))['primary'])")
# 2. main test stage: EIA release-time availability (point in time)
for R in $REGS; do python src/run_region.py $R data/$R.pkl results/test/test_$R.json test --primary $PRIMARY; done
# 3. sensitivity runs
for R in $REGS; do python src/run_region.py $R data/$R.pkl results/sens/eia_dayahead/test_$R.json test --primary $PRIMARY --df dayahead --light; done
for R in $REGS; do python src/run_region.py $R data/$R.pkl results/sens/lag1_dayahead/test_$R.json test --primary $PRIMARY --ci lag1 --df dayahead --light; done
for R in CAL TEX MIDW NW SE NE; do python src/run_region.py $R data/$R.pkl results/sens/battery/test_$R.json test --primary $PRIMARY --bat --light; done
python src/run_region.py CAL data/CAL.pkl results/sens/legacy_dayahead/test_CAL.json test --primary $PRIMARY --ci legacy --df dayahead --light
for R in $REGS; do python src/run_annual.py $R data/$R.pkl results/sens/annual/annual_$R.json --primary $PRIMARY; done
for R in CAL TEX MIDW NW SE NE; do python src/run_annual.py $R data/$R.pkl results/sens/annual_battery/annual_$R.json --primary $PRIMARY --bat; done
# 4. tables, figures and headline numbers (the two reference directories hold stored results under earlier availability rules, used for the comparison tables)
python src/analyze.py results/test results/val results/summary results/sens results/reference_previous_rules results/reference_origin_hour
