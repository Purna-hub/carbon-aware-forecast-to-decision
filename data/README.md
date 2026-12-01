# Data

Source: U.S. Energy Information Administration, Hourly Electric Grid Monitor (EIA-930), https://www.eia.gov/electricity/gridmonitor

## How to obtain the files
1. On the Grid Monitor page open "Download data" and choose the regional files (full history, Excel) for CAL, TEX, MIDA, MIDW, NW, SE, NY and NE.
2. Save them here as `Region_<REGION>.xlsx` (sheet "Published Hourly Data").
3. Verify the download: `sha256sum -c MANIFEST.sha256`. EIA revises published values and extends the files, so a different download date gives different checksums and slightly different numbers. The checksums here are for the files downloaded in November 2026 (data to 24 November 2026), which are the files behind every number in the paper. The Excel files are not redistributed.
4. `python src/extract.py data/Region_CAL.xlsx data/CAL.pkl` (done for all regions by `run_all.sh`).

## Columns used
UTC time (EIA stamps the end of the hour: the value at t covers the hour ending at t), Demand, Demand forecast, Net generation, Total interchange, net generation by fuel (coal, gas, nuclear, oil, hydro, solar, wind; battery and pumped storage are read for the battery sensitivity), CO2 Emissions Intensity for Consumed Electricity (lbs CO2/kWh; the study target) and for Generated Electricity.

Missing intensity in the study window: 48 to 103 hours per region (about 0.1%). The files hold the revised vintage; first-release values are not archived (see docs/AVAILABILITY.md).
