# Step 8: Historical data backfill

## Run instructions
From the project root, using the same environment and configuration as Step 7:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_historical_backfill.py -v
.\.venv\Scripts\python.exe -m scripts.backfill --days 7
.\.venv\Scripts\python.exe -m scripts.backfill --days 180
```

`--days` ends seven UTC calendar days before the current date, allowing for ERA5 publication delay. Alternatively use `--start YYYY-MM-DD --end YYYY-MM-DD` with both dates, inclusive. A 7-day interval has 168 hourly timestamps per source; 180 days has 4,320. These are expected row counts, not a claim of successful download. The API may return incomplete or unavailable data. A nonzero exit means review the coverage/failure files. No new key or package is required beyond Step 7.

## Data provenance and limitations
- Weather: Open-Meteo Historical Weather API (`https://open-meteo.com/en/docs/historical-weather-api`), explicit ERA5 reanalysis, approximately 25 km resolution. Includes temperature, relative humidity, total precipitation and liquid rain (preceding hour ending at timestamp), wind speed at 10 m in m/s, direction, sea-level pressure and cloud cover. Reanalysis is an estimate combining observations and models, not a local station observation. It normally arrives with a delay of about five days; it is not available contemporaneously at past forecast issue times. Initial retrospective results are not proof of live predictive performance.
- AQI, UV and pollutant concentrations: Open-Meteo Air Quality API (`https://open-meteo.com/en/docs/air-quality-api`), explicit CAMS Global archive, roughly 45 km and underlying three-hour resolution. Hourly output must not be represented as independent hourly sensor readings. Request a preceding context day for the provider's rolling AQI calculations and retain only the requested dates. The API documents explicit start/end dates and global archive availability from August 2022; availability of particular variables/dates must be verified by running the backfill. `past_days` has a separate 92-day limit. A six-month request is divided into at most 31-day batches; provider access limits/errors may still prevent some or all batches.
- AQICN NED Main Campus is collected separately in Step 7. Its station AQI and subindices must not be averaged with or misrepresented as CAMS model estimates/concentrations. Model initial forecasts as estimates of the chosen reference series. A station-specific AQI model requires permitted station history or enough newly collected data. See https://aqicn.org/data-platform/query/ for hourly historical-data requests; approval/coverage is not guaranteed. Assess overlap with station readings separately. Keep live and historical provenance distinct and plan equivalent current reference inputs before training/deployment. Add source-aware feature processing and a recent data bridge in subsequent steps; do not forward-fill a week-long gap.
- Rain probability is not a historical observation. Later derive the binary rain event from valid liquid rain in the preceding hour (project threshold 0.1 mm), then train probability forecasts. A missing rain measurement is not a dry hour. Do not use an archived provider probability as observed ground truth.
- Source attribution: Open-Meteo, Copernicus Climate Change Service/ECMWF (ERA5), and Copernicus Atmosphere Monitoring Service (CAMS). Retain attribution in reports/dashboard. Free Open-Meteo API is for non-commercial use and subject to usage conditions; see https://open-meteo.com/en/terms. AQICN terms remain applicable to Step 7 station data; keep raw data private and confirm the intended use/permissions before publication.

## Files and quality controls
- `data/raw/weather_history.csv`: separate from live `weather_raw.csv`.
- `data/raw/air_quality_history.csv`: separate from live `air_quality_raw.csv`.
- `data/raw/backfill_coverage.json`: latest run's requested date range, count of expected/saved hours, per-field coverage and batch failures.
- `data/raw/backfill_failures.jsonl`: cumulative batch failure log, created only if a failure occurs.
- One local writer at a time. Upsert by city/source/location/valid timestamp; atomically replace CSV contents while keeping other periods. If a revised row loses a required value that was available previously, keep the earlier whole row. Missing or invalid numeric values remain blank. No imputation or target shifting in Step 8; both historical and live data will use the common cleaning and feature code developed in Steps 9–10. Historical `observed_at` names the valid timestamp for compatibility with Step 7, not sensor measurement time; `ingested_at` is the actual download time.
- Offline tests use synthetic fixtures. Actual coverage and API access need to be checked on the user's machine. Do not publish the private `data/` folder. This step does not create Hopsworks groups, train models, or modify the existing live collectors.
