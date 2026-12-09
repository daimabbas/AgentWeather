# Step 10 — EDA and feature engineering

## Inputs and outputs
Run Step 9 first. EDA reads `data/processed/historical_clean.csv` and `live_clean.csv`, never altering either. Run `python -m scripts.run_eda` and `python -m scripts.build_features`. The notebook `notebooks/eda.ipynb` can regenerate and inspect the EDA in VS Code. Clear notebook outputs before committing; source terms restrict redistributing station data. Generated data and plots remain under the ignored `/data/` directory.

- `data/processed/eda/`: summary JSON/CSV, correlation CSV, eight hourly/monthly pattern CSVs, ten PNG plots (eight individual outputs or rain event proxy plus missingness and correlation).
- `data/processed/historical_features.csv` and `live_features.csv`: same schema, separate sources, closed hourly rows, original unfilled raw target-source columns, metadata, model input columns, and a completeness diagnostic.
- `feature_manifest.json`: ordered whitelist of input columns, label-source columns, timezone, lags, windows and rain-event definition. Never train from every CSV column indiscriminately.
- `feature_report.json`: coverage, incomplete live hours, warnings and missing counts per input.

## Analysis and method
EDA uses raw valid values, not forward-filled inputs. It includes descriptive statistics, distributions, time series, local hourly/monthly summaries, missingness, IQR flags (where meaningful) and Pearson correlations. Wind direction has circular mean and resultant length rather than an arithmetic average; correlation uses direction sine/cosine. Rain event = hourly precipitation at least 0.1 mm. The fraction of rain events is descriptive, not a forecast probability. Zero-inflated or constant distributions can have undefined IQR outlier flags; flags do not remove data. Six months is not enough to describe full annual climatology. Historical/live comparisons are descriptive only and do not validate source agreement.

Feature engineering uses local calendar features plus cyclic encodings, current inputs, lags 1/3/6/12/24/48 hours, trailing rolling means 3/6/24 hours, rainfall rolling sums and changes over 1 and 24 hours. Direction is encoded as sine/cosine before temporal features. A 24-hour change is divided by 24 to give average change per hour. Missing and imputation flags are included. No backward filling, future target use, cross-source pooling or scaling on the full dataset. The longest lag leaves the first 48 rows incomplete; any later model-specific imputer/scaler must be fitted only on training data. Source metadata is retained for auditing, not used as a numeric feature. Rain probability is not an observed input; train against the future binary rain event in Step 12/13. Raw targets remain unchanged and are not model inputs.

## Limitations and checks
The confirmed local Step 9 log has 4,320 archive hours and two live hours (one partial), with live UV absent. With complete historical inputs this step should produce 4,272 fully populated historical vectors; actual output must be checked locally. A live feature file is NOT proof of inference readiness. The current archive source pair (ERA5/CAMS) differs from OpenWeather/AQICN and archive analyses are retrospective. Validate overlapping estimates versus station readings, acquire timely compatible context/UV, and test source shift before serving full forecasts. Partial live hours are intentionally excluded. The notebook and code are tested with synthetic examples, not actual local data. No trained model or Hopsworks writes occur here; Step 11 handles cloud storage, Step 12 builds targets and chronological splits.

## Attribution
Historical weather/air quality: Open-Meteo (ERA5 / CAMS Global). Live weather: OpenWeather. Live AQI: AQICN/WAQI and originating agencies recorded by Step 7. Preserve attribution and follow provider terms; do not publish restricted raw or derived station records or notebook outputs.
