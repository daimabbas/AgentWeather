# AgentWeather

An experimental serverless weather and air-quality forecasting system for Karachi, Pakistan. It predicts eight values across six metric groups for each of the next 24 hours. Forecasts and alerts are research/educational outputs, not official warnings.

<!-- AGENTWEATHER_DASHBOARD_BEGIN -->
Public dashboard: add the verified deployed URL using `python -m scripts.finalize_project --dashboard-url https://YOUR-APP.streamlit.app`.
<!-- AGENTWEATHER_DASHBOARD_END -->

## Architecture

OpenWeather and AQICN live ingestion; ERA5 and CAMS Global archives via Open-Meteo → UTC cleaning, EDA and causal feature engineering → Hopsworks Feature Store → SARIMAX, Random Forest, LSTM and previous-day baseline → evaluation and versioned Model Registry → LangGraph Forecast, Alert, Report and Drift agents → Forecast Ledger, alerts, reports, decision/call/failure/drift logs → read-only Streamlit dashboard. GitHub Actions performs hourly collection and daily/drift-requested training.

## Local setup

Install Git and Python 3.11. From the repository root on Windows:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-ci.txt
.\.venv\Scripts\python.exe -m pip install -r dashboard/requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Copy `.env.example` to `.env` and populate your own private keys and verified settings. Required settings: `CITY`, `LATITUDE`, `LONGITUDE`, `CITY_TIMEZONE`, `OPENWEATHER_API_KEY`, `AQICN_TOKEN`, `AQICN_STATION_ID`, `HOPSWORKS_PROJECT`, `HOPSWORKS_API_KEY`, `GROQ_API_KEY`, `GROQ_MODEL`. Optional `HOPSWORKS_HOST` must be the verified hostname, or omit it. Keep all secrets private and rotate exposed keys. Never commit `.env`, raw/processed `data/`, `.venv/`, `artifacts/`, or `.streamlit/secrets.toml`.

Use the virtual environment Python for the commands below (`.\.venv\Scripts\python.exe` on Windows; `python` in an activated environment).

## Pipeline commands (in order)

```text
python -m scripts.check_connections
python -m scripts.ingest
python -m scripts.backfill --days 180
python -m scripts.clean_data
python -m scripts.run_eda
python -m scripts.build_features
python -m scripts.sync_feature_store --dry-run
python -m scripts.sync_feature_store
python -m scripts.prepare_training
python -m scripts.train
python -m scripts.evaluate_models
python -m scripts.run_forecast
python -m scripts.run_hourly
```

Stop on any failure. Forecast and agent commands have bounded cloud-write checks; a timed-out materialization job may still be running on the server. Inspect the Hopsworks Jobs tab before retrying. Do not delete feature groups or disable TLS as a workaround.

## GitHub automation

Run `python -m scripts.lock_ci_dependencies` from the working local environment to pin direct dependencies. Linux CI must independently pass installation and tests. In repository Settings → Secrets and variables → Actions, create four secrets: `OPENWEATHER_API_KEY`, `AQICN_TOKEN`, `HOPSWORKS_API_KEY`, `GROQ_API_KEY`. Repository variables: `HOPSWORKS_PROJECT`, `AQICN_STATION_ID`, `GROQ_MODEL`, and verified `HOPSWORKS_HOST` if explicitly configured. Default location is Karachi. The workflows use the temporary GitHub token with appropriate permissions for drift dispatch and team issues.

Manually run the CI, hourly and training workflows first. Only after successful real cloud execution set `AGENTWEATHER_AUTOMATION_ENABLED=1` in Actions variables. Schedules: hourly at minute 17 UTC and daily 00:40 UTC (05:40 Pakistan time). Drift dispatch uses the training workflow. Schedules are best effort; quotas and queued jobs can delay runs.

## Dashboard

```text
python -m streamlit run dashboard/app.py
```

For Community Cloud, choose this repository, its default branch, `dashboard/app.py`, and Python 3.11. Set Streamlit secrets for `CITY`, `LATITUDE`, `LONGITUDE`, `CITY_TIMEZONE`, `HOPSWORKS_PROJECT`, `HOPSWORKS_API_KEY` and the working `HOPSWORKS_HOST` if needed. Use a dedicated least-privilege credential. The dashboard has no need for the three collection/LLM keys. Test the public URL signed out. If forecasts are incomplete, stale or unavailable, do not claim current forecasts. See `reports/step19_notes.md`.

## Verification and report

```text
python -m unittest discover -s tests -v
python -m scripts.finalize_project --cloud --dashboard-url https://YOUR-APP.streamlit.app
```

Replace the example URL with the actual deployed app URL. The second command reads local aggregate evidence and optional cloud logs, writes `reports/final_report.md`, and updates the dashboard link above. Its cloud read has a 180-second limit. Review the report and complete the manual verification checklist with real workflow links/results before submission. Offline tests do not prove cloud connectivity or deployment. The final submission is the actual GitHub repository URL only.

## Sources and limitations

- [OpenWeather](https://openweathermap.org/api) and [AQICN](https://aqicn.org/api/) (NED Main Campus station; preserve provider and originating agency attribution).
- [Open-Meteo historical weather](https://open-meteo.com/en/docs/historical-weather-api), [air quality](https://open-meteo.com/en/docs/air-quality-api): ERA5/CAMS modeled historical estimates and recent context. They are not local station truth. Validate source transfer and comply with provider terms before public publication.
- [Hopsworks](https://docs.hopsworks.ai/), [LangGraph](https://docs.langchain.com/oss/python/langgraph/graph-api), [GitHub Actions](https://docs.github.com/actions), [SHAP](https://shap.readthedocs.io/).
- Experimental rain probabilities are learned from rain events, not observed probabilities. Drift requires matured forecast labels and sufficient samples; live proxy errors and source shift must be interpreted cautiously. Hazard rules are demonstration thresholds. Do not redistribute restricted raw station data or private LLM logs. See `reports/` for each implementation stage and final evidence report.
