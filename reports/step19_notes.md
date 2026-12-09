# Step 19 — Public Streamlit dashboard

## Running locally
From the repository root, with the previous steps and the private `.env` configured:

```powershell
.\.venv\Scripts\python.exe -m pip install streamlit plotly
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

## Community Cloud deployment
Push the code (not `.env`, `.streamlit/secrets.toml`, raw data, or artifacts) to GitHub. Open https://share.streamlit.io/ and choose Create app. Select your repository, `main`, and `dashboard/app.py`. In Advanced settings choose Python 3.11 and supply TOML secrets. Example template (replace values privately):

```toml
CITY = "Karachi"
LATITUDE = "24.8607"
LONGITUDE = "67.0011"
CITY_TIMEZONE = "Asia/Karachi"
HOPSWORKS_PROJECT = "daim_agentweather"
HOPSWORKS_API_KEY = "REPLACE_WITH_NEW_PRIVATE_KEY"
# HOPSWORKS_HOST = "YOUR_VERIFIED_HOSTNAME"
```

Use a dedicated dashboard credential with the minimum available read permissions for project/feature-store/model registry and artifact downloads. Do not use the previously exposed keys. Verify permission scopes and provider publication terms before making the app public. The dashboard does not need OpenWeather, AQICN, Groq or GitHub API credentials. It does not create groups, write records, train models, or run agents. It reads existing groups and the registered explanation bundle from Hopsworks. `dashboard/requirements.txt` keeps the Community Cloud environment separate from the training dependencies.

The eight pages cover forecast values and issue times, daily report, active alerts and agent activity, historical EDA, evaluation and baseline comparisons, explainability, drift, and recorded failures. LLM prompts, response text, arbitrary error details, state JSON, and raw station archives are not rendered in the public view. Forecast and report values use modeled context; historical EDA uses only historical ERA5/CAMS estimates. Candidate explanation charts are identified by evaluation cycle; an older retained champion may not have its own explanation in the current candidate bundle. Drift records may use cross-source proxy errors and inadequate sample counts.

Freshness policy: show a batch only if all 192 horizon/metric rows pass schema, range and timestamp checks and its readback is confirmed by a forecast decision or ledger checkpoint. Mark it last-known if a newer incomplete/failed attempt is visible, decision logs are unavailable, or the origin is more than two hours old. Cloud outages can prevent failure logging entirely; a recently verified issue is not proof that the latest scheduled job succeeded. Alerts need a verified fresh forecast and the matching completed alert run. A daily report may be older than the current issue and is labelled accordingly. No fabricated example values are used. The five-minute cache is for classroom-scale reads; full-group reads can become expensive with long retention, so add server-side filtered queries and retention rules for production.

## Verification
Run `python -m unittest discover -s tests -p test_dashboard.py -v`. The 16 offline tests cover batch validation, failed and stale runs, checkpoint confirmation, privacy, rain event labels, circular mean, and evaluation-cycle selection. The Streamlit app must still be run on the user's computer and Community Cloud; live connection and deployment are not verified by these tests. Step 15 Kafka writes, model registration, and scheduled workflow execution must be successful before the complete dashboard can be demonstrated. Never treat an empty alert or failure table as proof that no hazard or failure occurred.
