# Step 11: Hopsworks Feature Store integration

## Setup and commands

Extract the ZIP into the existing AgentWeather project root. It replaces the
`agentweather/data/store.py` placeholder, adds a synchronization script and
unit tests, and leaves `.env`, configuration, previous collectors and CSVs intact.
The existing Hopsworks connection must work. Use the host and credentials
already verified by `scripts.check_connections`. The design targets the
Hopsworks 5.2 Python SDK (the project reported 5.2.5). No new API key is needed.
If a required Python client extra is absent, check `pip check` and the SDK
installation instructions rather than upgrading a working environment blindly.

From the project root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m scripts.sync_feature_store --dry-run
.\.venv\Scripts\python.exe -m scripts.sync_feature_store
.\.venv\Scripts\python.exe -m scripts.sync_feature_store --verify-only
.\.venv\Scripts\python.exe -m scripts.sync_feature_store --initialize-future
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_feature_store.py -v
```

`--dry-run` validates files and schema locally. The ordinary command upserts
real rows and reads them back. `--verify-only` uses a new process and does not
write to the cloud. Each verifies all locally submitted IDs and values; older
cloud records may also exist. `--group weather_features` restricts upload or
verification to one group. Review `data/processed/feature_store_sync_report.json`
after a real run. If an upload fails after creating metadata or sending data,
retry the same command after correcting the failure; it never deletes groups or
sets `overwrite=True`. Do not delete an existing group to fix schema mismatch.

## Design

The SDK uses offline Hudi streaming feature groups, version 1, with `record_id`
as the stable SHA-256 primary key and a UTC event-time column. This allows
upserts of the same record without intentional duplicates. Offline storage is
sufficient for hourly updates and historical training; no low-latency online
serving database is needed yet. Statistics recomputation is disabled for
initial writes because EDA already computes local statistics. Explicit schema
and numeric conversion avoid unpredictable inference when optional fields are
all missing. Optional raw flags are stored as numeric 0/1/null; weather-feature
completion flags use booleans. All feature values use doubles, preserving
missing values as NaN/null. Hopsworks timestamps are written in UTC. Historical
`as_of_utc` is intentionally null because archival valid time does not establish
real-time availability. Complete live rows require an actual as-of timestamp.

| Group | Records |
|---|---|
| weather_raw | OpenWeather and ERA5 rows, source and station ID preserved |
| air_quality_raw | AQICN and CAMS rows, separate AQI scales and pollutant units |
| weather_features | Historical and completed live rows with 132 feature columns and seven untouched raw label-source columns |
| weather_targets | Future label rows, one per issue hour/horizon; no rows until Step 12 |
| forecast_ledger | Forecast values and graph-state snapshots, distinguished by record_type |
| weather_alerts | Hazard and audience messages |
| weather_reports | Generated reports and their methods |
| agent_decision_log | Agent actions and skipped decisions |
| agent_call_log | Per-call prompts, responses, latency and status |
| agent_failure_log | Failed attempts and fallback results |
| drift_log | Distribution/error drift checks and retraining actions |
| model_evaluation | Model, metric, version, horizon and validation/test scores |
| ingestion_failure_log | Optional extra group populated only if earlier collection failures exist |

`--initialize-future` registers the nine remaining schemas without fabricated
records. It is a separate operation so that account quotas or metadata-only
creation restrictions cannot invalidate an already verified data upload.
If empty group registration is not permitted, the provided `write` function
creates the group on its first real insert. The app does not fabricate records
to force empty groups to materialize. Use actual events and stable event IDs.
The cloud project must remain private. AQICN raw data and archives must not be
redistributed through public downloads, notebooks or repositories; verify
provider terms and permissions before publishing and include attribution.
The software does not send keys to Hopsworks tables or print raw SDK exceptions.
Only credential types/HTTP status are displayed for unexpected SDK failures.

## Later pipeline interfaces

`FeatureStore.connect()` reads the same configuration as Step 6. The object
supports `write`, `read`, `verify`, `write_raw_observations`, `write_features`,
`read_training_data(city)`, `write_forecasts`, `write_agent_logs`, `save_state`
and `load_latest_state`. `prepare_local` returns canonical normalized frames
for uploading Steps 7--10 CSVs (`normalized=True`). Direct event writers accept
UTC offset-bearing timestamps. `read_training_data` filters to the modeled
historical source pair; Step 12 creates future labels and training splits.
The feature manifest can be regenerated on cloud runners using
`feature_columns()`; do not train on record IDs, metadata, or raw label columns.
New daily training and hourly orchestration will be implemented in later steps.
Cloud reads and writes in these helpers are synchronous; do not run multiple
concurrent writers without the later concurrency policy. Ledger state checkpoints
must have unique IDs and chronological timestamps. Logs still need to be emitted
by the actual agents once those are implemented.

## Verification performed

- 17 offline unit tests against a fake SDK/Feature Store, including schema
  stability, UTC timestamps, source separation, missing inputs, readback
  mismatch detection, deduplication, empty future schemas, cloud-style state
  recovery and configured-secret redaction.
- Separate synthetic 4,320-hour integration test against the actual previous
  Step 7/8 collectors, Step 9 cleaning, Step 10 feature generator, CSV writer,
  Step 11 preparation and mock-cloud upsert/readback. 4,272 complete historical
  feature vectors were retained. Repeated writes did not increase mock counts.
- Actual Hopsworks login, SDK data serialization, storage permissions, Kafka/
  offline job availability, Arrow Flight connectivity, quotas and real readback
  must be verified in the user's environment. Hopsworks SDK is not installed
  in the package-building environment. A mock test is not a live cloud test.

## Remaining limitations

The historical dataset is modeled ERA5/CAMS, not NED station history. Live UV,
recent hourly history and source-shift validation are unresolved. Uploading data
is not proof that all eight forecasts can be issued now. Targets, models,
production agents, retraining and dashboard remain subsequent steps. Feature
Store schemas are ready, but they do not substitute for actual operational logs.

## Documentation consulted

- Hopsworks 5.2 Feature Group creation and Hudi streaming:
  https://docs.hopsworks.ai/5.2/user_guides/fs/feature_group/create/
- Hopsworks feature group API (insert, wait, read, save):
  https://docs.hopsworks.ai/latest/python-api/hsfs/feature_group/
- Explicit schema and timestamp types:
  https://docs.hopsworks.ai/latest/user_guides/fs/feature_group/data_types/
- AQICN terms: https://aqicn.org/api/
