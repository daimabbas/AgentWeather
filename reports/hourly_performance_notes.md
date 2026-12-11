# Hourly pipeline performance update

## Scope
Only the hourly path is changed. Use the existing V2 Delta feature groups and registered Karachi champions. `scripts.configure_fast_hourly` rewrites the known hourly job steps, preserves the cron, permission settings and variables, and derives `requirements-hourly.txt` from the installed project's `requirements-ci.txt`. It does not change training or snapshot workflows. Do not re-extract older patches over this one.

## Improvements
- Cache the installed inference environment on GitHub Actions; do not install plotting/SHAP training packages in every hourly run. Retain TensorFlow/Keras, scikit-learn, SARIMAX and all required inference/agent dependencies. First cache miss still incurs installation overhead.
- Use a single authenticated Hopsworks login and Trino connection for the hourly run, and reuse version-specific Model Registry downloads inside the run.
- Use the state read and real incoming observation key checks as preflight before any write. Merge each live raw reading with the 49-hour context in the same raw table commit. Retain all context rows and audit IDs.
- Preserve verified raw and feature writes before inference and all 192 verified forecast values before the other agents. Buffer decision, report, alert, LLM and drift rows, then commit by feature group. Buffer ordinary per-node checkpoints; commit them last, after the logs. A drift-dispatch attempt is flushed durably before the external request. A failed/ambiguous batch is not replayed automatically.
- Query only the existing drift windows (7 days of operational features and 30 days of matured +24h predictions/labels, including boundary tolerance), and validation reference rows; fetch the latest state only. Date-window filters supplement, not replace, the original drift rules.
- Print verified write timings and total processing seconds. The performance objective is 120 seconds, not a measured SLA or a 120-second kill timer. A 12-minute worker safety deadline remains. Actual total GitHub Actions wall time also includes checkout, runtime setup and cache restore. Cloud performance is outside the code's control.

## Secure Trino connection
The prior live run failed TLS certificate verification. This update attempts to use CA certificates obtained in a dedicated private `cert_folder` through the verified Hopsworks SDK login, or the operator-approved PEM bundle from the optional `HOPSWORKS_TRINO_CA_PEM` repository secret. It retains certificate and hostname verification. It never trusts an arbitrary peer leaf certificate and never uses `verify=False`. If the SDK provides no CA, the normal verified SDK trust path is used. If that still fails, obtain the correct root/intermediate CA from Hopsworks support and set the optional secret; a certificate hostname/expiry issue requires the provider to correct the certificate. Do not import a certificate scraped from an unverified endpoint. Do not expose API credentials. Trino verification support is documented at https://docs.hopsworks.ai/latest/python-api/hopsworks/core/trino_api/.

## Verification and remaining limits
The included offline tests use mocked cloud and model interfaces; the selected regression tests run without live credentials. No cloud speed result or successful TLS handshake has been measured. Successful jobs verify every required record before returning success. If a cloud failure prevents flushing, a failure status and unsent staged logs are retained locally on the runner, but an ephemeral runner is not durable storage and a hard interruption may lose unflushed records. No false forecast success is published. Snapshot and daily-training jobs retain their separate existing configuration and may still require TLS fixes.

## Rollout
1. Disable scheduled runs while verifying, retain storage version 2 and read engine trino. Ensure no active cloud-writing job.
2. Extract the update, run `python -m scripts.configure_fast_hourly` in the existing project virtual environment, inspect the changed workflow, and commit only the update files.
3. Manually dispatch AgentWeather hourly pipeline. Check the verified SSL/ID reads, all four agents, final batch success and `[PERFORMANCE]` line. Subsequent cache-hit runs avoid package installation.
4. Enable scheduled runs only after a successful manual run. If needed, revert the update commit to restore the previous code. Do not migrate or retrain as part of this rollout.
