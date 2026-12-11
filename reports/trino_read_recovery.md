# Delta V2 alternate read path (December 2026)

Evidence: the SQL Runner returned complete 49-hour AQI context batches while the Python Arrow Flight readback timed out repeatedly. This establishes that the batch is readable via the SQL engine, not that external Trino API access or the whole forecast workflow is already repaired.

Use the existing Hopsworks Delta V2 Feature Store and Model Registry. The optional Trino reader uses the documented `Project.get_trino_api().connect(...)` API. TLS remains enabled; SQL is read-only, with allowlisted table/column names and bound parameters. SDK writes are unchanged. The first manual hourly run performs a read-only 49-record probe before any new ingestion writes. The probe chooses the latest complete batch, checks consecutive hours, and validates all stored values via an exact-ID query. A failed probe stops the hourly job. No failed read is interpreted as a missing record or successful write. Existing V1 and V2 data, models and state are not migrated or deleted.

Install instructions:
1. Pause scheduled automation (`AGENTWEATHER_AUTOMATION_ENABLED=0`) and leave storage version `2`.
2. Extract this ZIP at the repository root, after saving any custom modifications to the three existing Python modules. Run `python -m scripts.configure_trino_workflows` to insert the opt-in client installation and environment variables in the existing hourly, training and snapshot workflows. The installer does not replace the existing schedule or permissions. It aborts before changes if expected anchors are missing.
3. Push the new files and the three modified workflow files. Set repository variable `AGENTWEATHER_V2_READ_ENGINE=trino`. Verify the Hopsworks key has the Trino scope if required. Keep the other scopes and credentials unchanged unless a rotation is needed. Do not print keys or generated Trino authentication secrets.
4. Manually dispatch the existing hourly workflow. Only after preflight and all four agents succeed, verify the dashboard snapshot and re-enable scheduled automation.

Rollback: set `AGENTWEATHER_V2_READ_ENGINE=flight` (or remove that variable) while retaining `AGENTWEATHER_STORAGE_VERSION=2`. This switches the read path back without deleting or moving records. If the external Trino preflight fails, inspect its controlled error, Hopsworks key scopes, and the external Trino endpoint availability. Do not endlessly retry writes. Contact the provider if neither reader works.

Reference: https://docs.hopsworks.ai/5.2/python-api/hopsworks/core/trino_api/

Testing: 14 new offline tests and 109 existing regression tests using mocks, no cloud credentials. The SDK and Trino server connection were not available to test locally. The reconstructed test tree used a test-only configuration module; it is not distributed. Query timings on the real cluster are not yet measured.
