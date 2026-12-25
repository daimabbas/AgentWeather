# AgentWeather incremental archive and hourly storage update

Base: `a9dda52d5a78e2ece70dfca424b0dc5913bbc099` (Git archive comment from the provided source ZIP). This patch is designed for that exact revision. No production database or GitHub repository was modified during development.

## Historical refresh

- Recover the requested 180-day UTC historical archive from the existing Hopsworks feature groups. With V2/Trino, use parameterized city, pinned coordinate station, source and date predicates; V1/Flight keeps its existing read path. A failed cloud read never means empty history.
- Rebuild the same ERA5 and CAMS collector CSV schema, preserving source and original ingestion metadata. Fetch only missing/incomplete UTC days plus a configurable recent revision window (default 3 days, 0–14 allowed; 0 disables the optional lookback). A typical daily refresh requests 72 hours per source, normally only 24 genuinely new rows. Missing older dates can increase the request size. No observed or modeled value is invented.
- Use consecutive date chunks of at most seven days. Existing network retries remain enabled; a failed transient range is split once. Repair incomplete responses only for missing dates, with a bounded second attempt. Repeated failures defer remaining dates rather than continually retrying. A complete previously verified archive can still be used if optional revision requests fail; failure events remain recorded.
- Write only genuinely new or revised archive rows; successful partial batches are verified and retained in Hopsworks even when the other provider fails. Incomplete required coverage blocks feature refresh and model training; existing champions stay intact. On a subsequent run, these verified rows are reused.
- Regenerate the full rolling 180-day feature context to preserve lag/rolling-window semantics. Compare values and stable IDs against the matching historical cloud feature window; upsert only new or genuinely changed rows, including the left-boundary feature corrections. Do not delete old archive or feature records. The existing training-window selector still uses the last 180 days.
- Training staging is isolated from live CSVs; existing local live outputs and extra historical dates are preserved. Private raw data and logs are not uploaded as public workflow artifacts.

## Hourly storage

The supplied failed run completed ingestion and the four graph nodes before its 20-minute watchdog terminated the last forecast-ledger commit. Existing eight independent group commits were started alphabetically, using three isolated writer processes.

- Queue independent commits in descending historical duration estimates, derived from the supplied December 22/23 log. Slow raw and feature groups enter the pool first; all groups and all agent records are kept. Forecast ledger still commits last only after every other staged group is verified. Existing durable pre-dispatch checkpoint behavior and exact-ID/value readback remain unchanged.
- Four isolated worker processes are the new configurable default (previously three). Setting repository variable `AGENTWEATHER_PARALLEL_WRITES=3` reverts concurrency if four workers increase provider contention. Allowed values: 1–4. No threads share SDK global state.
- The default local process-group deadline is 1,800 seconds (30 minutes); configurable repository variable `AGENTWEATHER_HOURLY_DEADLINE_SECONDS` permits 600–2,400 seconds. The existing 55-minute GitHub workflow job timeout and shared cloud-writer concurrency remain unchanged. A timed-out operation is still failure; no automatic replay of ambiguous commits or unverified success. The longer deadline is a mitigation for cloud variability, not a speed target.
- Log SDK insert wall time separately from verified group commit time, show the flush order and timestamp when prerequisites finish. If slow inserts continue, collect `[TIMING]`, `[COMMIT PASS]`, and `[LEDGER]` lines for Hopsworks support. Do not disable TLS, bypass readback, or use unsupported append/streaming behavior.

Using the rounded supplied durations as fixed independent task costs, a deterministic scheduling simulation estimates the prerequisite commit critical path at 853 seconds for the old alphabetical three-worker order, 830 seconds for prioritized three workers, and 642 seconds for prioritized four workers (~25% shorter than the old simulation). This is **not a cloud benchmark**: actual server concurrency and per-insert latency vary; graph and final ledger time are excluded. No two-minute or ten-minute SLA is claimed.

## Preserved components

No schema/table versions changed. No changes to the Hopsworks registry, model training/evaluation algorithms, four agents, alert rules, dashboard UI or snapshot logic; no removal of audit/operational rows. Hourly cron `17 * * * *` and training cron `40 0 * * *` are unchanged. GitHub schedule latency is a separate issue from executing a triggered job, and is not fixed by this package. Existing TLS identity, certificate verification, raw data content-addressing and ledger-last semantics remain enabled.

## Deployment (PowerShell)

1. Prefer temporarily setting `AGENTWEATHER_AUTOMATION_ENABLED=0` in GitHub repository Actions variables while validating. Ensure no cloud writer is currently running; before retry after an interrupted run, inspect Hopsworks cloud state because its remote commit can finish after local timeout.
2. From the local repository root, ensure a clean worktree and the exact base commit above. Download the modified-files ZIP into Downloads, not into your Git tree.
3. Expand the ZIP into the repository root (include `.github`); review Git diff, commit to your current branch, and push. Do not switch branches or include `.env`, data, or model artifacts. If your source commit differs, review/merge the changes rather than blindly overwriting newer work.
4. Confirm offline tests in Actions, then manually trigger hourly pipeline. Inspect `[FLUSH ORDER]`, `[COMMIT PASS]`, `[LEDGER]`, `[FLUSH PASS]` and `[PASS] All four agents, logs and state verified.` Verify all 192 forecast values and new snapshot timestamp.
5. After the writer completes, manually trigger daily/drift training. Inspect `[CACHE]`, `[PLAN]`, `[ARCHIVE]`, `[PASS] Historical archive refreshed and verified.` Verify training, candidate/champion selection, and the snapshot; re-enable automation (`1`) after successful validation. An incomplete archive intentionally stops training rather than fabricating data.

## Validation limitations

Tests run offline against synthetic archive fixtures, mock Hopsworks transports, real local feature/ML code and existing TLS/verification tests. No live Hopsworks credentials or APIs were accessed; cloud timings, scheduler behavior, and production write success must be confirmed in GitHub Actions. The source ZIP contained tracked source files only.

## Final offline test results

- Original source baseline: 300/300 tests passed (35.550 s).
- Updated source: 315/315 tests passed (80.491 s), including 15 newly added regression tests.
- Exact pinned CI dependencies installed; `pip check` reported no broken requirements.
- Python compilation and YAML parsing for every workflow passed.
- Local test runtime: Python 3.12.16 (GitHub workflows use Python 3.11; their live execution remains to be validated).
- Existing test-suite shutdown emitted a nonfatal `ResourceWarning` for an unclosed `/dev/null` file on both baseline and patched runs.
