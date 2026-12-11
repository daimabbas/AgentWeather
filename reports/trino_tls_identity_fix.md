# Trino TLS identity and reliability update

## Observed failure

The fast hourly workflow stopped during the initial ledger read with `SSLCertVerificationError`, OpenSSL verification code 64 (IP-address identity mismatch). No new hourly inference was performed. The previous CA bundle update established a trust path but did not solve the identity mismatch.

## Recovery

- Use `project.get_trino_api().get_host()` and `get_port()` to obtain the actual endpoint from the authenticated SDK. No endpoint is guessed or replaced with an arbitrary public server.
- Perform a bounded TLS-only preflight with certificate validation and hostname checks enabled. Start with the SDK endpoint identity. On a name mismatch, test the configured Hopsworks hostname or known Trino service identities against the authenticated cluster CA. For a private service name, trust only the private SDK/operator CA, not the public trust bundle. Legacy private-CA certificates may use an exact common name when no DNS SAN exists. An operator-supplied exact `HOPSWORKS_TRINO_TLS_HOSTNAME` takes precedence. No name is selected merely because a peer presents it.
- Carry the verified identity through the requests/urllib3 HTTPS session passed into the documented Trino DBAPI connection. Continue using the SDK's actual transport endpoint. All HTTPS requests keep certificate validation enabled. No credentials are sent during the preflight. Unexpected origins and redirects are rejected. Exact statement continuations obtained from a verified server response are routed back through the original authenticated endpoint, never contacted at an unrelated address.
- Reuse the verified route and the hourly connection. A temporary read-only transport failure gets at most one reconnect/retry. TLS, authorization, schema and storage failures remain failures; uncertain commits are not blindly resubmitted.
- Share the authenticated CA setup across hourly, training and snapshot reads. The workflow configuration helper adds optional settings without changing schedules or replacing the optimized hourly steps.

## Apply

1. Extract the update over the current AgentWeather repository. It assumes the previous fast-hourly and Trino updates are installed.
2. Run `python -m scripts.configure_trino_tls` in the project's existing environment. It checks the existing YAML and preserves the cron schedule.
3. Commit only the files in this patch and the three updated workflows. Keep `AGENTWEATHER_STORAGE_VERSION=2`, `AGENTWEATHER_V2_READ_ENGINE=trino`, and disable scheduled automation while testing manually.
4. Run the hourly workflow once. Expect `[TLS PASS]` before the ledger and source reads. A real successful run requires all 192 forecast values, four agents and their cloud state/logs to be verified. Check snapshot publication too, before re-enabling scheduled automation.

## Operator configuration only if needed

If no authorized TLS identity matches, ask Hopsworks support for the actual Trino certificate DNS identity and enter that exact name as repository variable `HOPSWORKS_TRINO_TLS_HOSTNAME`. Do not guess it from the IP address or copy an unverified peer name. If the certificate chain is itself untrusted, obtain the legitimate cluster CA PEM from Hopsworks and use the optional repository secret `HOPSWORKS_TRINO_CA_PEM`. Never disable TLS verification. A provider-side invalid/expired certificate or unavailable query engine cannot be repaired by local retries.

## Verification and limitations

170 targeted local tests passed, including a local TLS server reproducing an IP mismatch, successful private-CA service-name authentication, rejection of incorrect names/untrusted CAs, safe continuation routing, and existing forecast/storage/dashboard regression tests. Hopsworks SDK/Trino interactions outside the local TLS server use mocked clients; the user's authenticated live cluster has not been accessed. The actual certified name and performance of that cluster remain to be verified. The previous optimized inference runtime, batching and 120-second performance target remain in place; measured cloud runtime is not guaranteed. No storage migration, retraining or frontend replacement is included.

References:
- https://docs.hopsworks.ai/latest/python-api/hopsworks/core/trino_api/
- https://docs.hopsworks.ai/5.1/setup_installation/common/helm_chart_values/trino/
- https://trino.io/docs/current/develop/client-protocol.html
