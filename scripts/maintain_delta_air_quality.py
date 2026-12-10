"""One-time, non-destructive Delta V2 maintenance and read health check.

Run on the same Linux SDK stack as the hourly pipeline, with writers paused.
Only storage layout is optimized: no logical upserts, migration, vacuum,
metadata cleanup, table deletion, or new model training.
"""
import os
import time
from importlib.metadata import version

import numpy as np
import pandas as pd

from agentweather.data.store import (
    FeatureStore, SPECS, StoreError, normalize, check_readback,
    flight_read_kind, delta_transport_error, quiet_sdk, safe_error,
)

GROUP = 'air_quality_raw'
CONTEXT_SOURCE = 'open_meteo_cams_global_recent'


def read_frame(fg, timeout):
    with quiet_sdk():
        frame = fg.read(dataframe_type='pandas',
                        read_options={'arrow_flight_config': {'timeout': timeout}})
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise StoreError('V2 air quality read returned no data.')
    absent = set(SPECS[GROUP].schema) - set(frame.columns)
    if absent:
        raise StoreError('V2 air quality read is missing schema columns.')
    return normalize(GROUP, frame[list(SPECS[GROUP].schema)], from_cloud=True)


def recent_batch(frame, city):
    # Choose an existing complete context capture, not a newly fabricated row.
    rows = frame.loc[frame.city.eq(city) & frame.source.eq(CONTEXT_SOURCE)].copy()
    for captured, batch in reversed(list(rows.groupby('ingested_at', sort=True))):
        batch = batch.sort_values('observed_at').reset_index(drop=True)
        if (len(batch) == 49 and batch.observed_at.notna().all()
                and (batch.observed_at.diff().dropna() == pd.Timedelta(hours=1)).all()
                and np.isfinite(batch[['aqi','uv_index']].to_numpy(float)).all()
                and (batch[['aqi','uv_index']] >= 0).all().all()):
            return batch
    raise StoreError('No complete existing 49-hour context capture found; do not claim successful forecast recovery.')


def maintain(store, city='Karachi'):
    if store.version != 2:
        raise StoreError('Only Delta V2 may be maintained.')
    with quiet_sdk():
        fg = store.fs.get_feature_group(name=GROUP, version=2)
    if int(fg.version) != 2 or str(fg.time_travel_format).upper() != 'DELTA' or fg.stream:
        raise StoreError('Expected an existing non-streaming Delta V2 group.')
    if list(fg.primary_key) != ['record_id']:
        raise StoreError('Unexpected primary key; refusing maintenance.')
    before = None
    print('[1/4] Testing existing Delta V2 read...', flush=True)
    start = time.monotonic()
    try:
        before = read_frame(fg, 60)
    except Exception as exc:
        if (flight_read_kind(exc) not in ('timeout', 'unavailable', 'server error (cause unconfirmed)')
                and not delta_transport_error(exc)):
            raise
        print('[WARN] Initial read unavailable: '+safe_error(exc), flush=True)
        print('[WARN] Before/after row equality cannot be measured if this initial read fails.', flush=True)
    else:
        print(f'[PASS] Initial read: {len(before):,} rows in {time.monotonic()-start:.1f}s.', flush=True)

    print('[2/4] Compacting existing Delta files (no vacuum or deletion)...', flush=True)
    compact = getattr(fg, 'delta_optimize', None)
    optimize = getattr(fg, 'optimize', None)
    checkpoint = getattr(fg, 'delta_checkpoint', None)
    # Verify the actual installed SDK before trying these documented operations.
    if not callable(compact) and not callable(optimize):
        raise StoreError('Installed SDK does not expose Delta compaction. No storage changes made; contact Hopsworks support.')
    if not callable(checkpoint):
        raise StoreError('Installed SDK does not expose Delta checkpoint. No storage changes made; contact Hopsworks support.')
    with quiet_sdk():
        if callable(compact):
            compact(max_concurrent_tasks=1)
        else:
            optimize()
    print('[PASS] Delta compaction returned successfully.', flush=True)
    with quiet_sdk():
        checkpoint()
    print('[PASS] Delta checkpoint returned successfully.', flush=True)

    print('[3/4] Reading the maintained table...', flush=True)
    start = time.monotonic()
    after = read_frame(fg, 180)
    if before is not None:
        if len(after) != len(before):
            raise StoreError('Row count changed during maintenance; do not enable automation.')
        check_readback(GROUP, before, after)
        print(f'[PASS] All {len(before):,} previously readable rows match after maintenance.', flush=True)
    else:
        print('[WARN] Initial read failed; full before/after equality is not verified.', flush=True)
    print(f'[PASS] Post-maintenance read: {len(after):,} rows in {time.monotonic()-start:.1f}s.', flush=True)

    print('[4/4] Testing the same 49-ID filtered readback used by Forecast Agent...', flush=True)
    batch = recent_batch(after, city)
    ids = batch.record_id.astype(str).tolist()
    start = time.monotonic()
    with quiet_sdk():
        q = fg.filter(fg.get_feature('record_id').isin(ids))
        got = q.read(dataframe_type='pandas', read_options={'arrow_flight_config': {'timeout': 60}})
    result = check_readback(GROUP, batch, got)
    if result.get('uploaded_rows_verified') != 49:
        raise StoreError('Filtered readback did not verify all 49 records.')
    print(f'[PASS] 49 existing context rows matched in {time.monotonic()-start:.1f}s.', flush=True)
    print('[PASS] AQI Delta V2 storage maintenance and read probe complete. Fresh hourly forecasting still needs verification.', flush=True)
    return result


def main():
    try:
        if os.getenv('AGENTWEATHER_STORAGE_VERSION') != '2':
            raise StoreError('Set AGENTWEATHER_STORAGE_VERSION=2; do not migrate again.')
        if os.getenv('AGENTWEATHER_AUTOMATION_ENABLED') != '0':
            raise StoreError('Set AGENTWEATHER_AUTOMATION_ENABLED=0 before maintenance.')
        print('SDK:', version('hopsworks'), flush=True)
        print('Delta library:', version('hops-deltalake'), flush=True)
        maintain(FeatureStore.connect(version=2), os.getenv('CITY', 'Karachi'))
        return 0
    except Exception as exc:
        print('[FAIL] AQI V2 maintenance/read probe: '+safe_error(exc), flush=True)
        print('Do not rerun migration, retrain models, or delete tables. Persistent server failures require Hopsworks support.', flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
