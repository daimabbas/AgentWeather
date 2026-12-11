"""Read-only preflight: existing AQI batch and exact value-level verification."""
import os
import sys

import numpy as np
import pandas as pd

from agentweather.data.store import FeatureStore, SPECS, StoreError, normalize, safe_error, check_readback


def probe(store, city):
    if store.version != 2 or not store.uses_trino:
        raise StoreError('Select Delta V2 and Trino read engine before preflight.')
    name = 'air_quality_raw'
    print('[PROBE] Reading latest complete committed AQI context through Trino...', flush=True)
    result = store.trino_reader().query(name, list(SPECS[name].schema), latest_context_city=city)
    batch = normalize(name, result, from_cloud=True).sort_values('observed_at')
    if (len(batch) != 49 or not batch.observed_at.diff().dropna().eq(pd.Timedelta(hours=1)).all()
            or not batch.city.eq(city).all() or not batch.source.eq('open_meteo_cams_global_recent').all()
            or not np.isfinite(batch[['aqi', 'uv_index']].to_numpy(float)).all()):
        raise StoreError('No complete saved 49-hour AQI context found.')
    print('[PROBE] Checking the same 49 IDs and all stored values...', flush=True)
    actual = store.read_trino(name, ids=batch.record_id.tolist())
    check = check_readback(name, batch, actual)
    if check['uploaded_rows_verified'] != 49:
        raise StoreError('Trino verification incomplete.')
    print('[PASS] Trino preflight: all 49 AQI rows and values verified; no writes.', flush=True)
    return check


def main():
    try:
        probe(FeatureStore.connect(), os.getenv('CITY', 'Karachi'))
        return 0
    except Exception as exc:
        print('[FAIL] Trino preflight: ' + safe_error(exc), flush=True)
        print('No new hourly writes were attempted. Check external Trino access and API scopes; do not retry migration.', flush=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())
