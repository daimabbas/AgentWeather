"""Private, incremental training archive recovery from the existing feature store.

Only source-matched historical rows in the requested UTC window are reused.
Cloud failures are never interpreted as an empty archive. No schema changes.
"""
from datetime import timedelta
import numpy as np
import pandas as pd

from agentweather.collectors.historical import WEATHER_FIELDS, AIR_FIELDS
from agentweather.data.store import SPECS, StoreError, normalize, stable_id, check_readback
from agentweather.data.store import HISTORICAL

ARCHIVES = {
    'weather_raw': ('weather_history.csv', 'open_meteo_era5', 'historical_reanalysis_estimate', WEATHER_FIELDS, 'precipitation_period'),
    'air_quality_raw': ('air_quality_history.csv', 'open_meteo_cams_global', 'historical_archived_model_estimate', AIR_FIELDS, 'aqi_scale'),
}
META = ['city', 'source', 'station_id', 'data_kind', 'latitude', 'longitude',
        'provider_latitude', 'provider_longitude', 'observed_at', 'ingested_at']


def read_window(store, name, city, station, start, end):
    """Read exactly the rolling window; retain the existing V1/Flight fallback."""
    if name not in (*ARCHIVES, 'weather_features'):
        raise StoreError('Unsupported training archive group.')
    columns = list(SPECS[name].schema)
    # get_or_create is metadata-only for a nonexistent feature group.
    if getattr(store.group(name), 'id', None) is None:
        return pd.DataFrame(columns=columns)
    if store.uses_trino:
        frame = store.trino_reader().query(name, columns, scope='training_window', city=city,
                                           station_id=station, start=start, end=end)
    else:
        frame = store.read(name)
    if not isinstance(frame, pd.DataFrame) or set(columns) - set(frame.columns):
        raise StoreError(f'{name}: invalid training archive read schema.')
    df = normalize(name, frame[columns], from_cloud=True)
    if df.empty:
        return df
    key = 'timestamp_utc' if name == 'weather_features' else 'observed_at'
    lower, upper = pd.Timestamp(start), pd.Timestamp(end + timedelta(days=1))
    match = df.city.eq(city) & df[key].ge(lower) & df[key].lt(upper)
    if name == 'weather_features':
        match &= df.dataset.eq(HISTORICAL)
    else:
        match &= df.source.eq(ARCHIVES[name][1]) & df.station_id.eq(station)
    if store.uses_trino and not match.all():
        raise StoreError(f'{name}: scoped archive read returned unrelated rows.')
    return df.loc[match].reset_index(drop=True)


def seed_records(name, frame):
    """Recreate the original collector CSV schema, preserving capture time and values."""
    _, source, kind, fields, last = ARCHIVES[name]
    if frame.empty:
        return []
    if not frame.source.eq(source).all() or not frame.data_kind.eq(kind).all():
        raise StoreError(f'{name}: historical source provenance mismatch.')
    expected = [stable_id(c, s, st, t.isoformat()) for c, s, st, t in
                zip(frame.city, frame.source, frame.station_id, frame.observed_at)]
    if expected != frame.record_id.tolist() or frame.observed_at.duplicated().any():
        raise StoreError(f'{name}: invalid or duplicate historical keys.')
    columns = META + [v[0] for v in fields.values()] + [last, 'attribution']
    result = []
    for row in frame[columns].to_dict('records'):
        for col, value in row.items():
            if pd.isna(value):
                row[col] = None
            elif col in ('observed_at', 'ingested_at'):
                row[col] = value.tz_localize('UTC').isoformat() if value.tzinfo is None else value.tz_convert('UTC').isoformat()
        result.append(row)
    return result


def changed_rows(name, desired, previous, *, ignore_ingested=False):
    """Vectorized exact-key comparison, same numeric tolerance as cloud readback.

    Historical archive revisions may change values at a stable key. If only the
    download time changes, reuse the verified original rather than re-upserting.
    Feature boundary rows may legitimately change when the rolling window moves.
    """
    desired = normalize(name, desired, from_cloud=True)
    previous = normalize(name, previous, from_cloud=True)
    if desired.empty or previous.empty:
        return desired
    old = previous.set_index('record_id')
    matched = desired.record_id.isin(old.index)
    left = desired.loc[matched].set_index('record_id')
    right = old.loc[left.index]
    equal = np.ones(len(left), dtype=bool)
    for col, dtype in SPECS[name].schema.items():
        if col == 'record_id' or (ignore_ingested and col == 'ingested_at'):
            continue
        if dtype == 'double':
            same = np.isclose(left[col].to_numpy(), right[col].to_numpy(), rtol=1e-7, atol=1e-9, equal_nan=True)
        else:
            same = (left[col].eq(right[col]) | (left[col].isna() & right[col].isna())).fillna(False).to_numpy(dtype=bool)
        equal &= same
    reused = left.index[equal]
    # Reuse comparisons must not weaken verification of the actual data.
    if len(reused):
        reuse = left.loc[reused].reset_index()
        if ignore_ingested:
            reuse['ingested_at'] = reuse.record_id.map(old.ingested_at)
        check_readback(name, reuse, previous)
    return desired.loc[~desired.record_id.isin(reused)].reset_index(drop=True)


def persist_changes(store, name, desired, previous, *, ignore_ingested=False):
    delta = changed_rows(name, desired, previous, ignore_ingested=ignore_ingested)
    if len(delta):
        result = store.write(name, delta, normalized=True)
        if result.get('uploaded_rows_verified') != len(delta):
            raise StoreError(f'{name}: historical refresh write not fully verified.')
    print(f'[ARCHIVE] {name}: {len(delta):,} new/revised, {len(desired)-len(delta):,} reused and verified.', flush=True)
    return len(delta)
