"""Clean Step 7/8 CSVs into separate, provenance-aware hourly datasets.

Historical time is archive valid time (retrospective); live time is the end
of the UTC availability bucket, with an explicit as-of cutoff for a partial hour.
Raw target values remain untouched; input_* values may be causally filled.
"""
from datetime import datetime, timezone
from pathlib import Path
import json
import math
import tempfile

import numpy as np
import pandas as pd

HOUR = pd.Timedelta(hours=1)
MAX_FILL_HOURS = 2
MAX_LIVE_AGE = pd.Timedelta(hours=3)
# A range guard, not a claim about local climatology. No fabricated upper AQI cap.
CORE = {
    'temperature_c': (-100, 70), 'humidity_pct': (0, 100),
    'precipitation_mm': (0, None), 'rain_last_1h_mm': (0, None),
    'wind_speed_ms': (0, None), 'wind_direction_deg': (0, 360),
    'aqi': (0, None), 'uv_index': (0, None),
    'rain_probability': (0, 1),
}
WEATHER = ('temperature_c', 'humidity_pct', 'precipitation_mm',
           'rain_last_1h_mm', 'wind_speed_ms', 'wind_direction_deg')
AIR = ('aqi', 'uv_index')
FILLABLE = {'temperature_c', 'humidity_pct', 'wind_speed_ms', 'wind_direction_deg', 'aqi'}
EXTRA_WEATHER = {'pressure_hpa': (0, None), 'cloudiness_pct': (0, 100),
                 'feels_like_c': (-100, 100), 'wind_gust_ms': (0, None),
                 'visibility_m': (0, None), 'snow_last_1h_mm': (0, None)}
EXTRA_AIR = {f'{p}_aqi': (0, None) for p in ('pm25', 'pm10', 'o3', 'no2', 'so2', 'co')}
EXTRA_AIR.update({f'{p}_ug_m3': (0, None) for p in ('pm25', 'pm10', 'o3', 'no2', 'so2', 'co')})
META = ('station_id', 'data_kind', 'observed_at', 'ingested_at', 'latitude', 'longitude',
        'provider_latitude', 'provider_longitude', 'attribution', 'aqi_scale',
        'station_feed_id', 'station_name', 'originating_agencies_json',
        'precipitation_period', 'timestamp_basis')


class CleaningError(Exception):
    """Controlled, safe diagnostic."""


def utc(value):
    """Reject naive timestamps rather than silently assuming their timezone."""
    try:
        stamp = pd.Timestamp(datetime.fromisoformat(str(value).replace('Z', '+00:00')))
        return stamp.tz_convert('UTC') if stamp.tzinfo is not None else pd.NaT
    except (ValueError, TypeError, OverflowError):
        return pd.NaT


def safe_number(value, bounds):
    try:
        x = float(value)
        if not math.isfinite(x):
            return np.nan
        lower, upper = bounds
        if (lower is not None and x < lower) or (upper is not None and x > upper):
            return np.nan
        return x
    except (TypeError, ValueError, OverflowError):
        return np.nan


def load_source(path, *, city, source, station, historical, metrics, extra, now):
    """Select a pinned source/location, normalize timestamps, and deduplicate."""
    path = Path(path)
    stats = {'file': path.name, 'source': source, 'file_present': path.exists(),
             'rows_read': 0, 'other_location_or_source': 0, 'bad_timestamp_rows': 0,
             'duplicates_removed': 0, 'invalid_values': {}, 'usable_records': 0}
    cols = ['observed_at', 'ingested_at', '_slot'] + list(metrics) + list(extra)
    if not path.exists():
        if historical:
            raise CleaningError(f'Missing {path.name}. Complete Step 8 first.')
        return pd.DataFrame(columns=cols), stats
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding='utf-8-sig')
    except (OSError, ValueError, pd.errors.ParserError):
        raise CleaningError(f'Could not read {path.name}; check the CSV format.') from None
    stats['rows_read'] = len(df)
    required = {'city', 'source', 'station_id', 'observed_at', 'ingested_at', *[x for x in metrics if x != 'uv_index' or historical]}
    if not historical and source == 'aqicn':
        required.discard('uv_index')
    missing = sorted(required - set(df.columns))
    if missing:
        raise CleaningError(f'{path.name} missing columns: {", ".join(missing)}')
    selected = df['city'].eq(city) & df['source'].eq(source) & df['station_id'].eq(station)
    stats['other_location_or_source'] = int((~selected).sum())
    df = df.loc[selected].copy()
    for c in ('observed_at', 'ingested_at'):
        df[c] = pd.to_datetime(df[c].map(utc), utc=True)
    bad = df['observed_at'].isna() | df['ingested_at'].isna()
    bad |= (df['observed_at'] > now) | (df['ingested_at'] > now)
    if historical:
        bad |= df['observed_at'].ne(df['observed_at'].dt.floor('h'))
        bad |= df['ingested_at'] < df['observed_at']
    else:
        # Step 7 allows a small clock skew; never make that reading available
        # before its observed time or actual ingestion time.
        bad |= df['observed_at'] > df['ingested_at'] + pd.Timedelta(minutes=10)
    stats['bad_timestamp_rows'] = int(bad.sum())
    df = df.loc[~bad].copy()
    before = len(df)
    df = df.sort_values(['observed_at', 'ingested_at'], kind='stable')
    # Latest archive revision vs earliest capture of each live observation.
    df = df.drop_duplicates('observed_at', keep='last' if historical else 'first')
    stats['duplicates_removed'] = before - len(df)
    for col in (*metrics, *extra):
        if col not in df:
            df[col] = np.nan
            stats['invalid_values'][col] = 0
            continue
        nonblank = ~df[col].isin(['', 'None', 'NaN', 'nan', 'null'])
        df[col] = df[col].map(lambda v: safe_number(v, CORE[col] if col in CORE else extra[col])).astype(float)
        stats['invalid_values'][col] = int((nonblank & df[col].isna()).sum())
        if col == 'wind_direction_deg':
            df[col] %= 360
    if historical:
        df['_slot'] = df['observed_at']
    else:
        available = df['observed_at'].where(df['observed_at'] >= df['ingested_at'], df['ingested_at'])
        # Assign to the first hourly cutoff at or after availability. A reading
        # collected at 10:15 cannot affect the already closed 10:00 row.
        df['_slot'] = available.dt.ceil('h')
    stats['usable_records'] = len(df)
    return df, stats


def hourly_index(frames, historical, now):
    nonempty = [f for f in frames if not f.empty]
    if not nonempty:
        return pd.DatetimeIndex([], tz='UTC', name='timestamp_utc')
    start = min(f['_slot'].min() for f in nonempty)
    end = max(f['_slot'].max() for f in nonempty)
    if not historical:
        end = max(end, now.ceil('h'))
    # Refuse accidental multi-decade allocations on malformed timestamps.
    if end - start > pd.Timedelta(days=3700):
        raise CleaningError('Date span exceeds 10 years; check source timestamps.')
    return pd.date_range(start, end, freq='h', tz='UTC', name='timestamp_utc')


def select_hourly(df, index, *, prefix, source, historical, now, metrics, extra):
    """Keep the newest available record within each slot; never sum overlapping rainfall."""
    if not df.empty:
        df = df.sort_values(['_slot', 'observed_at', 'ingested_at'], kind='stable')
        df = df.drop_duplicates('_slot', keep='last').set_index('_slot').reindex(index)
    else:
        df = df.set_index('_slot').reindex(index)
    out = pd.DataFrame(index=index)
    observed = pd.to_datetime(df.get('observed_at'), utc=True)
    ingested = pd.to_datetime(df.get('ingested_at'), utc=True)
    out[f'{prefix}_source'] = source
    out[f'{prefix}_record_present'] = observed.notna()
    asof = pd.Series(index, index=index)
    if not historical:
        asof = asof.where(asof <= now, now)
    age = (asof - observed).dt.total_seconds() / 3600
    out[f'{prefix}_age_hours'] = age
    stale = observed.notna() & (age > MAX_LIVE_AGE.total_seconds()/3600) if not historical else pd.Series(False, index=index)
    out[f'{prefix}_stale'] = stale
    for c in META:
        if c in df:
            out[f'{prefix}_{c}'] = df[c]
    for c in (*metrics, *extra):
        # Preserve selected source value even when stale; exclude stale from usable values.
        values = pd.to_numeric(df[c], errors='coerce') if c in df else pd.Series(np.nan, index=index)
        out[f'{c}_reported'] = values
        out[c] = values.mask(stale)
    return out


def add_input_columns(table, historical):
    """Forward-fill a maximum of two slots, inputs only; no rainfall/UV/probability fill."""
    for metric in CORE:
        if metric not in table:
            table[metric] = np.nan
        raw = table[metric].astype(float)
        inp = raw.copy()
        prefix = 'air' if metric in AIR else 'weather'
        observed_col = f'{prefix}_observed_at'
        origin = pd.to_datetime(table[observed_col], utc=True).where(raw.notna()) if observed_col in table else pd.Series(pd.NaT, index=table.index, dtype='datetime64[ns, UTC]')
        if metric in FILLABLE:
            inp = raw.ffill(limit=MAX_FILL_HOURS)
            origin = origin.ffill(limit=MAX_FILL_HOURS)
            if not historical:
                age = table['as_of_utc'] - origin
                inp = inp.mask(age > MAX_LIVE_AGE)
        table[f'{metric}_missing'] = raw.isna()
        table[f'input_{metric}'] = inp
        table[f'{metric}_imputed'] = raw.isna() & inp.notna()
        table[f'input_{metric}_observed_at'] = origin.where(inp.notna())
    return table


def build_hourly(weather, air, *, city, historical, now):
    idx = hourly_index((weather, air), historical, now)
    out = pd.DataFrame(index=idx)
    out['city'] = city
    out['dataset'] = 'historical_model_estimates' if historical else 'live_provider_readings'
    out['as_of_utc'] = pd.Series(pd.NaT, index=idx, dtype='datetime64[ns, UTC]') if historical else pd.Series(idx, index=idx).where(pd.Series(idx, index=idx) <= now, now)
    out['is_complete_hour'] = True if historical else idx <= now
    w = select_hourly(weather, idx, prefix='weather', source='open_meteo_era5' if historical else 'openweather', historical=historical, now=now, metrics=WEATHER, extra=EXTRA_WEATHER)
    a = select_hourly(air, idx, prefix='air', source='open_meteo_cams_global' if historical else 'aqicn', historical=historical, now=now, metrics=AIR, extra=EXTRA_AIR)
    out = pd.concat([out, w, a], axis=1)
    out['rain_probability'] = np.nan  # not an observation, train a probability later
    out['rain_probability_reported'] = np.nan
    out = add_input_columns(out, historical)
    return out.reset_index()


def summarize(table):
    n = len(table)
    return {'hourly_rows': n, 'start_utc': str(table['timestamp_utc'].min()) if n else None,
            'end_utc': str(table['timestamp_utc'].max()) if n else None,
            'partial_hours': int((~table['is_complete_hour']).sum()),
            'weather_present_hours': int(table['weather_record_present'].sum()),
            'air_present_hours': int(table['air_record_present'].sum()),
            'weather_stale_hours': int(table['weather_stale'].sum()),
            'air_stale_hours': int(table['air_stale'].sum()),
            'metrics': {m: {'raw_valid_hours': int(table[m].notna().sum()),
                            'raw_missing_hours': int(table[m].isna().sum()),
                            'input_imputed_hours': int(table[f'{m}_imputed'].sum()),
                            'input_missing_hours': int(table[f'input_{m}'].isna().sum())}
                        for m in CORE}}


def atomic_write(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='', dir=path.parent, delete=False) as f:
            temp = Path(f.name)
            writer(f)
        temp.replace(path)
    finally:
        if temp is not None and temp.exists():
            temp.unlink()


def run_cleaning(raw_dir, processed_dir, *, city, lat, lon, aqicn_station, now=None):
    """Local, single-writer transformation. Returns a JSON-serializable quality report."""
    raw_dir, processed_dir = Path(raw_dir), Path(processed_dir)
    now = utc(now or datetime.now(timezone.utc).isoformat())
    if pd.isna(now):
        raise CleaningError('Cleaning cutoff must be a timezone-aware timestamp.')
    coordinate_id = f'location:{lat:.6f},{lon:.6f}'
    specs = [
        ('history_weather', 'weather_history.csv', 'open_meteo_era5', coordinate_id, True, WEATHER, EXTRA_WEATHER),
        ('history_air', 'air_quality_history.csv', 'open_meteo_cams_global', coordinate_id, True, AIR, EXTRA_AIR),
        ('live_weather', 'weather_raw.csv', 'openweather', coordinate_id, False, WEATHER, EXTRA_WEATHER),
        ('live_air', 'air_quality_raw.csv', 'aqicn', str(aqicn_station), False, AIR, EXTRA_AIR),
    ]
    tables, source_stats = {}, {}
    for name, filename, source, station, hist, metrics, extras in specs:
        tables[name], source_stats[name] = load_source(raw_dir / filename, city=city, source=source, station=station, historical=hist, metrics=metrics, extra=extras, now=now)
        if hist and tables[name].empty:
            raise CleaningError(f'{filename} has no valid records for the configured city/location.')
    historical = build_hourly(tables['history_weather'], tables['history_air'], city=city, historical=True, now=now)
    live = build_hourly(tables['live_weather'], tables['live_air'], city=city, historical=False, now=now)
    report = {'city': city, 'generated_at_utc': str(now), 'sources': source_stats,
              'historical': summarize(historical), 'live': summarize(live),
              'strategy': {'historical_time': 'retrospective model valid hour (not historical real-time availability)',
                           'live_time': 'UTC availability bucket end; partial last hour uses actual as_of_utc',
                           'max_forward_fill_hours': MAX_FILL_HOURS, 'max_live_observation_age_hours': 3,
                           'targets': 'raw valid values only, never input_*',
                           'rain_probability': 'not observed; derive from rain event during modelling',
                           'source_policy': 'separate archive and live; no cross-source imputation or pollutant concentration/subindex merging'},
              'warnings': []}
    if any(tables[k].empty for k in ('live_weather', 'live_air')):
        report['warnings'].append('One or both live CSVs have no valid records. Run Step 7 ingestion.')
    if not live.empty and (bool(live['weather_stale'].iloc[-1]) or bool(live['air_stale'].iloc[-1])):
        report['warnings'].append('Latest live hour contains a stale source reading.')
    if not live.empty and any(pd.isna(live[f'input_{m}'].iloc[-1]) for m in ('temperature_c', 'aqi')):
        report['warnings'].append('Latest live hour lacks usable temperature or AQI; rerun ingestion. Do not issue a fresh forecast from this row.')
    coverage_path = raw_dir / 'backfill_coverage.json'
    if coverage_path.exists():
        try:
            coverage = json.loads(coverage_path.read_text(encoding='utf-8-sig'))
            if coverage.get('city') == city:
                report['backfill_request'] = {k: coverage.get(k) for k in ('start_date', 'end_date', 'status')}
                requested_start = utc(str(coverage.get('start_date')) + 'T00:00:00+00:00')
                requested_end = utc(str(coverage.get('end_date')) + 'T23:00:00+00:00')
                if (not pd.isna(requested_start) and not pd.isna(requested_end)
                        and (historical['timestamp_utc'].min() > requested_start
                             or historical['timestamp_utc'].max() < requested_end)):
                    report['warnings'].append('Cleaned historical span does not cover the full latest requested backfill range; repair missing edge dates.')
                if coverage.get('status') != 'complete':
                    report['warnings'].append('Step 8 coverage report is incomplete; review its missing hours and fields.')
        except (OSError, ValueError, AttributeError, TypeError):
            report['warnings'].append('Could not interpret Step 8 backfill coverage report.')
    report['warnings'].append('Archive training estimates and live providers differ; validate source shift and acquire recent matching-source inputs/UV before forecasting.')
    for metric in ('temperature_c', 'humidity_pct', 'precipitation_mm', 'rain_last_1h_mm', 'wind_speed_ms', 'wind_direction_deg', 'aqi', 'uv_index'):
        if report['historical']['metrics'][metric]['raw_valid_hours'] == 0:
            report['warnings'].append(f'No valid historical {metric}; backfill must be repaired before training this target.')
    for filename, table in [('historical_clean.csv', historical), ('live_clean.csv', live)]:
        atomic_write(processed_dir / filename, lambda f, t=table: t.to_csv(f, index=False))
    atomic_write(processed_dir / 'cleaning_report.json', lambda f: json.dump(report, f, indent=2, allow_nan=False))
    return report
