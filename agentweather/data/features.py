"""Step 10: causal, source-separated features from Step 9 clean hourly CSVs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

from agentweather.data.cleaning import atomic_write

METRICS = ('temperature_c', 'humidity_pct', 'precipitation_mm', 'wind_speed_ms',
           'wind_direction_deg', 'aqi', 'uv_index')
LAGS = (1, 3, 6, 12, 24, 48)
WINDOWS = (3, 6, 24)
RAIN_THRESHOLD_MM = 0.1
META = ('city', 'dataset', 'timestamp_utc', 'as_of_utc', 'is_complete_hour',
        'weather_source', 'air_source', 'air_aqi_scale')

class FeatureError(Exception):
    """Safe error from the feature pipeline."""


def load_clean(path, *, city, dataset):
    path = Path(path)
    if not path.exists():
        raise FeatureError(f'Missing {path.name}. Run scripts.clean_data first.')
    try:
        df = pd.read_csv(path, encoding='utf-8-sig')
    except (OSError, ValueError, pd.errors.ParserError):
        raise FeatureError(f'Cannot read {path.name}.') from None
    return validate_clean(df, city=city, dataset=dataset)


def validate_clean(df, *, city, dataset):
    required = {'city', 'dataset', 'timestamp_utc', 'is_complete_hour', 'as_of_utc',
                'weather_source', 'air_source', *METRICS, *['input_'+m for m in METRICS]}
    missing = sorted(required - set(df.columns))
    if missing:
        raise FeatureError('Missing clean-data columns: ' + ', '.join(missing))
    df = df.copy()
    if not (df['city'].eq(city) & df['dataset'].eq(dataset)).all():
        raise FeatureError('Wrong city or mixed dataset types in clean file.')
    expected = ('open_meteo_era5', 'open_meteo_cams_global') if dataset == 'historical_model_estimates' else ('openweather', 'aqicn')
    if not (df.weather_source.eq(expected[0]) & df.air_source.eq(expected[1])).all():
        raise FeatureError('Unexpected source pair; do not combine different providers.')
    if not df.empty:
        # Step 9 always writes explicit UTC offsets. Refuse ambiguous naive dates.
        if not df.timestamp_utc.astype(str).str.contains(r'(?:Z|[+-]\d\d:\d\d)$', regex=True).all():
            raise FeatureError('Clean timestamps must include a timezone.')
    df['timestamp_utc'] = pd.to_datetime(df['timestamp_utc'], utc=True, errors='coerce')
    if df.timestamp_utc.isna().any() or df.timestamp_utc.duplicated().any():
        raise FeatureError('Invalid or duplicate clean timestamps; rerun cleaning.')
    df = df.sort_values('timestamp_utc').reset_index(drop=True)
    ts = df.timestamp_utc
    if (ts != ts.dt.floor('h')).any() or (ts.diff().dropna() != pd.Timedelta(hours=1)).any():
        raise FeatureError('Clean timestamps must form a continuous hourly grid.')
    flags = df.is_complete_hour.astype(str).str.lower().map({'true': True, 'false': False, '1': True, '0': False})
    if flags.isna().any():
        raise FeatureError('Invalid is_complete_hour flag.')
    df['is_complete_hour'] = flags.astype(bool)
    # Historical archive rows must be complete; partial live rows can only be last.
    incomplete = np.flatnonzero(~flags.to_numpy(dtype=bool))
    if len(incomplete) and (dataset == 'historical_model_estimates' or list(incomplete) != [len(df)-1]):
        raise FeatureError('Unexpected incomplete hour; rerun cleaning.')
    for m in METRICS:
        for col in (m, 'input_'+m):
            df[col] = pd.to_numeric(df[col], errors='coerce').replace([np.inf, -np.inf], np.nan).astype(float)
    return df


def build_features(clean, *, timezone_name):
    """Features at t use only values through t, never target labels or future rows.

    Call with validated Step 9 data, one source pair at a time. Partial live
    hour is excluded so its future bucket cannot be used as a forecast origin.
    Keep source/row metadata and raw values, but only manifest feature columns
    are allowed into model X. Fit any long-gap imputer later on training only.
    """
    df = clean.loc[clean.is_complete_hour].reset_index(drop=True)
    local = df.timestamp_utc.dt.tz_convert(timezone_name)
    f = {}
    f['hour'] = local.dt.hour
    f['day_of_month'] = local.dt.day
    f['day_of_week'] = local.dt.dayofweek
    f['month'] = local.dt.month
    for label, values, period in [('hour', f['hour'], 24), ('weekday', f['day_of_week'], 7), ('month', f['month']-1, 12)]:
        f[label+'_sin'] = np.sin(2*np.pi*values/period)
        f[label+'_cos'] = np.cos(2*np.pi*values/period)
    f['day_of_year_sin'] = np.sin(2*np.pi*(local.dt.dayofyear-1)/365.2425)
    f['day_of_year_cos'] = np.cos(2*np.pi*(local.dt.dayofyear-1)/365.2425)
    signals = {}
    for metric in METRICS:
        x = df['input_'+metric]
        f[metric+'_input_missing'] = x.isna().astype('int8')
        f[metric+'_raw_missing'] = df[metric].isna().astype('int8')
        f[metric+'_input_imputed'] = (df[metric].isna() & x.notna()).astype('int8')
        if metric == 'wind_direction_deg':
            signals['wind_direction_sin'] = np.sin(np.deg2rad(x))
            signals['wind_direction_cos'] = np.cos(np.deg2rad(x))
        else:
            signals[metric] = x
    for name, x in signals.items():
        f[name+'_now'] = x
        for lag in LAGS:
            f[f'{name}_lag_{lag}h'] = x.shift(lag)
        for window in WINDOWS:
            # Require every window element; no hidden partial-window imputation.
            r = x.rolling(window, min_periods=window)
            f[f'{name}_rolling_mean_{window}h'] = r.mean()
            if name == 'precipitation_mm':
                f[f'{name}_rolling_sum_{window}h'] = r.sum()
        f[name+'_change_1h'] = x.diff()
        f[name+'_change_24h'] = x.diff(24) / 24
    table = pd.DataFrame(f, index=df.index)
    feature_names = list(table.columns)
    metadata = df.reindex(columns=META).copy()
    # Targets will be created from these original, unfilled values in Step 12.
    raw = df.loc[:, list(METRICS)].add_prefix('raw_')
    result = pd.concat([metadata, raw, table], axis=1)
    result['complete_feature_vector'] = table.notna().all(axis=1)
    return result, feature_names


def describe_features(df, *, original_rows, feature_names):
    n = len(df)
    return {'input_rows': original_rows, 'feature_rows': n,
            'partial_rows_excluded': original_rows-n,
            'fully_populated_feature_rows': int(df.complete_feature_vector.sum()),
            'first_timestamp_utc': str(df.timestamp_utc.iloc[0]) if n else None,
            'last_timestamp_utc': str(df.timestamp_utc.iloc[-1]) if n else None,
            'latest_row_missing_features': int(df[feature_names].iloc[-1].isna().sum()) if n else None,
            'missing_counts': {c: int(df[c].isna().sum()) for c in feature_names}}


def run_features(processed_dir, *, city, timezone_name):
    folder = Path(processed_dir)
    hist = load_clean(folder/'historical_clean.csv', city=city, dataset='historical_model_estimates')
    live = load_clean(folder/'live_clean.csv', city=city, dataset='live_provider_readings')
    if hist.empty:
        raise FeatureError('Historical cleaned data is empty.')
    h, names = build_features(hist, timezone_name=timezone_name)
    l, live_names = build_features(live, timezone_name=timezone_name)
    if names != live_names:
        raise FeatureError('Live and historical feature schemas differ.')
    manifest = {'schema_version': 1, 'city': city, 'timezone': timezone_name,
                'timestamp_column': 'timestamp_utc', 'feature_columns': names,
                'raw_target_source_columns': ['raw_'+m for m in METRICS],
                'lags_hours': list(LAGS), 'rolling_windows_hours': list(WINDOWS),
                'rain_event_threshold_mm': RAIN_THRESHOLD_MM,
                'prohibited_model_inputs': list(META)+['raw_'+m for m in METRICS]+['complete_feature_vector'],
                'notes': ['Features use current and past inputs only; no future labels.',
                          'No probability input: rain probability will be trained against rain occurrence.',
                          'Wind direction represented by sine/cosine; raw degrees only retained as label source.',
                          'Archive data is retrospective and not a proven operational real-time input.',
                          'Historical and live source pairs are distinct; validate source shift before deployment.']}
    report = {'historical': describe_features(h, original_rows=len(hist), feature_names=names),
              'live': describe_features(l, original_rows=len(live), feature_names=names),
              'feature_count': len(names), 'warnings': []}
    if not report['historical']['fully_populated_feature_rows']:
        report['warnings'].append('No complete historical feature vector; inspect gaps before training.')
    if l.empty or not bool(l.complete_feature_vector.iloc[-1]):
        report['warnings'].append('Latest live input is incomplete or unavailable. Acquire matching-source context and UV before full forecasting.')
    report['warnings'].append('Keep ERA5/CAMS archive estimates distinct from OpenWeather/NED station readings. No operational skill claim yet.')
    for filename, frame in [('historical_features.csv', h), ('live_features.csv', l)]:
        atomic_write(folder/filename, lambda f: frame.to_csv(f, index=False))
    for filename, obj in [('feature_manifest.json', manifest), ('feature_report.json', report)]:
        atomic_write(folder/filename, lambda f: json.dump(obj, f, indent=2, allow_nan=False))
    return report
