"""Step 11: private Hopsworks offline feature groups and persistent event storage.

Uses the same CSV contracts as Steps 7--10. No synthetic cloud records.
The offline store is sufficient for hourly forecasting and training. Use a
single writer per group; GitHub Actions concurrency will be configured later.
"""
from contextlib import contextmanager, redirect_stdout, redirect_stderr
from dataclasses import dataclass
from hashlib import sha256
import json
import logging
import os
import re
import time
from pathlib import Path
from urllib.parse import quote, quote_plus

import numpy as np
import pandas as pd

from agentweather.data.features import METRICS, LAGS, WINDOWS

VERSION = 1
HISTORICAL = 'historical_model_estimates'
LIVE = 'live_provider_readings'
CORE_GROUPS = ('weather_raw', 'air_quality_raw', 'weather_features')
SECRET_NAMES = ('OPENWEATHER_API_KEY', 'AQICN_TOKEN', 'HOPSWORKS_API_KEY',
                'GROQ_API_KEY', 'GITHUB_TOKEN', 'GH_TOKEN')

class StoreError(Exception):
    """Controlled, credential-free error."""


def redact(value):
    text = str(value)
    for name in SECRET_NAMES:
        secret = os.getenv(name, '').strip()
        if secret:
            for variant in {secret, quote(secret, safe=''), quote_plus(secret)}:
                text = text.replace(variant, '[REDACTED]')
    return text


# Keep the discard stream alive through SDK shutdown. Some Windows SDK/Colorama
# logging handlers keep a reference to stderr even after a quiet call returns.
_sdk_sink = None


@contextmanager
def quiet_sdk():
    """Do not display raw SDK output, which can contain signed URLs or secrets."""
    global _sdk_sink
    if _sdk_sink is None or _sdk_sink.closed:
        _sdk_sink = open(os.devnull, 'w', encoding='utf-8')
    previous = logging.root.manager.disable
    with redirect_stdout(_sdk_sink), redirect_stderr(_sdk_sink):
        logging.disable(logging.CRITICAL)
        try:
            yield
        finally:
            logging.disable(previous)


# Only recognized Kafka error names/categories are disclosed; never print raw
# exception strings, which may include broker URLs or credentials.
KAFKA_CODES = (
    'TOPIC_AUTHORIZATION_FAILED','GROUP_AUTHORIZATION_FAILED','CLUSTER_AUTHORIZATION_FAILED',
    'SASL_AUTHENTICATION_FAILED','_AUTHENTICATION','_SSL','_ALL_BROKERS_DOWN',
    '_TRANSPORT','_MSG_TIMED_OUT','_TIMED_OUT','REQUEST_TIMED_OUT',
    'NOT_LEADER_FOR_PARTITION','LEADER_NOT_AVAILABLE','UNKNOWN_TOPIC_OR_PART',
    'UNKNOWN_TOPIC_OR_PARTITION','MESSAGE_TOO_LARGE','MSG_SIZE_TOO_LARGE',
    'INVALID_MSG','INVALID_RECORD','_QUEUE_FULL',
)
TRANSIENT_KAFKA = {'NOT_LEADER_FOR_PARTITION','LEADER_NOT_AVAILABLE',
                   'UNKNOWN_TOPIC_OR_PART','UNKNOWN_TOPIC_OR_PARTITION',
                   '_MSG_TIMED_OUT','_TIMED_OUT','REQUEST_TIMED_OUT','_QUEUE_FULL'}


def kafka_details(exc):
    """Return known categories, no untrusted exception text or broker details."""
    seen=set(); found=set(); is_kafka=False
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if 'kafka' in type(exc).__name__.lower() or 'kafka' in type(exc).__module__.lower():
            is_kafka=True
            value=str(exc).upper()
            for arg in getattr(exc,'args',()):
                name=getattr(arg,'name',None)
                if callable(name):
                    try:value+=' '+str(name()).upper()
                    except Exception:pass
            for name in KAFKA_CODES:
                if re.search(r'(?<![A-Z0-9_])'+re.escape(name)+r'(?![A-Z0-9_])',value):found.add(name)
            # SDK wrapper exceptions may only have natural-language descriptions.
            for words,code in [(('AUTHORIZATION FAILED','NOT AUTHORIZED','TOPIC AUTHORIZATION'),'TOPIC_AUTHORIZATION_FAILED'),
                               (('SSL HANDSHAKE','CERTIFICATE VERIFY FAILED'),'_SSL'),
                               (('ALL BROKERS DOWN','ALL BROKERS ARE DOWN'),'_ALL_BROKERS_DOWN'),
                               (('MESSAGE TIMED OUT','MESSAGE TIMEOUT'),'_MSG_TIMED_OUT'),
                               (('NOT LEADER FOR PARTITION',),'NOT_LEADER_FOR_PARTITION'),
                               (('LEADER NOT AVAILABLE',),'LEADER_NOT_AVAILABLE')]:
                if any(w in value for w in words):found.add(code)
        exc=exc.__cause__ or exc.__context__
    return is_kafka,found


def safe_error(exc):
    original = exc
    if isinstance(exc, StoreError):
        return redact(str(exc))
    # No arbitrary error messages, URLs, response bodies or object reprs.
    parts = [type(exc).__name__]
    is_kafka,codes=kafka_details(exc)
    if is_kafka:parts.append('Kafka category='+(','.join(sorted(codes)) if codes else 'unclassified'))
    seen = {id(exc)}
    for _ in range(5):
        response = getattr(exc, 'response', None)
        code = getattr(response, 'status_code', None)
        if isinstance(code, int):
            parts.append(f'HTTP {code}')
        exc = exc.__cause__ or exc.__context__
        if exc is None or id(exc) in seen:
            break
        seen.add(id(exc))
        parts.append(type(exc).__name__)
    flight = flight_read_kind(original)
    if flight:
        parts.append('Flight category='+flight)
    return ' | '.join(parts)


# Bound transport recovery. The enclosing CLI watchdog remains in force.
DELTA_RETRY_DELAYS = (3, 8)


def delta_transport_error(exc):
    """Recognize disconnects/timeouts, not schema/auth/TLS failures.

    SDK/requests/urllib3 wrappers can nest the original exception in args.
    Inspect exception types and status codes only; never disclose raw messages.
    """
    import http.client
    from requests import exceptions as req
    from urllib3 import exceptions as u3
    pending = [exc]
    seen = set()
    retryable = False
    while pending:
        item = pending.pop()
        if not isinstance(item, BaseException) or id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, (req.SSLError, req.ProxyError, u3.SSLError,
                             u3.ProxyError)):
            return False
        status = getattr(getattr(item, 'response', None), 'status_code', None)
        if isinstance(status, int) and status >= 400:
            if status not in (408, 502, 503, 504):
                return False
            retryable = True
        if isinstance(item, (req.ConnectionError, req.Timeout,
                             u3.ProtocolError, u3.TimeoutError,
                             http.client.RemoteDisconnected,
                             ConnectionResetError, ConnectionAbortedError,
                             BrokenPipeError, TimeoutError)):
            retryable = True
        pending.extend([item.__cause__, item.__context__])
        pending.extend(a for a in getattr(item, 'args', ()) if isinstance(a, BaseException))
        reason = getattr(item, 'reason', None)
        if isinstance(reason, BaseException):
            pending.append(reason)
    return retryable


def exception_chain(exc):
    """Inspect wrapper exceptions without printing their payloads."""
    pending = [exc]
    seen = set()
    while pending:
        item = pending.pop()
        if not isinstance(item, BaseException) or id(item) in seen:
            continue
        seen.add(id(item))
        yield item
        pending.extend((item.__cause__, item.__context__))
        pending.extend(a for a in item.args if isinstance(a, BaseException))
        pending.append(getattr(item, 'reason', None))


def flight_read_kind(exc):
    """Classify Arrow Flight read failures without disclosing server messages.

    A generic FlightServerError is not proof of a temporary outage. A small
    number of read-only retries is safe; it is never an insert-retry signal.
    """
    chain = list(exception_chain(exc))
    kinds = {type(e).__name__ for e in chain}
    if not any(k.startswith('Flight') and k.endswith('Error') for k in kinds):
        return None
    text = ' '.join(str(e).lower() for e in chain)
    if kinds & {'FlightUnauthenticatedError', 'FlightUnauthorizedError'} or any(
            word in text for word in ('unauthorized', 'unauthenticated', 'permission denied',
                                      'access denied', 'forbidden', 'not authorized',
                                      'invalid token', 'certificate verify failed')):
        return 'authorization/TLS'
    if any(word in text for word in ('schema mismatch', 'schema error', 'type mismatch',
                                      'conversion error', 'cannot cast', 'invalid column',
                                      'column not found', 'binder error', 'parser error',
                                      'no such column', 'invalid argument', 'does not exist',
                                      'not supported', 'not implemented')):
        return 'query/schema/storage error'
    if 'FlightCancelledError' in kinds:
        return 'cancelled'
    if 'FlightUnavailableError' in kinds:
        return 'unavailable'
    if 'FlightTimedOutError' in kinds:
        return 'timeout'
    if kinds & {'FlightServerError', 'FlightInternalError'}:
        return 'server error (cause unconfirmed)'
    return 'other Flight error'


def read_options_v2():
    # Hopsworks Python engine supports an Arrow Flight RPC timeout.
    # This bounds an RPC, not all SDK metadata operations.
    return {'arrow_flight_config': {'timeout': 60}}


def delta_retry(name, stage, action, *, read_only=False):
    """Bounded retries; generic Flight failures may be retried ONLY for reads."""
    for attempt in range(len(DELTA_RETRY_DELAYS)+1):
        try:
            return action()
        except Exception as exc:
            flight = flight_read_kind(exc) if read_only else None
            retryable = delta_transport_error(exc)
            if flight is not None:
                retryable = flight in ('unavailable', 'timeout', 'server error (cause unconfirmed)')
            if not retryable or attempt == len(DELTA_RETRY_DELAYS):
                raise
            print(f'[RETRY] {name} V2 {stage}: {safe_error(exc)}; '
                  f'attempt {attempt+2}/{len(DELTA_RETRY_DELAYS)+1}.', flush=True)
            time.sleep(DELTA_RETRY_DELAYS[attempt])


def cols(names, dtype='string'):
    return dict.fromkeys(names.split(), dtype)


@dataclass(frozen=True)
class Spec:
    description: str
    event_time: str
    schema: dict
    required: tuple


def spec(description, event_time, fields, required=()):
    schema = {'record_id': 'string', **fields}
    return Spec(description, event_time, schema, tuple(dict.fromkeys(('record_id', event_time, *required))))


RAW_META = {**cols('city source station_id data_kind attribution'),
            **cols('observed_at ingested_at', 'timestamp'),
            **cols('latitude longitude provider_latitude provider_longitude age_hours is_stale', 'double')}
WEATHER_META = {**cols('provider_location_id provider_location_name weather_description precipitation_period'),
                **cols('source_timestamp_unix temperature_c feels_like_c humidity_pct pressure_hpa wind_speed_ms wind_direction_deg wind_gust_ms rain_last_1h_mm snow_last_1h_mm precipitation_mm rain_field_present snow_field_present rain_probability uv_index cloudiness_pct visibility_m', 'double')}
AIR_META = {**cols('station_feed_id station_name station_url source_timestamp source_timezone timestamp_basis aqi_scale dominant_pollutant originating_agencies_json'),
            **cols('aqi uv_index pm25_aqi pm10_aqi o3_aqi no2_aqi so2_aqi co_aqi pm25_ug_m3 pm10_ug_m3 o3_ug_m3 no2_ug_m3 so2_ug_m3 co_ug_m3', 'double')}


def feature_columns():
    """Deterministic Step 10 manifest order; works on fresh cloud runners."""
    names = ['hour', 'day_of_month', 'day_of_week', 'month', 'hour_sin', 'hour_cos',
             'weekday_sin', 'weekday_cos', 'month_sin', 'month_cos',
             'day_of_year_sin', 'day_of_year_cos']
    signals = []
    for m in METRICS:
        names.extend([m+'_input_missing', m+'_raw_missing', m+'_input_imputed'])
        signals.extend(['wind_direction_sin', 'wind_direction_cos'] if m == 'wind_direction_deg' else [m])
    for name in signals:
        names.append(name+'_now')
        names.extend(f'{name}_lag_{lag}h' for lag in LAGS)
        for window in WINDOWS:
            names.append(f'{name}_rolling_mean_{window}h')
            if name == 'precipitation_mm':
                names.append(f'{name}_rolling_sum_{window}h')
        names.extend([name+'_change_1h', name+'_change_24h'])
    return names


FEATURE_META = {**cols('city dataset weather_source air_source air_aqi_scale'),
                **cols('timestamp_utc as_of_utc', 'timestamp'),
                **cols('is_complete_hour complete_feature_vector', 'boolean')}
LOG_META = cols('run_id city status')

SPECS = {
    'weather_raw': spec('Raw OpenWeather and ERA5 estimates; source-labelled, private.', 'observed_at', {**RAW_META, **WEATHER_META}, ('city', 'source', 'station_id', 'ingested_at')),
    'air_quality_raw': spec('Raw AQICN and CAMS estimates; AQI scales and concentrations distinct, private.', 'observed_at', {**RAW_META, **AIR_META}, ('city', 'source', 'station_id', 'ingested_at')),
    'weather_features': spec('Hourly causal features and original label sources; datasets remain separate.', 'timestamp_utc', {**FEATURE_META, **dict.fromkeys(['raw_'+m for m in METRICS]+feature_columns(), 'double')}, ('city','dataset','weather_source','air_source','is_complete_hour','complete_feature_vector')),
    'weather_targets': spec('Step 12 labels by forecast origin and horizon; never imputed.', 'timestamp_utc', {**cols('city dataset'), **cols('timestamp_utc valid_at','timestamp'), 'horizon_hours':'bigint', **dict.fromkeys(['target_'+m for m in METRICS]+['target_rain_event'], 'double')}, ('city','dataset','valid_at','horizon_hours')),
    'forecast_ledger': spec('Forecast values and graph state snapshots; distinguish by record_type.', 'event_time', {**LOG_META, **cols('record_type metric unit model_name model_version state_json'), **cols('event_time valid_at data_cutoff','timestamp'), 'horizon_hours':'double','prediction':'double'}, ('run_id','city','record_type','status')),
    'weather_alerts': spec('Rule-based hazard alerts and audience messages.', 'logged_at', {**LOG_META, **cols('alert_id metric severity rule_id fingerprint general_public sensitive_groups outdoor_workers source'), **cols('logged_at valid_at expires_at','timestamp'), **cols('prediction threshold','double')}, ('city','run_id','metric','severity')),
    'weather_reports': spec('News reports from forecasts and alerts.', 'logged_at', {**LOG_META, **cols('report_date report_text method forecast_run_id'), 'logged_at':'timestamp'}, ('city','run_id','report_text','status')),
    'agent_decision_log': spec('All agent actions and skipped decisions.', 'logged_at', {**LOG_META, **cols('agent_name decision reason input_reference output_reference'), 'logged_at':'timestamp'}, ('city','run_id','agent_name','decision')),
    'agent_call_log': spec('One row per LLM attempt; credentials excluded.', 'logged_at', {**LOG_META, **cols('agent_name model prompt response error fallback_used'), **cols('logged_at started_at','timestamp'), 'latency_ms':'double','attempt_number':'bigint'}, ('city','run_id','agent_name','model','status','attempt_number')),
    'agent_failure_log': spec('Failed agent attempts and safe fallback outcomes.', 'logged_at', {**LOG_META, **cols('agent_name call_id error_type error fallback outcome'), 'logged_at':'timestamp'}, ('city','run_id','agent_name','error_type')),
    'drift_log': spec('Data and model drift checks and actions.', 'logged_at', {**LOG_META, **cols('metric drift_type action model_name model_version training_request_id'), **cols('score threshold horizon_hours sample_count','double'), 'logged_at':'timestamp'}, ('city','run_id','metric','drift_type','action')),
    'model_evaluation': spec('Candidate/champion/baseline validation and test metrics.', 'logged_at', {**LOG_META, **cols('metric model_name model_version split primary_score selected'), **cols('logged_at period_start period_end','timestamp'), **cols('horizon_hours rmse mae r2 brier angular_mae sample_count','double')}, ('city','run_id','metric','model_name','split')),
    'ingestion_failure_log': spec('Collection failures from live ingestion and archive backfill.', 'logged_at', {**LOG_META, **cols('source error_type message start_date end_date'), 'logged_at':'timestamp'}, ('city','run_id','source','error_type')),
}
FUTURE_GROUPS = tuple(n for n in SPECS if n not in (*CORE_GROUPS, 'ingestion_failure_log'))


def missing(value):
    return value is None or (isinstance(value, str) and not value.strip()) or bool(pd.isna(value))


def as_number(value):
    if missing(value):
        return np.nan
    if isinstance(value, (bool, np.bool_)) or str(value).lower() in ('true','false'):
        return float(str(value).lower() == 'true')
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        raise StoreError('Unexpected non-numeric value in numeric column.') from None
    if not np.isfinite(result):
        raise StoreError('Non-finite numeric value in source data; rerun cleaning.')
    return result


def as_bool(value):
    if str(value).lower() in ('true','1','1.0'):
        return True
    if str(value).lower() in ('false','0','0.0'):
        return False
    raise StoreError('Invalid boolean field.')


def parse_timestamp(value, *, from_cloud=False):
    if missing(value):
        return pd.NaT
    try:
        ts = pd.Timestamp(value)
        if ts.tzinfo is None:
            if not from_cloud:
                raise ValueError
            return ts
        return ts.tz_convert('UTC').tz_localize(None)
    except (ValueError, TypeError, OverflowError):
        raise StoreError('Invalid or timezone-naive timestamp.') from None


def stable_id(*parts):
    payload = json.dumps([str(x) for x in parts], ensure_ascii=False, separators=(',',':'))
    return sha256(payload.encode('utf-8')).hexdigest()


def normalize(name, frame, *, from_cloud=False):
    """Stable, explicit schema; nullable numbers remain null, not zero.

    Hopsworks stores timestamps as UTC. Convert to timezone-naive UTC on
    upload, and accept UTC-naive values only on cloud readback.
    """
    s = SPECS[name]
    frame = pd.DataFrame(frame).copy()
    unexpected = set(frame.columns)-set(s.schema)
    if unexpected:
        raise StoreError(f'{name}: unexpected columns: '+', '.join(sorted(unexpected)))
    if frame.empty:
        return pd.DataFrame(columns=list(s.schema))
    absent = set(s.required)-set(frame.columns)
    if absent:
        raise StoreError(f'{name}: missing required columns: '+', '.join(sorted(absent)))
    for c in s.required:
        if frame[c].map(missing).any():
            raise StoreError(f'{name}: missing required value in {c}.')
    out = {}
    for c, kind in s.schema.items():
        series = frame[c] if c in frame else pd.Series([None]*len(frame),index=frame.index,dtype=object)
        if kind == 'string':
            out[c] = pd.Series([None if missing(x) else redact(x) for x in series],index=frame.index,dtype=object)
        elif kind == 'timestamp':
            out[c] = pd.Series([parse_timestamp(x,from_cloud=from_cloud) for x in series],index=frame.index,dtype='datetime64[ns]')
        elif kind == 'boolean':
            out[c] = series.map(as_bool).astype(bool)
        elif kind == 'bigint':
            nums = series.map(as_number)
            if nums.isna().any() or ((nums % 1) != 0).any():
                raise StoreError(f'{name}: {c} requires whole numbers.')
            out[c] = nums.astype('int64')
        else:
            out[c] = series.map(as_number).astype('float64')
    result = pd.DataFrame(out).reset_index(drop=True)
    if result.record_id.duplicated().any():
        raise StoreError(f'{name}: duplicate record IDs in upload/readback.')
    return result


def read_csv(path, optional=False):
    path = Path(path)
    if not path.exists():
        if optional:
            return pd.DataFrame()
        raise StoreError(f'Missing {path.name}. Complete previous steps first.')
    try:
        return pd.read_csv(path,dtype=str,keep_default_na=False,encoding='utf-8-sig')
    except (OSError, ValueError, pd.errors.ParserError):
        raise StoreError(f'Cannot read {path.name}.') from None


def prepare_raw(name, frames, *, city):
    selected = []
    expected_sources = ('openweather','open_meteo_era5') if name == 'weather_raw' else ('aqicn','open_meteo_cams_global')
    for frame, source in zip(frames, expected_sources):
        if frame.empty:
            continue
        required = {'city','source','station_id','observed_at','ingested_at'}
        if not required.issubset(frame.columns):
            raise StoreError(f'{name}: raw CSV key fields are missing.')
        frame = frame.loc[frame.city.eq(city)].copy()
        if frame.empty:
            continue
        if not frame.source.eq(source).all():
            raise StoreError(f'{name}: unexpected raw source.')
        stamps = frame.observed_at.map(parse_timestamp)
        if stamps.isna().any():
            raise StoreError(f'{name}: raw observation timestamp missing.')
        frame['record_id'] = [stable_id(c,s,station,t.isoformat()) for c,s,station,t in zip(frame.city,frame.source,frame.station_id,stamps)]
        frame['_sort'] = frame.ingested_at.map(parse_timestamp)
        # Archive latest revision, live first capture. Retry produces same ID.
        frame = frame.sort_values('_sort',kind='stable').drop_duplicates('record_id',keep='last' if source.startswith('open_meteo') else 'first').drop(columns='_sort')
        selected.append(frame)
    return normalize(name,pd.concat(selected,ignore_index=True) if selected else pd.DataFrame())


def prepare_features(frames, manifest, *, city):
    if manifest.get('schema_version') != 1 or manifest.get('city') != city or manifest.get('feature_columns') != feature_columns():
        raise StoreError('Feature manifest differs from Step 10 schema. Rerun scripts.build_features.')
    prepared = []
    for frame, dataset in zip(frames,(HISTORICAL,LIVE)):
        if frame.empty:
            if dataset == HISTORICAL:
                raise StoreError('No historical feature rows.')
            continue
        expected = set(FEATURE_META)|{'raw_'+m for m in METRICS}|set(feature_columns())
        if set(frame.columns) != expected:
            raise StoreError('Feature CSV schema differs from Step 10; rerun feature engineering.')
        sources = ('open_meteo_era5','open_meteo_cams_global') if dataset == HISTORICAL else ('openweather','aqicn')
        if not (frame.city.eq(city)&frame.dataset.eq(dataset)&frame.weather_source.eq(sources[0])&frame.air_source.eq(sources[1])).all():
            raise StoreError('Feature source/city mismatch.')
        if not frame.is_complete_hour.map(as_bool).all():
            raise StoreError('Incomplete hourly bucket must not be uploaded as a feature row.')
        frame = frame.copy()
        # Archive rows deliberately have no verified operational as-of time.
        # Preserve that null; live complete buckets must have a real cutoff.
        if dataset == LIVE and frame.as_of_utc.map(missing).any():
            raise StoreError('Complete live features require an as-of timestamp.')
        timestamps = frame.timestamp_utc.map(parse_timestamp)
        if timestamps.isna().any() or (timestamps != timestamps.dt.floor('h')).any() or timestamps.duplicated().any():
            raise StoreError('Invalid feature timestamp grid.')
        frame['record_id'] = [stable_id(city,dataset,t.isoformat()) for t in timestamps]
        prepared.append(frame)
    return normalize('weather_features',pd.concat(prepared,ignore_index=True))


def prepare_failures(raw_dir, city):
    raw_dir = Path(raw_dir)
    rows = read_csv(raw_dir/'ingestion_failures.csv',optional=True).to_dict('records')
    archive = raw_dir/'backfill_failures.jsonl'
    if archive.exists():
        try:
            for line in archive.read_text(encoding='utf-8').splitlines():
                if line.strip():
                    rows.append(json.loads(line))
        except (OSError,ValueError):
            raise StoreError('Invalid backfill failure log.') from None
    output = []
    for row in rows:
        if row.get('city') != city:
            continue
        row = dict(row)
        row.setdefault('status','failed')
        row['record_id'] = stable_id('ingestion_failure',row.get('run_id'),row.get('source'),row.get('logged_at'),row.get('start_date'),row.get('end_date'))
        output.append(row)
    frame = pd.DataFrame(output)
    if not frame.empty:
        frame = frame.drop_duplicates('record_id',keep='last')
    return normalize('ingestion_failure_log',frame)


def prepare_local(project_root, *, city):
    root = Path(project_root)
    raw, processed = root/'data'/'raw', root/'data'/'processed'
    try:
        manifest = json.loads((processed/'feature_manifest.json').read_text(encoding='utf-8-sig'))
    except (OSError,ValueError):
        raise StoreError('Missing or invalid feature_manifest.json. Run scripts.build_features first.') from None
    tables = {
        'weather_raw': prepare_raw('weather_raw',[read_csv(raw/'weather_raw.csv',True),read_csv(raw/'weather_history.csv')],city=city),
        'air_quality_raw': prepare_raw('air_quality_raw',[read_csv(raw/'air_quality_raw.csv',True),read_csv(raw/'air_quality_history.csv')],city=city),
        'weather_features': prepare_features([read_csv(processed/'historical_features.csv'),read_csv(processed/'live_features.csv',True)],manifest,city=city),
    }
    failures = prepare_failures(raw,city)
    if not failures.empty:
        tables['ingestion_failure_log'] = failures
    for group in CORE_GROUPS[:2]:
        if not tables[group].source.str.startswith('open_meteo').any():
            raise StoreError(f'{group}: no matching historical rows.')
    return tables


def check_readback(name, expected, actual):
    """Verify all uploaded IDs and values. Extra older cloud rows are allowed."""
    if actual.empty:
        raise StoreError(f'{name}: readback is empty; ingestion not yet verified.')
    absent = set(SPECS[name].schema)-set(actual.columns)
    if absent:
        raise StoreError(f'{name}: cloud schema is missing columns.')
    cloud = normalize(name,actual[list(SPECS[name].schema)],from_cloud=True).set_index('record_id')
    left = expected.set_index('record_id')
    if not left.index.isin(cloud.index).all():
        count = int((~left.index.isin(cloud.index)).sum())
        raise StoreError(f'{name}: {count} uploaded IDs not found in cloud readback.')
    right = cloud.loc[left.index]
    for col, dtype in SPECS[name].schema.items():
        if col == 'record_id':
            continue
        if dtype == 'double':
            same = np.isclose(left[col].to_numpy(),right[col].to_numpy(),rtol=1e-7,atol=1e-9,equal_nan=True).all()
        else:
            same = (left[col].eq(right[col]) | (left[col].isna() & right[col].isna())).fillna(False).all()
        if not same:
            raise StoreError(f'{name}: cloud readback mismatch in {col}.')
    return {'uploaded_rows_verified':len(left),'cloud_rows':len(cloud)}


class FeatureStore:
    def __init__(self, fs, *, feature_factory=None, version=None, project=None):
        self.fs = fs
        self.feature_factory = feature_factory
        # No cutover until the operator explicitly selects V2 after migration.
        selected = str(version if version is not None else os.getenv('AGENTWEATHER_STORAGE_VERSION', '1')).strip()
        if selected not in ('1', '2'):
            raise StoreError('AGENTWEATHER_STORAGE_VERSION must be 1 or 2.')
        self.version = int(selected)
        self._project = project
        self._trino_reader = None
        mode = os.getenv('AGENTWEATHER_V2_READ_ENGINE', 'flight').strip().lower()
        if self.version == 2 and mode not in ('flight', 'trino'):
            raise StoreError('AGENTWEATHER_V2_READ_ENGINE must be flight or trino.')
        self.uses_trino = self.version == 2 and mode == 'trino'

    def trino_reader(self):
        if not self.uses_trino:
            raise StoreError('Trino read engine not selected for Delta V2.')
        if self._trino_reader is None:
            from agentweather.data.trino_reader import TrinoReader
            from agentweather.config import required
            if self._project is None:
                raise StoreError('Trino requires the authenticated Hopsworks project.')
            schema = getattr(self.fs, 'name', None)
            if not isinstance(schema, str) or not schema:
                schema = required('HOPSWORKS_PROJECT') + '_featurestore'
            self._trino_reader = TrinoReader(self._project, schema)
        return self._trino_reader

    def read_trino(self, name, columns=None, *, ids=None):
        """Direct, read-only SQL over the same offline Delta table."""
        if name not in SPECS:
            raise StoreError('Unknown feature group.')
        fields = list(SPECS[name].schema) if columns is None else list(columns)
        return self.trino_reader().query(name, fields, ids=ids)

    @classmethod
    def connect(cls, *, version=None):
        from agentweather.config import required, setting
        selected = str(version if version is not None else os.getenv('AGENTWEATHER_STORAGE_VERSION','1')).strip()
        use_trino = selected == '2' and os.getenv('AGENTWEATHER_V2_READ_ENGINE','flight').strip().lower() == 'trino'
        cert_dir = None
        if use_trino:
            from agentweather.data.hourly_tls import new_cert_directory, configure_trino_environment
            cert_dir = new_cert_directory()
        with quiet_sdk():
            import hopsworks
            from hsfs.feature import Feature
            host = setting('HOPSWORKS_HOST')
            options = {'project':required('HOPSWORKS_PROJECT'),'api_key_value':required('HOPSWORKS_API_KEY'),'engine':'python','hostname_verification':True}
            if host:
                if '://' in host or '/' in host:
                    raise StoreError('HOPSWORKS_HOST must be a hostname only.')
                options['host'] = host
            else:
                os.environ.pop('HOPSWORKS_HOST',None)
            if cert_dir: options['cert_folder'] = cert_dir
            project = hopsworks.login(**options)
            fs = project.get_feature_store()
        if cert_dir:
            configure_trino_environment(cert_dir)
        return cls(fs,feature_factory=Feature,version=version,project=project)

    def _definitions(self,name):
        factory = self.feature_factory
        if factory is None:
            from hsfs.feature import Feature
            factory = Feature
        return [factory(name=c,type=t) for c,t in SPECS[name].schema.items()]

    def group(self,name):
        s = SPECS[name]
        with quiet_sdk():
            fg = self.fs.get_or_create_feature_group(name=name,version=self.version,description=s.description,
                    primary_key=['record_id'],event_time=s.event_time,online_enabled=False,
                    time_travel_format='DELTA' if self.version==2 else 'HUDI',stream=self.version==1,statistics_config=False,features=self._definitions(name))
        # get_or_create never changes existing metadata. Refuse incompatible schemas.
        if getattr(fg,'id',None) is not None:
            existing = getattr(fg,'features',None)
            if existing is not None and set(f.name for f in existing)!=set(s.schema):
                raise StoreError(f'{name}: existing version {self.version} schema differs; do not delete it automatically.')
            if list(fg.primary_key)!=['record_id'] or fg.event_time!=s.event_time:
                raise StoreError(f'{name}: existing keys differ; stop before writing.')
        if self.version == 2:
            if int(fg.version) != 2 or str(fg.time_travel_format).upper() != 'DELTA' or fg.stream:
                raise StoreError(f'{name}: expected non-streaming DELTA V2; refusing write.')
        return fg

    def write(self,name,frame,*,normalized=False,verify=True):
        df = frame if normalized else normalize(name,frame)
        if df.empty:
            return {'uploaded_rows_verified':0,'cloud_rows':None,'status':'no_records'}
        if self.version == 2:
            # Direct Delta commits (tested in the Linux recovery workflow).
            # Do not pass Kafka options or start a Hudi materialization job.
            print(f'[WRITE] {name} V2: {len(df):,} rows; Delta upsert...',flush=True)
            return self._write_delta(name, df)
        bounded = os.getenv('AGENTWEATHER_BOUNDED_WRITES') == '1' 
        if bounded:
            print(f'[WRITE] {name}: {len(df):,} rows; submitting...',flush=True)
        # Stable primary keys make a bounded re-submit idempotent even if
        # the first producer timed out after sending records. Never retry
        # unknown, authorization, or TLS failures blindly.
        for attempt in range(2):
            try:
                fg = self.group(name)
                with quiet_sdk():
                    fg.insert(df,overwrite=False,operation='upsert',write_options={'wait_for_job':not bounded,'internal_kafka':False},wait=not bounded)
                break
            except Exception as exc:
                is_kafka,codes=kafka_details(exc)
                if is_kafka and codes and codes.issubset(TRANSIENT_KAFKA) and attempt==0:
                    print(f'[WARN] {name}: transient Kafka error ({", ".join(sorted(codes))}); retrying identical IDs once.',flush=True)
                    time.sleep(5)
                    continue
                raise StoreError(f'{name} write: {safe_error(exc)}') from None
        if bounded:
            # Async submission is not proof of ingestion. Even callers that
            # request verify=False require the offline rows before proceeding.
            # The CLI supervisor also bounds a blocked HTTP read/insert.
            print(f'[WAIT] {name}: submitted; checking offline materialization...',flush=True)
            return self.wait_for_readback(name,df)
        return self.verify(name,df) if verify else {'submitted_rows':len(df),'status':'insert_returned'}

    def _delta_readback(self, name, expected):
        """Verify existing rows before retrying an ambiguous direct commit.

        Missing rows can be retried with their original IDs. Never overwrite
        conflicting values while recovering from a disconnected request.
        """
        # Hourly runs need only the submitted primary keys, not the entire
        # ever-growing feature group. Full-table verification remains the
        # default for training/migration and the fallback on incomplete reads.
        actual = None
        filtered = False
        if self.uses_trino:
            # A completed SQL query with an exact primary-key predicate is
            # authoritative. An exception is never interpreted as missing rows.
            ids = expected.record_id.astype(str).tolist() if len(expected) <= 500 else None
            actual = self.read_trino(name, ids=ids)
            filtered = ids is not None
        elif os.getenv('AGENTWEATHER_BOUNDED_WRITES') == '1' and 0 < len(expected) <= 500:
            ids = expected.record_id.astype(str).tolist()
            def fetch_ids():
                with quiet_sdk():
                    fg = self.fs.get_feature_group(name=name, version=self.version)
                    query = fg.filter(fg.get_feature('record_id').isin(ids))
                    return query.read(dataframe_type='pandas', read_options=read_options_v2())
            try:
                candidate = delta_retry(name, 'filtered readback', fetch_ids, read_only=True)
                # Never infer missing commits from a partial query result.
                # A full read is required before retrying missing IDs.
                if (not candidate.empty and 'record_id' in candidate.columns
                        and expected.record_id.isin(candidate.record_id).all()):
                    actual = candidate
                    filtered = True
            except Exception as exc:
                if delta_transport_error(exc) or flight_read_kind(exc) in ('authorization/TLS', 'cancelled'):
                    raise
                # Query API unavailable or unsupported: retain the original
                # full read path. This fallback does not perform any writes.
                print(f'[INFO] {name}: filtered verification unavailable; using full readback ({safe_error(exc)}).', flush=True)
        if actual is None:
            actual = self.read(name)
        if actual.empty:
            return None, expected
        if set(SPECS[name].schema) - set(actual.columns):
            raise StoreError(f'{name}: cloud schema is missing columns.')
        present = expected.record_id.isin(actual.record_id)
        if present.any():
            result = check_readback(name, expected.loc[present], actual)
            if present.all():
                if filtered:
                    # A filtered query cannot report total group size.
                    result['cloud_rows'] = None
                return result, expected.iloc[:0]
        return None, expected.loc[~present].copy()

    def _write_delta(self, name, expected):
        """Direct Delta writes with bounded, verified disconnect recovery."""
        remaining = expected
        for attempt in range(len(DELTA_RETRY_DELAYS)+1):
            try:
                fg = delta_retry(name, 'metadata', lambda: self.group(name))
            except Exception as exc:
                raise StoreError(f'{name} V2 metadata: {safe_error(exc)}') from None
            insert_started = time.monotonic()
            try:
                with quiet_sdk():
                    fg.insert(remaining, overwrite=False, operation='upsert', wait=True)
                print(f'[TIMING] {name} V2 SDK insert returned in {time.monotonic()-insert_started:.1f}s.', flush=True)
            except Exception as exc:
                if not delta_transport_error(exc):
                    raise StoreError(f'{name} V2 insert: {safe_error(exc)}') from None
                print(f'[WARN] {name} V2 insert disconnected: {safe_error(exc)}; '
                      'checking whether the commit succeeded before retry.', flush=True)
                try:
                    result, remaining = self._delta_readback(name, expected)
                except Exception as recovery_error:
                    raise StoreError(f'{name} V2 ambiguous commit; readback failed: '
                                     f'{safe_error(recovery_error)}; no blind resubmit.') from None
                if result is not None:
                    print(f'[PASS] {name} V2: {len(expected):,} rows verified after disconnect.', flush=True)
                    return result
                if attempt == len(DELTA_RETRY_DELAYS):
                    raise StoreError(f'{name} V2 insert transport retries exhausted; '
                                     f'{len(remaining):,} rows still unverified.') from None
                print(f'[RETRY] {name} V2 insert: {len(remaining):,} missing rows; '
                      f'attempt {attempt+2}/{len(DELTA_RETRY_DELAYS)+1}, original IDs retained.', flush=True)
                time.sleep(DELTA_RETRY_DELAYS[attempt])
                continue
            # A successful insert must not be replayed just because the read
            # connection failed. Retry reads independently; verify original IDs.
            print(f'[VERIFY] {name} V2: checking {len(expected):,} submitted rows...', flush=True)
            try:
                for read_attempt in range(len(DELTA_RETRY_DELAYS)+1):
                    result, missing_rows = self._delta_readback(name, expected)
                    if result is not None:
                        print(f'[PASS] {name} V2: {len(expected):,} rows verified.', flush=True)
                        return result
                    if read_attempt == len(DELTA_RETRY_DELAYS):
                        raise StoreError(f'{len(missing_rows):,} IDs still missing; no automatic resubmit after successful insert.')
                    print(f'[WAIT] {name} V2: {len(missing_rows):,} IDs not visible; rereading only.', flush=True)
                    time.sleep(DELTA_RETRY_DELAYS[read_attempt])
            except Exception as exc:
                raise StoreError(f'{name} V2 readback: {safe_error(exc)}') from None

    def wait_for_readback(self,name,expected,*,timeout=120,interval=10):
        deadline=time.monotonic()+timeout
        while True:
            actual=self.read(name)
            # Distinguish an unfinished materialization from invalid values.
            if not actual.empty and 'record_id' not in actual.columns:
                raise StoreError(f'{name}: cloud schema is missing record_id.')
            if not actual.empty and expected.record_id.isin(actual.record_id).all():
                result=check_readback(name,expected,actual)
                print(f'[PASS] {name}: {len(expected):,} rows verified.',flush=True)
                return result
            remaining=deadline-time.monotonic()
            if remaining<=0:
                raise StoreError(f'{name}: offline materialization not verified within {timeout}s; check the Hopsworks Jobs tab. Submission may still be running; no automatic resubmit.')
            time.sleep(min(interval,remaining))

    def read(self,name):
        if self.uses_trino:
            return self.read_trino(name)
        def fetch():
            with quiet_sdk():
                fg = self.fs.get_feature_group(name=name,version=self.version)
                opts = {'read_options': read_options_v2()} if self.version == 2 else {}
                return fg.read(dataframe_type='pandas', **opts)
        return delta_retry(name, 'read', fetch, read_only=True) if self.version == 2 else fetch()

    def existing_record_ids(self, name, record_ids):
        """Read only keys for first-capture deduplication, never assume failure is empty.

        For V2 use a projection restricted to the incoming stable IDs. A
        successful empty result must still have the expected column schema.
        On an unsupported query API, use the existing full-read path. A
        persistent server failure must stop ingestion, not cause an overwrite.
        """
        ids = set(str(x) for x in record_ids)
        if not ids:
            return set()
        if self.uses_trino:
            try:
                actual = self.read_trino(name, ['record_id'], ids=ids if len(ids) <= 500 else None)
            except Exception as exc:
                raise StoreError(f'{name} V2 existing-ID lookup: {safe_error(exc)}; no insert attempted.') from None
        elif self.version == 2 and len(ids) <= 500:
            def fetch_keys():
                with quiet_sdk():
                    fg = self.fs.get_feature_group(name=name, version=self.version)
                    q = fg.select(['record_id']).filter(fg.get_feature('record_id').isin(sorted(ids)))
                    return q.read(dataframe_type='pandas', read_options=read_options_v2())
            try:
                actual = delta_retry(name, 'existing-ID lookup', fetch_keys, read_only=True)
            except (AttributeError, NotImplementedError, TypeError):
                print(f'[INFO] {name}: ID projection unsupported; using full read.', flush=True)
                actual = self.read(name)
            except Exception as exc:
                raise StoreError(f'{name} V2 existing-ID lookup: {safe_error(exc)}; no insert attempted.') from None
        else:
            actual = self.read(name)
        if not isinstance(actual, pd.DataFrame) or 'record_id' not in actual.columns:
            raise StoreError(f'{name}: existing-ID lookup returned an invalid schema; no insert attempted.')
        if actual['record_id'].isna().any():
            raise StoreError(f'{name}: existing-ID lookup returned null keys; no insert attempted.')
        return ids.intersection(actual['record_id'].astype(str))

    def verify(self,name,expected):
        return check_readback(name,expected,self.read(name))

    def initialize_future(self,name):
        """Optional empty schema registration. No fake rows. Never overwrite."""
        fg = self.group(name)
        if getattr(fg,'id',None) is None:
            with quiet_sdk():
                fg.save(self._definitions(name))
        with quiet_sdk():
            self.fs.get_feature_group(name=name,version=self.version)

    def write_raw_observations(self,weather,air,*,normalized=False):
        return {n:self.write(n,f,normalized=normalized) for n,f in [('weather_raw',weather),('air_quality_raw',air)] if not f.empty}

    def write_features(self,frame,*,normalized=False):
        return self.write('weather_features',frame,normalized=normalized)

    def read_training_data(self,city):
        """Read archive feature rows + original label sources; Step 12 adds targets."""
        df = self.read('weather_features')
        df = df.loc[df.city.eq(city)&df.dataset.eq(HISTORICAL)].copy()
        if df.empty:
            raise StoreError('No historical feature rows in Feature Store.')
        if not (df.weather_source.eq('open_meteo_era5')&df.air_source.eq('open_meteo_cams_global')).all():
            raise StoreError('Unexpected historical feature source.')
        for col in ('timestamp_utc','as_of_utc'):
            df[col] = pd.to_datetime(df[col],utc=True,errors='raise')
        if df.timestamp_utc.duplicated().any():
            raise StoreError('Duplicate timestamps in historical cloud features.')
        df=df.sort_values('timestamp_utc').reset_index(drop=True)
        days=os.getenv('AGENTWEATHER_TRAINING_DAYS','').strip()
        if days:
            if not days.isdigit() or not 30<=int(days)<=366:
                raise StoreError('AGENTWEATHER_TRAINING_DAYS must be between 30 and 366.')
            cutoff=df.timestamp_utc.max()-pd.Timedelta(hours=int(days)*24-1)
            df=df.loc[df.timestamp_utc>=cutoff].reset_index(drop=True)
        return df

    def write_forecasts(self,records):
        frame = pd.DataFrame(records).copy()
        if not frame.empty:
            frame['record_type']='forecast'
            if 'issued_at' in frame and 'event_time' not in frame:
                frame=frame.rename(columns={'issued_at':'event_time'})
            if 'record_id' not in frame:
                frame['record_id']=[stable_id('forecast',r['city'],r['run_id'],r['valid_at'],r['metric'],r.get('model_version')) for r in frame.to_dict('records')]
        return self.write('forecast_ledger',frame)

    def write_agent_logs(self,name,records):
        if name not in ('agent_decision_log','agent_call_log','agent_failure_log','drift_log','weather_alerts','weather_reports','model_evaluation','ingestion_failure_log'):
            raise StoreError('Unsupported event log.')
        # Callers must assign a unique stable record_id for every actual attempt/decision.
        return self.write(name,pd.DataFrame(records))

    def save_state(self,*,city,run_id,saved_at,state,checkpoint_id):
        return self.write('forecast_ledger',[{'record_id':stable_id('state',city,run_id,checkpoint_id),'city':city,'run_id':run_id,'record_type':'state','event_time':saved_at,'status':'saved','state_json':redact(json.dumps(state,allow_nan=False,ensure_ascii=False))}])

    def load_latest_state(self,city):
        # Do not hide a cloud outage as an empty state. Only missing group is empty.
        with quiet_sdk():
            groups = self.fs.get_feature_groups()
        if not any(g.name=='forecast_ledger' and g.version==self.version for g in groups):
            return None
        frame = self.read('forecast_ledger')
        states = frame.loc[frame.city.eq(city)&frame.record_type.eq('state')].copy()
        if states.empty:
            return None
        states['event_time']=pd.to_datetime(states.event_time,utc=True,errors='raise')
        latest = states.sort_values(['event_time','record_id']).iloc[-1]
        return json.loads(latest.state_json)
