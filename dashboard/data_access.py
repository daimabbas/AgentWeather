"""Read-only, source-labelled dashboard views for Steps 11–18.
No live API requests, forecast generation, training or feature-store writes.
"""
import json
import os
import time
import hashlib
from collections import OrderedDict
from copy import deepcopy
from threading import RLock
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = {
    'temperature_c': ('Temperature', '°C'),
    'aqi': ('Air quality (US AQI estimate)', 'index'),
    'precipitation_mm': ('Hourly precipitation', 'mm'),
    'rain_probability': ('Rain probability', '%'),
    'humidity_pct': ('Relative humidity', '%'),
    'uv_index': ('UV Index', 'index'),
    'wind_speed_ms': ('Wind speed', 'm/s'),
    'wind_direction_deg': ('Wind direction', '°'),
}
HISTORICAL = 'historical_model_estimates'
GROUPS = {
    'Overview': ('forecast_ledger', 'agent_decision_log', 'weather_reports', 'weather_alerts'),
    '24-hour forecasts': ('forecast_ledger', 'agent_decision_log'),
    'Agent activity': ('forecast_ledger', 'agent_decision_log', 'weather_alerts', 'agent_call_log'),
    'Historical EDA': ('weather_features',),
    'Model performance': ('model_evaluation',),
    'Explainability': ('model_evaluation',),
    'Drift monitoring': ('drift_log',),
    'Failures': ('agent_failure_log', 'ingestion_failure_log', 'agent_call_log'),
}
# Public dashboard uses an explicit allowlist. Full prompts, responses, state
# snapshots and sensitive diagnostics stay in private Hopsworks storage.
PUBLIC_COLUMNS = {
    'agent_decision_log': ('logged_at','agent_name','decision','status','run_id'),
    'agent_call_log': ('logged_at','agent_name','model','latency_ms','status','fallback_used','attempt_number'),
    'agent_failure_log': ('logged_at','agent_name','error_type','status','fallback','outcome'),
    'ingestion_failure_log': ('logged_at','source','error_type','status'),
    'drift_log': ('logged_at','metric','drift_type','model_name','model_version','score','threshold','sample_count','horizon_hours','status','action'),
    'model_evaluation': ('logged_at','run_id','metric','model_name','model_version','split','horizon_hours','rmse','mae','r2','brier','angular_mae','sample_count','selected','primary_score'),
}
SDK_LOCK = RLock()


def dt(values):
    return pd.to_datetime(values, utc=True, errors='coerce', format='mixed')


def as_utc(value):
    return pd.Timestamp(value).tz_convert('UTC') if pd.Timestamp(value).tzinfo else pd.Timestamp(value).tz_localize('UTC')


def public_table(group, frame):
    """Return only safe structured fields; never expose free-text diagnostics."""
    allowed = PUBLIC_COLUMNS[group]
    out = frame.loc[:, [c for c in allowed if c in frame]].copy()
    if 'logged_at' in out:
        out['logged_at'] = dt(out['logged_at'])
        out = out.sort_values('logged_at', ascending=False)
    return out


# Shared, process-local read cache. The forecast ledger and decision log are
# refreshed as one unit so different pages use the same verification evidence.
CACHE_LOCK = RLock()
CACHE = OrderedDict()
CACHE_MAX = 64
LIVE_TTL = 300
HISTORY_TTL = 1800
ERROR_TTL = 15
BUNDLE_TTL = 3600
CORE = ('forecast_ledger', 'agent_decision_log')


def cache_scope(city):
    # Separate projects, credentials, storage versions and cities. Do not put
    # credentials in cache keys, logs, or returned data.
    fingerprint = hashlib.sha256(os.getenv('HOPSWORKS_API_KEY', '').encode()).hexdigest()
    return (city, os.getenv('HOPSWORKS_HOST', ''), os.getenv('HOPSWORKS_PROJECT', ''),
            os.getenv('AGENTWEATHER_STORAGE_VERSION', '1'), fingerprint)


def cache_get(key):
    with CACHE_LOCK:
        entry = CACHE.get(key)
        if entry is None:
            return None
        expires, value = entry
        if time.monotonic() >= expires:
            CACHE.pop(key, None)
            return None
        CACHE.move_to_end(key)
        return deepcopy(value)


def cache_put(key, value, ttl):
    with CACHE_LOCK:
        CACHE[key] = (time.monotonic() + ttl, deepcopy(value))
        CACHE.move_to_end(key)
        while len(CACHE) > CACHE_MAX:
            CACHE.popitem(last=False)


def clear_read_cache():
    """For tests or operator-controlled invalidation, never changes cloud data."""
    with CACHE_LOCK:
        CACHE.clear()


def page_units(page):
    groups = GROUPS[page]
    units = []
    if any(g in CORE for g in groups):
        units.append(CORE)
    units.extend((g,) for g in groups if g not in CORE)
    if page in ('Model performance', 'Explainability'):
        units.append(('registry',))
    return units


def page_cached(page, city):
    # Avoid copying cached DataFrames merely to decide whether to show a spinner.
    scope = cache_scope(city)
    with CACHE_LOCK:
        now = time.monotonic()
        return all((scope, u) in CACHE and CACHE[(scope, u)][0] > now
                   for u in page_units(page))


def _connect():
    from agentweather.models.registry import connect_registry
    from agentweather.data.store import quiet_sdk
    store, registry = connect_registry()
    with quiet_sdk():
        groups = {g.name for g in store.fs.get_feature_groups() if int(g.version) == store.version}
    return store, registry, groups


def _history_columns():
    return ['timestamp_utc', *['raw_'+m for m in METRICS if m != 'rain_probability']]


def _read_group(store, group, city):
    if group == 'weather_features':
        # EDA only needs a few raw modeled columns, not 132 engineered inputs.
        # Use server projection when supported; keep the proven read path as
        # fallback for SDKs / query services that cannot project Delta tables.
        from agentweather.data.store import quiet_sdk
        cols = ['city', 'dataset', 'weather_source', 'air_source', *_history_columns()]
        if getattr(store, 'uses_trino', False) is True:
            frame = store.read_trino(group, cols)
        else:
            try:
                with quiet_sdk():
                    fg = store.fs.get_feature_group(name=group, version=store.version)
                    frame = fg.select(cols).read(dataframe_type='pandas')
                if not set(cols).issubset(frame.columns):
                    raise ValueError('Projected historical schema incomplete')
            except Exception:
                frame = store.read(group)
    else:
        frame = store.read(group)
    if 'city' not in frame:
        raise ValueError('City column missing')
    frame = frame.loc[frame.city.eq(city)].copy()
    if group == 'weather_features':
        frame = frame.loc[frame.dataset.eq(HISTORICAL) & frame.weather_source.eq('open_meteo_era5') & frame.air_source.eq('open_meteo_cams_global')]
        frame = frame.loc[:, _history_columns()].copy()
    elif group in PUBLIC_COLUMNS:
        frame = public_table(group, frame)
    return frame


def _read_registry(registry, scope, city):
    from agentweather.models.registry import versions
    from agentweather.data.store import quiet_sdk
    models = versions(registry, 'agentweather_champions')
    if not models:
        raise ValueError('No active registry manifest')
    model = max(models, key=lambda x: int(x.version))
    key = (scope, ('registry_bundle', int(model.version)))
    cached = cache_get(key)
    if cached is not None:
        return cached
    with quiet_sdk():
        path = Path(model.download())
    active = json.loads((path/'champion_manifest.json').read_text(encoding='utf-8'))
    if active.get('city') != city or active.get('status') != 'registered':
        raise ValueError('Wrong city or unregistered manifest')
    result = {'active': {'run_id':active['run_id'], 'version':int(model.version),
                         'champions': {k:{'model_name':v['model_name'],'model_version':v['model_version']}
                                       for k,v in active['champions'].items()},
                         'created_at':active.get('created_at','')},
              'explanations': pd.DataFrame(), 'explanation_error': None}
    try:
        exp = pd.read_csv(path/'explanations'/'model_explanations.csv')
        result['explanations'] = exp[['model_name','method','metric','horizon_hours','feature','importance']].copy()
    except Exception as exc:
        # Missing explanations must not hide a valid champion manifest.
        result['explanation_error'] = type(exc).__name__
    cache_put(key, result, BUNDLE_TTL if not result['explanation_error'] else ERROR_TTL)
    return result


def _fetch_unit(unit, store, registry, groups, scope, city):
    out = {'tables': {}, 'errors': {}, 'active': None, 'explanations': pd.DataFrame(),
           'explanation_error': None}
    if unit == ('registry',):
        try:
            out.update(_read_registry(registry, scope, city))
        except Exception as exc:
            out['errors']['registry'] = type(exc).__name__
    else:
        for group in unit:
            if group not in groups:
                out['errors'][group] = 'Group not created yet'
                continue
            try:
                out['tables'][group] = _read_group(store, group, city)
            except Exception as exc:
                out['errors'][group] = type(exc).__name__
    out['fetched_at'] = pd.Timestamp.now(tz='UTC').isoformat()
    return out


def load_cloud(page, city):
    """Fetch only uncached data needed by this page; no model or cloud writes."""
    scope = cache_scope(city)
    units = page_units(page)
    pieces = {unit: cache_get((scope, unit)) for unit in units}
    was_cached = all(value is not None for value in pieces.values())
    connection_error = None
    if not was_cached:
        # A fully cached page never waits for a different session's SDK call.
        # Keep SDK calls serialized; the client has process-global internals.
        with SDK_LOCK:
            missing = [unit for unit in units if pieces[unit] is None]
            for unit in missing:
                pieces[unit] = cache_get((scope, unit))
            missing = [unit for unit in missing if pieces[unit] is None]
            if missing:
                try:
                    store, registry, groups = _connect()
                except Exception as exc:
                    connection_error = type(exc).__name__
                else:
                    for unit in missing:
                        part = _fetch_unit(unit, store, registry, groups, scope, city)
                        pieces[unit] = part
                        ttl = HISTORY_TTL if unit == ('weather_features',) else LIVE_TTL
                        if part['errors'] or part['explanation_error']:
                            ttl = ERROR_TTL
                        cache_put((scope, unit), part, ttl)
    out = {'tables': {}, 'errors': {}, 'active': None, 'explanations': pd.DataFrame(),
           'cache_hit': was_cached, 'fetched_at': None}
    times = []
    for unit, part in pieces.items():
        if part is None:
            for group in unit:
                out['errors'][group] = 'Cloud read unavailable'
            continue
        out['tables'].update(part['tables'])
        out['errors'].update(part['errors'])
        if unit == ('registry',):
            out['active'] = part['active']
            if page == 'Explainability':
                out['explanations'] = part['explanations']
                if part['explanation_error']:
                    out['errors']['registry'] = part['explanation_error']
        times.append(part['fetched_at'])
    if connection_error:
        out['errors']['connection'] = connection_error
    # Use oldest relevant retrieval time, never pretend a cache hit is a fresh read.
    out['fetched_at'] = min(times) if times else None
    return out


def valid_batch(frame):
    """Validate a single issue: exactly eight metrics, each of 24 horizons."""
    needed = {'metric','valid_at','event_time','data_cutoff','horizon_hours','prediction','run_id','model_name','model_version','status'}
    if not needed.issubset(frame.columns) or len(frame) != 192:
        return None
    x = frame.copy()
    for c in ('valid_at','event_time','data_cutoff'):
        x[c] = dt(x[c])
        if x[c].isna().any(): return None
    for c in ('horizon_hours','prediction'):
        x[c] = pd.to_numeric(x[c], errors='coerce')
        if not np.isfinite(x[c]).all(): return None
    if set(x.metric) != set(METRICS) or x.duplicated(['metric','horizon_hours']).any(): return None
    if x.event_time.nunique() != 1 or x.data_cutoff.nunique() != 1: return None
    origin=x.data_cutoff.iloc[0]; issued=x.event_time.iloc[0]
    if not origin <= issued < origin+pd.Timedelta(hours=1): return None
    for metric,g in x.groupby('metric'):
        if set(g.horizon_hours) != set(range(1,25)): return None
        if not g.valid_at.eq(origin+pd.to_timedelta(g.horizon_hours,unit='h')).all(): return None
        v=g.prediction
        lo,hi = {'temperature_c':(-100,70),'humidity_pct':(0,100),'rain_probability':(0,1),'wind_direction_deg':(0,360)}.get(metric,(0,np.inf))
        if ((v<lo)|(v>hi)).any() or (metric=='wind_direction_deg' and (v>=360).any()): return None
    return x.sort_values(['horizon_hours','metric'])


def select_forecast(ledger, decisions, now=None, decision_read_ok=True):
    """Only a complete read-back-confirmed run may be labelled fresh.

    A newer known attempt, failed forecast or partial write demotes the last
    verified batch. An unavailable decision log cannot prove freshness.
    """
    now=as_utc(now if now is not None else pd.Timestamp.now(tz='UTC'))
    result={'frame':pd.DataFrame(),'fresh':False,'reason':'No verified forecast available','run_id':None,'issued_at':None,'origin':None}
    if ledger.empty or not {'record_type','run_id','event_time'}.issubset(ledger): return result
    l=ledger.copy();l['event_time']=dt(l.event_time)
    l=l.loc[l.event_time.notna() & l.event_time.le(now+pd.Timedelta(minutes=2))]
    decisions=decisions.copy()
    if {'agent_name','decision','run_id','logged_at'}.issubset(decisions):
        decisions=decisions.loc[decisions.agent_name.eq('Forecast Agent')].copy()
        decisions['logged_at']=dt(decisions.logged_at)
        decisions=decisions.loc[decisions.logged_at.notna() & decisions.logged_at.le(now+pd.Timedelta(minutes=2))]
    else: decisions=pd.DataFrame(columns=['run_id','decision','logged_at'])
    confirmed=set(decisions.loc[decisions.decision.eq('forecast_saved'),'run_id'])
    # Checkpoints also prove the forecast node returned after its readback.
    states=l.loc[l.record_type.eq('state')]
    for r in states.to_dict('records'):
        try:
            s=json.loads(r.get('state_json') or '{}')
            if s.get('forecast_run_id')==r['run_id'] and s.get('forecast_rows')==192 and s.get('forecast_status') not in (None,'failed'):
                confirmed.add(r['run_id'])
        except (ValueError,TypeError,AttributeError): pass
    f=l.loc[l.record_type.eq('forecast')]
    if f.empty:return result
    latest=f.groupby('run_id').event_time.max().sort_values(ascending=False)
    for run,stamp in latest.items():
        if run not in confirmed: continue
        batch=valid_batch(f.loc[f.run_id.eq(run)])
        if batch is None:continue
        origin=batch.data_cutoff.iloc[0]; issued=batch.event_time.iloc[0]
        result.update(frame=batch,run_id=run,issued_at=issued,origin=origin)
        newer=decisions.loc[decisions.logged_at.ge(issued) & (~decisions.run_id.eq(run) | decisions.decision.eq('forecast_failed'))]
        later_partial=bool((f.event_time.gt(issued)&~f.run_id.eq(run)).any())
        later_state=bool((states.event_time.gt(issued)&~states.run_id.eq(run)).any())
        if not decision_read_ok:
            result['reason']='Decision log unavailable; current status cannot be verified.'
        elif not newer.empty or later_partial or later_state:
            result['reason']='A newer or failed forecast attempt exists; showing last verified batch only.'
        elif now-origin>pd.Timedelta(hours=2) or now>batch.valid_at.max():
            result['reason']='Forecast is stale; showing last verified batch only.'
        elif now<issued-pd.Timedelta(minutes=2):
            result['reason']='Forecast issue time is in the future; check timestamps.'
        else:
            result.update(fresh=True,reason='Latest verified experimental forecast; cloud failures may prevent newer failure logs.')
        return result
    return result


def historical_frame(frame):
    """EDA on historical modeled values only; derive rain event, not probability."""
    if frame.empty or 'timestamp_utc' not in frame:return pd.DataFrame()
    f=pd.DataFrame({'timestamp':dt(frame.timestamp_utc)})
    for metric in METRICS:
        if metric=='rain_probability':continue
        f[metric]=pd.to_numeric(frame.get('raw_'+metric,pd.Series(np.nan,index=frame.index)),errors='coerce').replace([np.inf,-np.inf],np.nan)
    p=f.precipitation_mm
    f['rain_event']=np.where(p.notna(),(p>=0.1).astype(float),np.nan)
    return f.dropna(subset=['timestamp']).sort_values('timestamp').drop_duplicates('timestamp')


def circular_mean(values):
    a=pd.to_numeric(pd.Series(values),errors='coerce').dropna().to_numpy()
    if not len(a):return np.nan
    z=np.exp(1j*np.deg2rad(a)).mean()
    if abs(z)<1e-9:return np.nan
    return float(np.angle(z,deg=True)%360)


def latest_eval(frame,active):
    if frame.empty or 'run_id' not in frame:return frame,None
    if active is not None:
        run=active['run_id']
    else:
        run=frame.sort_values('logged_at').iloc[-1].run_id
    return frame.loc[frame.run_id.eq(run)].copy(),run
