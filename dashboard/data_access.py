"""Read-only, source-labelled dashboard views for Steps 11–18.
No live API requests, forecast generation, training or feature-store writes.
"""
import json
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


def load_cloud(page, city):
    from agentweather.models.registry import connect_registry, versions
    from agentweather.data.store import quiet_sdk
    out = {'tables': {}, 'errors': {}, 'active': None, 'explanations': pd.DataFrame(),
           'fetched_at': pd.Timestamp.now(tz='UTC').isoformat()}
    with SDK_LOCK:
        try:
            store, registry = connect_registry()
            with quiet_sdk():
                groups = {g.name for g in store.fs.get_feature_groups() if int(g.version) == store.version}
        except Exception as exc:
            out['errors']['connection'] = type(exc).__name__
            return out
        for group in GROUPS[page]:
            if group not in groups:
                out['errors'][group] = 'Group not created yet'
                continue
            try:
                frame = store.read(group)
                if 'city' not in frame:
                    raise ValueError('City column missing')
                frame = frame.loc[frame.city.eq(city)].copy()
                if group == 'weather_features':
                    # Do not publish station AQI readings or recent provider inputs.
                    frame = frame.loc[frame.dataset.eq(HISTORICAL) & frame.weather_source.eq('open_meteo_era5') & frame.air_source.eq('open_meteo_cams_global')]
                    keep = ['timestamp_utc', *['raw_'+m for m in METRICS if m != 'rain_probability']]
                    frame = frame.loc[:, keep].copy()
                elif group in PUBLIC_COLUMNS:
                    frame = public_table(group, frame)
                out['tables'][group] = frame
            except Exception as exc:
                out['errors'][group] = type(exc).__name__
        if page in ('Model performance','Explainability'):
            try:
                models = versions(registry, 'agentweather_champions')
                if not models:
                    out['errors']['registry'] = 'No active registry manifest'
                else:
                    m = max(models, key=lambda x: int(x.version))
                    with quiet_sdk():
                        path = Path(m.download())
                    active = json.loads((path/'champion_manifest.json').read_text(encoding='utf-8'))
                    if active.get('city') != city or active.get('status') != 'registered':
                        raise ValueError('Wrong city or unregistered manifest')
                    out['active'] = {'run_id':active['run_id'], 'version':int(m.version),
                                     'champions': {k:{'model_name':v['model_name'],'model_version':v['model_version']}
                                                   for k,v in active['champions'].items()},
                                     'created_at':active.get('created_at','')}
                    if page == 'Explainability':
                        exp = pd.read_csv(path/'explanations'/'model_explanations.csv')
                        out['explanations'] = exp[['model_name','method','metric','horizon_hours','feature','importance']].copy()
            except Exception as exc:
                out['errors']['registry'] = type(exc).__name__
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
