"""Public, bounded snapshot reader. Never imports or connects to Hopsworks.
The publishing workflow is the only cloud reader. The dashboard keeps a last
known snapshot in process memory; unavailable or expired data is not current.
"""
import json
import os
import time
from threading import Lock

import pandas as pd
import requests

from dashboard.data_access import GROUPS, PUBLIC_COLUMNS, _history_columns, valid_batch, as_utc

URL = 'https://raw.githubusercontent.com/daimabbas/AgentWeather/dashboard-data/snapshot.json'
SCHEMA = 1
MAX_BYTES = 8 * 1024 * 1024
TTL = 60
ERROR_TTL = 20
MAX_AGE = pd.Timedelta(minutes=90)
TABLE_COLUMNS = {
    **PUBLIC_COLUMNS,
    'forecast_ledger': ('record_type','run_id','event_time','data_cutoff','valid_at','horizon_hours','metric','prediction','model_name','model_version','status'),
    'weather_alerts': ('run_id','logged_at','valid_at','expires_at','metric','severity','prediction','threshold','general_public','sensitive_groups','outdoor_workers'),
    'weather_reports': ('logged_at','forecast_run_id','report_text','method'),
    'weather_features': tuple(_history_columns()),
}
EXP_COLUMNS = ('model_name','method','metric','horizon_hours','feature','importance')
LIMITS = {'forecast_ledger':192,'weather_features':4320,'agent_decision_log':2500,
          'weather_alerts':500,'weather_reports':20,'agent_call_log':1000,
          'agent_failure_log':1000,'ingestion_failure_log':1000,'drift_log':2500,
          'model_evaluation':5000}
_CACHE = {}
_LOCK = Lock()
_REFRESH = Lock()


def empty_data(message):
    return dict(tables={},errors={'snapshot':message},active=None,explanations=pd.DataFrame(),
                fetched_at=None,cache_hit=False,forecast_verification={},snapshot_available=False,
                transport_ok=False,group_times={},snapshot_note=message)


def frame_from(obj, columns, maximum):
    if not isinstance(obj, dict) or set(obj) != {'columns','data'}:
        raise ValueError('invalid table format')
    cols, rows = obj['columns'], obj['data']
    if not isinstance(cols,list) or len(cols)!=len(set(cols)) or not set(cols).issubset(columns):
        raise ValueError('unexpected table columns')
    if not isinstance(rows,list) or len(rows)>maximum or any(not isinstance(r,list) or len(r)!=len(cols) for r in rows):
        raise ValueError('invalid table rows')
    if any(isinstance(v,(list,dict)) for r in rows for v in r):
        raise ValueError('invalid nested value')
    f=pd.DataFrame(rows,columns=cols)
    for c in ('logged_at','event_time','valid_at','expires_at','data_cutoff','timestamp_utc'):
        if c in f: f[c]=pd.to_datetime(f[c],utc=True,errors='coerce',format='mixed')
    return f


def decode(payload, city, version):
    if not isinstance(payload,dict) or payload.get('schema')!=SCHEMA or payload.get('city')!=city or str(payload.get('storage_version'))!=str(version):
        raise ValueError('snapshot city/storage/schema mismatch')
    stamp=as_utc(payload['published_at'])
    if pd.isna(stamp) or stamp>pd.Timestamp.now(tz='UTC')+pd.Timedelta(minutes=2):
        raise ValueError('invalid publication timestamp')
    raw=payload['tables']
    if not isinstance(raw,dict) or not set(raw).issubset(TABLE_COLUMNS):
        raise ValueError('unexpected tables')
    tables={name:frame_from(obj,TABLE_COLUMNS[name],LIMITS[name]) for name,obj in raw.items()}
    exp=frame_from(payload['explanations'],EXP_COLUMNS,10000)
    active=payload.get('active')
    if active is not None:
        if not isinstance(active,dict) or set(active)!={'run_id','version','champions','created_at'}:
            raise ValueError('invalid active manifest')
        if not isinstance(active['champions'],dict) or any(not isinstance(v,dict) or set(v)!={'model_name','model_version'} for v in active['champions'].values()):
            raise ValueError('invalid champion references')
    errors=payload.get('errors',{})
    if not isinstance(errors,dict) or not set(errors).issubset(set(TABLE_COLUMNS)|{'registry','connection','pipeline'}):
        raise ValueError('invalid error metadata')
    if any(not isinstance(v,str) or len(v)>200 for v in errors.values()):
        raise ValueError('invalid error description')
    verification=payload.get('forecast_verification',{})
    if not isinstance(verification,dict): raise ValueError('invalid verification')
    group_times=payload.get('group_times',{})
    if not isinstance(group_times,dict): raise ValueError('invalid group times')
    return dict(tables=tables,errors=errors.copy(),active=active,explanations=exp,
                fetched_at=stamp.isoformat(),forecast_verification=verification,
                group_times=group_times,snapshot_available=True,cache_hit=False,transport_ok=True,
                snapshot_note='Published dashboard snapshot')


def download():
    # Read a small public JSON over HTTPS, not a database connection. No credentials.
    started=time.monotonic()
    with requests.get(URL,timeout=(2,3),stream=True,allow_redirects=False,
                      headers={'Accept':'application/json'}) as response:
        if response.status_code!=200: raise ValueError('snapshot unavailable')
        if int(response.headers.get('Content-Length','0'))>MAX_BYTES: raise ValueError('snapshot too large')
        data=bytearray()
        for chunk in response.iter_content(65536):
            data.extend(chunk)
            if len(data)>MAX_BYTES or time.monotonic()-started>5: raise ValueError('snapshot size or transfer limit')
    return json.loads(data)


def _view(entry, cached):
    # Shared tables are treated as immutable. The existing dashboard copies
    # frames before mutation; clone only the small dict wrapper here.
    result=dict(entry['data'])
    result['errors']=dict(result['errors']); result['tables']=dict(result['tables'])
    result['cache_hit']=cached
    return result


def load_snapshot(city, version=None, fetch=download):
    version=str(version or os.getenv('AGENTWEATHER_STORAGE_VERSION','2'))
    key=(city,version)
    now=time.monotonic()
    with _LOCK:
        entry=_CACHE.get(key)
        if entry and entry['expires']>now: return _view(entry,True)
    # If another session is refreshing, use the last snapshot immediately.
    if entry and not _REFRESH.acquire(blocking=False):
        result=_view(entry,True); result['transport_ok']=False
        result['snapshot_note']='Snapshot refresh in progress; showing last downloaded data.'
        return result
    if not entry: _REFRESH.acquire()
    try:
        with _LOCK:
            entry=_CACHE.get(key)
            if entry and entry['expires']>time.monotonic(): return _view(entry,True)
        try:
            value=decode(fetch(),city,version)
            # A CDN may temporarily serve a previous publication. Never roll back.
            if entry and entry['data']['fetched_at'] and as_utc(value['fetched_at'])<as_utc(entry['data']['fetched_at']):
                raise ValueError('older publication')
            ttl=TTL
        except Exception:
            value=_view(entry,True) if entry else empty_data('Snapshot not available yet. Run the dashboard snapshot publisher in GitHub Actions.')
            value['transport_ok']=False
            value['snapshot_note']='Snapshot refresh unavailable; showing last downloaded data.' if value['snapshot_available'] else value['snapshot_note']
            ttl=ERROR_TTL
        entry={'data':value,'expires':time.monotonic()+ttl}
        with _LOCK: _CACHE[key]=entry
        return _view(entry,False)
    finally:
        _REFRESH.release()


def clear_snapshot_cache():
    with _LOCK: _CACHE.clear()


def forecast_from_snapshot(data, now=None):
    """Revalidate the publisher's selected batch; never fabricate confirmations."""
    now=as_utc(now if now is not None else pd.Timestamp.now(tz='UTC'))
    result=dict(frame=pd.DataFrame(),fresh=False,reason='No verified forecast available in the published snapshot.',run_id=None,issued_at=None,origin=None)
    f=data['tables'].get('forecast_ledger',pd.DataFrame())
    verification=data.get('forecast_verification',{})
    if f.empty or not verification.get('verified'): return result
    batch=valid_batch(f)
    if batch is None or batch.run_id.nunique()!=1 or batch.run_id.iloc[0]!=verification.get('run_id'): return result
    origin=batch.data_cutoff.iloc[0]; issued=batch.event_time.iloc[0]
    result.update(frame=batch,run_id=batch.run_id.iloc[0],issued_at=issued,origin=origin)
    if not data.get('transport_ok'):
        result['reason']='Snapshot refresh unavailable; showing last verified forecast only.'
    elif now-as_utc(data['fetched_at'])>MAX_AGE:
        result['reason']='Published snapshot is old; showing last verified forecast only.'
    elif not verification.get('fresh_at_publish') or 'agent_decision_log' in data['errors'] or 'forecast_ledger' in data['errors']:
        result['reason']=verification.get('reason','Current forecast status could not be verified.')
    elif now-origin>pd.Timedelta(hours=2) or now>batch.valid_at.max() or now<issued-pd.Timedelta(minutes=2):
        result['reason']='Forecast is stale or its timestamp is invalid; showing last verified forecast only.'
    else:
        result.update(fresh=True,reason='Verified experimental forecast as of the published snapshot; not a live database query.')
    return result
