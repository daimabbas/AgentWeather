"""Build the allowlisted public dashboard snapshot from Hopsworks, never train/write.
Run in a trusted Linux GitHub Actions job. Publish only the output JSON.
"""
import argparse
import json
import os
from pathlib import Path

import pandas as pd
import requests

from dashboard import data_access as d
from dashboard.snapshot import TABLE_COLUMNS, EXP_COLUMNS, LIMITS, SCHEMA, MAX_BYTES, decode


def pack(frame, columns, limit):
    frame=frame.loc[:,[c for c in columns if c in frame]].head(limit).copy()
    # Pandas handles NaN as JSON null; no object repr or index published.
    encoded=json.loads(frame.to_json(orient='split',date_format='iso',date_unit='ms',index=False,double_precision=12))
    return encoded


def sort_recent(frame, col='logged_at'):
    if col not in frame: return frame.copy()
    f=frame.copy();f[col]=d.dt(f[col]);return f.sort_values(col,ascending=False)


def latest_hourly():
    """Do not call an old forecast current after a newer failed hourly workflow."""
    repo=os.getenv('GITHUB_REPOSITORY','');token=os.getenv('GITHUB_TOKEN','')
    if not repo or not token: return None
    try:
        response=requests.get(f'https://api.github.com/repos/{repo}/actions/workflows/hourly.yml/runs',
            headers={'Authorization':'Bearer '+token,'Accept':'application/vnd.github+json'},
            params={'branch':os.getenv('AGENTWEATHER_DEFAULT_BRANCH','main'),'status':'completed','per_page':10},
            timeout=(5,10))
        response.raise_for_status()
        for run in response.json()['workflow_runs']:
            if run.get('conclusion') not in ('skipped','neutral'):
                return {'conclusion':run.get('conclusion'),'started_at':run.get('updated_at') or run.get('run_started_at') or run['created_at']}
    except Exception:
        return None
    return None


def publish_data(city,version,tables,errors,active,explanations,*,now=None,previous=None,hourly=None):
    now=d.as_utc(now if now is not None else pd.Timestamp.now(tz='UTC'))
    tables=dict(tables);errors=dict(errors);previous=previous or {}
    if previous.get('city')!=city or str(previous.get('storage_version'))!=str(version):previous={}
    old_tables=previous.get('tables',{}); old_times=previous.get('group_times',{})
    payload=dict(schema=SCHEMA,city=city,storage_version=int(version),published_at=now.isoformat(),
                 attribution='OpenWeather; AQICN/WAQI (NED Main Campus); Open-Meteo https://open-meteo.com/; ERA5 (ECMWF/Copernicus); CAMS. Historical EDA contains cleaned, projected modeled estimates only, licensed CC BY 4.0 https://creativecommons.org/licenses/by/4.0/. Model forecasts are derived estimates.',
                 tables={},errors=errors,group_times={},active=active,explanations=pack(explanations,EXP_COLUMNS,10000),forecast_verification={})
    # Select against the full private ledger before projecting or truncating it.
    forecast=d.select_forecast(tables.get('forecast_ledger',pd.DataFrame()),tables.get('agent_decision_log',pd.DataFrame()),now,
                                decision_read_ok='agent_decision_log' in tables and 'agent_decision_log' not in errors)
    run=forecast['run_id']
    verified=not forecast['frame'].empty
    verification=dict(verified=verified,run_id=run,fresh_at_publish=bool(forecast['fresh']),reason=forecast['reason'])
    if verified and hourly and hourly.get('conclusion')!='success':
        try:
            if d.as_utc(hourly['started_at'])>=forecast['issued_at']-pd.Timedelta(minutes=2):
                verification.update(fresh_at_publish=False,reason='A newer hourly pipeline did not succeed; showing last verified forecast only.')
        except Exception:
            verification.update(fresh_at_publish=False,reason='Latest hourly pipeline status is uncertain.')
    if os.getenv('AGENTWEATHER_HOURLY_RESULT') in ('failure','cancelled','timed_out','action_required','startup_failure'):
        verification.update(fresh_at_publish=False,reason='Latest hourly pipeline did not succeed; showing last verified forecast only.')
    if 'forecast_ledger' in tables:
        payload['tables']['forecast_ledger']=pack(forecast['frame'],TABLE_COLUMNS['forecast_ledger'],192)
        payload['group_times']['forecast_ledger']=now.isoformat()
    if not verified and ('forecast_ledger' in errors or 'agent_decision_log' in errors) and previous.get('forecast_verification',{}).get('verified'):
        if 'forecast_ledger' in old_tables:
            payload['tables']['forecast_ledger']=old_tables['forecast_ledger']
            payload['group_times']['forecast_ledger']=old_times.get('forecast_ledger',previous.get('published_at'))
            verification=dict(previous['forecast_verification'],fresh_at_publish=False,reason='Cloud forecast verification unavailable; showing last published verified issue only.')
            run=verification['run_id']
    payload['forecast_verification']=verification
    for name,columns in TABLE_COLUMNS.items():
        if name=='forecast_ledger': continue
        if name not in tables:
            if name in old_tables:
                payload['tables'][name]=old_tables[name];payload['group_times'][name]=old_times.get(name,previous.get('published_at'))
                errors.setdefault(name,'Cloud read unavailable; showing previous snapshot')
            continue
        f=tables[name]
        if name=='weather_features':
            # A second source gate protects the public snapshot even if a caller
            # passes a raw cloud frame instead of the projected EDA frame.
            if {'dataset','weather_source','air_source'}.issubset(f.columns):
                f=f.loc[f.dataset.eq(d.HISTORICAL)&f.weather_source.eq('open_meteo_era5')&f.air_source.eq('open_meteo_cams_global')]
            f=sort_recent(f,'timestamp_utc').drop_duplicates('timestamp_utc') if 'timestamp_utc' in f else f.iloc[:0]
        elif name=='model_evaluation':
            f,_=d.latest_eval(f,active)
        else:
            f=sort_recent(f)
            if name in ('agent_decision_log','weather_alerts') and run and 'run_id' in f:
                # Retain selected run evidence even if the recent log cap is hit.
                f=pd.concat([f.loc[f.run_id.eq(run)],f.loc[~f.run_id.eq(run)]],ignore_index=True)
        payload['tables'][name]=pack(f,columns,LIMITS[name]);payload['group_times'][name]=now.isoformat()
    if 'registry' in errors and previous.get('active') and not active:
        payload['active']=previous['active'];payload['explanations']=previous['explanations']
    # Never claim current alerts from an older fallback table.
    if 'agent_decision_log' in errors or 'forecast_ledger' in errors:
        verification.update(fresh_at_publish=False,reason='Forecast ledger or decision log unavailable; showing last verified issue only.')
    return payload


def build(city,version,previous=None):
    # One connection, each table once. The dashboard's verified projection
    # excludes raw station readings and all 132 engineered columns from EDA.
    tables={};errors={};active=None;exp=pd.DataFrame()
    names=list(dict.fromkeys(g for gs in d.GROUPS.values() for g in gs))
    try:
        store,registry,groups=d._connect()
        if int(store.version)!=int(version): raise ValueError('storage mismatch')
    except Exception:
        errors['connection']='Hopsworks read unavailable'
        errors.update({n:'Cloud read unavailable' for n in names});errors['registry']='Cloud read unavailable'
    else:
        for name in names:
            print(f'[READ] {name}',flush=True)
            if name not in groups:
                errors[name]='Group not created yet';continue
            try:
                tables[name]=d._read_group(store,name,city)
                print(f'[OK] {name}: {len(tables[name]):,} rows read',flush=True)
            except Exception as exc:
                errors[name]=type(exc).__name__
                print(f'[WARN] {name}: {errors[name]}',flush=True)
        try:
            result=d._read_registry(registry,d.cache_scope(city),city)
            active=result['active'];exp=result['explanations']
            if result['explanation_error']:errors['registry']=result['explanation_error']
        except Exception as exc: errors['registry']=type(exc).__name__
    return publish_data(city,version,tables,errors,active,exp,previous=previous,hourly=latest_hourly())


def main():
    from agentweather.config import location
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--previous');args=p.parse_args()
    city,*_=location();version=int(os.getenv('AGENTWEATHER_STORAGE_VERSION','2'))
    prev=None
    if args.previous and Path(args.previous).is_file():
        try:
            raw=Path(args.previous).read_bytes()
            if len(raw)<=MAX_BYTES:
                candidate=json.loads(raw);decode(candidate,city,version);prev=candidate
        except Exception:pass
    payload=build(city,version,prev)
    # Validate exact published format and reject known secrets before git sees it.
    decode(payload,city,version)
    text=json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    for name in ('HOPSWORKS_API_KEY','OPENWEATHER_API_KEY','AQICN_TOKEN','GROQ_API_KEY','GITHUB_TOKEN'):
        value=os.getenv(name,'')
        if value and len(value)>=8 and value in text: raise SystemExit('[FAIL] Secret detected; publication refused.')
    if len(text.encode('utf-8'))>MAX_BYTES:raise SystemExit('[FAIL] Snapshot exceeds size limit.')
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(text,encoding='utf-8')
    print(f'[READY] Public snapshot: {out.stat().st_size:,} bytes; verified forecasts: {len(payload["tables"].get("forecast_ledger",{}).get("data",[]))}; read warnings: {len(payload["errors"])}',flush=True)
    if 'connection' in payload['errors']: print('[WARN] Cloud unavailable; snapshot retains prior data if available.',flush=True)

if __name__=='__main__':main()
