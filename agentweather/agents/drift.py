"""Step 17: distribution and realized-error monitoring; no LLM in decisions."""
import json
import os
import re
import numpy as np
import pandas as pd
import requests
from agentweather.agents.logging import AgentLog, now_utc
from agentweather.agents.ledger import checkpoint
from agentweather.collectors.recent import DATASET, WEATHER, AIR
from agentweather.data.features import RAIN_THRESHOLD_MM
from agentweather.data.store import StoreError, stable_id, safe_error
from agentweather.models.baseline import OUTPUTS, score
from agentweather.models.evaluate import primary
from agentweather.models.registry import latest_champions, download_model

PSI_THRESHOLD = .25
ERROR_RATIO = 1.5
MIN_SAMPLES = 24
PERSISTENCE = 3
COOLDOWN_HOURS = 24
WINDOW_DAYS = 30
MONITOR_HORIZON = 24


def psi(values, reference):
    """Training quantile bins, explicit out-of-range bins, 0.5 pseudocount."""
    v=np.asarray(values,dtype=float);v=v[np.isfinite(v)]
    edges=np.asarray(reference['edges'],dtype=float)
    counts=np.asarray(reference['counts'],dtype=float)
    if len(v)<MIN_SAMPLES or counts.sum()<MIN_SAMPLES:return None
    if len(counts)!=len(edges)+1 or not np.isfinite(edges).all() or (np.diff(edges)<=0).any() or not np.isfinite(counts).all() or (counts<0).any():
        raise StoreError('Invalid training reference bins.')
    live=np.histogram(v,bins=np.r_[-np.inf,edges,np.inf])[0].astype(float)
    a=(counts+.5)/(counts.sum()+.5*len(counts));b=(live+.5)/(live.sum()+.5*len(live))
    return float(np.sum((b-a)*np.log(b/a)))


def operational_rows(frame, city, now):
    f=frame.loc[frame.city.eq(city)&frame.dataset.eq(DATASET)&frame.weather_source.eq(WEATHER)&frame.air_source.eq(AIR)].copy()
    for c in ('timestamp_utc','as_of_utc'):f[c]=pd.to_datetime(f[c],utc=True,errors='coerce')
    # Only complete feature snapshots issued during their own origin hour.
    f=f.loc[f.complete_feature_vector.astype(str).str.lower().isin(['true','1']) & (f.as_of_utc>=f.timestamp_utc)&(f.as_of_utc<f.timestamp_utc+pd.Timedelta(hours=1))&(f.as_of_utc<=now)&(f.timestamp_utc>=now-pd.Timedelta(days=7))]
    return f.sort_values('as_of_utc').drop_duplicates('timestamp_utc',keep='first').tail(168)


def mature_forecasts(frame, city, entry, metric, now):
    f=frame.loc[frame.city.eq(city)&frame.record_type.eq('forecast')&frame.metric.eq(metric)&frame.model_name.eq(entry['model_name'])&frame.model_version.astype(str).eq(str(entry['model_version']))&pd.to_numeric(frame.horizon_hours,errors='coerce').eq(MONITOR_HORIZON)].copy()
    for c in ('event_time','valid_at','data_cutoff'):f[c]=pd.to_datetime(f[c],utc=True,errors='coerce')
    f=f.loc[(f.valid_at<=now)&(f.valid_at>=now-pd.Timedelta(days=WINDOW_DAYS))&(f.event_time<f.valid_at)&(f.event_time<=now)&(f.valid_at-f.data_cutoff==pd.Timedelta(hours=MONITOR_HORIZON))]
    return f.sort_values('event_time').drop_duplicates('valid_at',keep='first')


def paired_labels(forecasts, raw, metric, city, now, source):
    """Join distinct matured targets, using later observations/estimates only.

    Archive valid times must match exactly. Live feeds may be 15 minutes from
    the target (5 for precipitation), explicitly approximate cross-source labels.
    Operational forecast context is never used as a verifying observation.
    """
    column='precipitation_mm' if metric=='rain_probability' else metric
    if column not in raw:return np.array([]),np.array([])
    r=raw.loc[raw.city.eq(city)&raw.source.eq(source)].copy()
    if metric=='aqi':
        scale='WAQI US EPA-based AQI' if source=='aqicn' else 'Open-Meteo US EPA-based AQI'
        r=r.loc[r.aqi_scale.eq(scale)]
    for c in ('observed_at','ingested_at'):r[c]=pd.to_datetime(r[c],utc=True,errors='coerce')
    r[column]=pd.to_numeric(r[column],errors='coerce')
    r=r.loc[r[column].notna()&np.isfinite(r[column])&(r.observed_at<=now)&(r.ingested_at<=now)&(r.ingested_at>=r.observed_at)]
    archive=source.startswith('open_meteo_')
    tolerance=pd.Timedelta(minutes=0 if archive else 5 if column=='precipitation_mm' else 15)
    if archive and column=='precipitation_mm':r=r.loc[r.precipitation_period.eq('preceding_1h_ending_at_observed_at')]
    if r.empty or forecasts.empty:return np.array([]),np.array([])
    a=[];p=[];used=set()
    for row in forecasts.itertuples():
        if not np.isfinite(float(row.prediction)):continue
        diff=(r.observed_at-row.valid_at).abs()
        matches=r.loc[(diff<=tolerance)&(r.observed_at>row.event_time)&(r.ingested_at>row.event_time)].copy()
        if matches.empty:continue
        matches['distance']=(matches.observed_at-row.valid_at).abs()
        target=matches.sort_values(['distance','ingested_at']).iloc[0]
        key=(source,target.observed_at)
        if key in used:continue
        used.add(key);value=float(target[column]);a.append(float(value>=RAIN_THRESHOLD_MM) if metric=='rain_probability' else value);p.append(float(row.prediction))
    return np.asarray(a),np.asarray(p)


def validation_reference(evals,city,entry,metric):
    key=primary(metric)
    f=evals.loc[evals.city.eq(city)&evals.metric.eq(metric)&evals.model_name.eq(entry['model_name'])&evals.model_version.astype(str).eq(str(entry['model_version']))&evals.run_id.eq(entry['training_run_id'])&evals.split.eq('validation')&pd.to_numeric(evals.horizon_hours,errors='coerce').eq(MONITOR_HORIZON)]
    if len(f)!=1:return None
    value=pd.to_numeric(f[key],errors='coerce').iloc[0]
    return float(value) if np.isfinite(value) and value>=0 else None


def dispatch_training(request_id):
    """Opt in only in Step 18 CI; a local run never needs a PAT."""
    if os.getenv('AGENTWEATHER_ENABLE_DISPATCH')!='1':return 'pending_configuration',''
    repo=os.getenv('GITHUB_REPOSITORY','');token=os.getenv('GITHUB_TOKEN','');ref=os.getenv('AGENTWEATHER_TRAINING_REF','main')
    if not token or not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+',repo):raise StoreError('GitHub dispatch configuration missing.')
    resp=requests.post(f'https://api.github.com/repos/{repo}/actions/workflows/training.yml/dispatches',headers={'Authorization':f'Bearer {token}','Accept':'application/vnd.github+json','X-GitHub-Api-Version':'2022-11-28'},json={'ref':ref,'inputs':{'drift_request_id':request_id}},timeout=(10,30),allow_redirects=False)
    if resp.status_code not in (200,204):raise StoreError(f'GitHub dispatch rejected: HTTP {resp.status_code}.')
    return 'dispatch_accepted',''


def notify_team(request_id,city,count):
    """GitHub issue is an optional external notification; ledger is authoritative."""
    repo=os.getenv('GITHUB_REPOSITORY','');token=os.getenv('GITHUB_TOKEN','')
    if not token or not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+',repo):raise StoreError('GitHub notification configuration missing.')
    response=requests.post(f'https://api.github.com/repos/{repo}/issues',headers={'Authorization':f'Bearer {token}','Accept':'application/vnd.github+json','X-GitHub-Api-Version':'2022-11-28'},json={'title':f'AgentWeather drift detected [{request_id[:12]}]','body':f'{city}: {count} persistent threshold breaches. Inspect private Hopsworks drift_log. Cross-source error may contribute; retraining is subject to validation.'},timeout=(10,30),allow_redirects=False)
    if response.status_code!=201:raise StoreError(f'GitHub issue creation rejected: HTTP {response.status_code}.')


def drift_node(state, *, store, registry, clock=now_utc, dispatch=dispatch_training):
    now=clock();city=state['city'];run_id=state['run_id'];log=AgentLog(store,state,'Drift Agent',clock)
    rows=[]; breaches=[]; refs={}; checked=0
    def add(metric,kind,entry,value,threshold,n,action,horizon=None,request_id=''):
        nonlocal checked
        rows.append(dict(record_id=stable_id('drift',city,run_id,metric,kind,entry.get('model_name',''),entry.get('model_version',''),action),run_id=run_id,city=city,logged_at=now.isoformat(),status='insufficient_data' if value is None and action=='insufficient_data' else 'breach' if action=='threshold_exceeded' else action,metric=metric,drift_type=kind,model_name=entry.get('model_name',''),model_version=str(entry.get('model_version','')),score=value,threshold=threshold,sample_count=int(n),horizon_hours=horizon,action=action,training_request_id=request_id))
        if kind!='training_request' and value is not None:
            checked+=1
            if action=='threshold_exceeded':breaches.append('|'.join([kind,metric,entry['model_name'],str(entry['model_version'])]))
    try:
        active=latest_champions(registry)
        if not active or active.get('city')!=city or active.get('status')!='registered' or set(active.get('champions',{}))!=set(OUTPUTS):raise StoreError('No registered active champion manifest for drift monitoring.')
        live=operational_rows(store.read('weather_features'),city,now)
        # Each active model version has its own training distribution. Monitor
        # physical-signal features, not calendar columns or missingness flags.
        identities={(e['registry_name'],int(e['model_version'])):e for e in active['champions'].values()}
        for identity,e in identities.items():
            if len(live)>=MIN_SAMPLES:
                path=download_model(registry,*identity)
                refs[identity]=json.loads((path/'reference_distributions.json').read_text(encoding='utf-8'))
            else:refs[identity]={}
            if len(live)<MIN_SAMPLES:
                add('all_features','data_psi',e,None,PSI_THRESHOLD,len(live),'insufficient_data');continue
            for name,ref in refs[identity].items():
                if not any(name.startswith(m+'_') for m in ('temperature_c','humidity_pct','precipitation_mm','wind_speed_ms','wind_direction_sin','wind_direction_cos','aqi','uv_index')) or name.endswith(('_missing','_imputed')):continue
                vals=pd.to_numeric(live[name],errors='coerce').to_numpy(float) if name in live else np.array([])
                value=psi(vals,ref);n=np.isfinite(vals).sum()
                add(name,'data_psi',e,value,PSI_THRESHOLD,n,'insufficient_data' if value is None else 'threshold_exceeded' if value>PSI_THRESHOLD else 'within_threshold')
        ledger=store.read('forecast_ledger');evals=store.read('model_evaluation')
        weather=store.read('weather_raw');air=store.read('air_quality_raw')
        for metric,e in active['champions'].items():
            f=mature_forecasts(ledger,city,e,metric,now);ref=validation_reference(evals,city,e,metric)
            is_air=metric in ('aqi','uv_index');raw=air if is_air else weather
            sources=[('model_error_archive','open_meteo_cams_global' if is_air else 'open_meteo_era5')]
            if metric!='uv_index':sources.append(('model_error_live_proxy','aqicn' if is_air else 'openweather'))
            for kind,source in sources:
                a,p=paired_labels(f,raw,metric,city,now,source);n=len(a)
                # Use absolute threshold as 1.5 x validation error, with a tiny
                # numerical floor for a zero-error reference (not division).
                threshold=None if ref is None else max(ref*ERROR_RATIO,1e-9)
                value=score(metric,a,p)[primary(metric)] if n>=MIN_SAMPLES and ref is not None else None
                add(metric,kind,e,value,threshold,n,'insufficient_data' if value is None else 'threshold_exceeded' if value>threshold else 'within_threshold',MONITOR_HORIZON)
        store.write_agent_logs('drift_log',rows)
        hour=now.floor('h');last=state.get('drift_checked_hour');previous=state.get('drift_streaks',{})
        consecutive=bool(last and pd.Timestamp(last)==hour-pd.Timedelta(hours=1))
        if last and pd.Timestamp(last)==hour:streaks=previous
        else:streaks={k:(int(previous.get(k,0))+1 if consecutive else 1) for k in set(breaches)}
        qualifying=sorted(k for k in breaches if streaks.get(k,0)>=PERSISTENCE)
        update={'drift_status':'threshold_exceeded' if breaches else 'within_threshold' if checked else 'insufficient_data','drift_checked_hour':hour.isoformat(),'drift_streaks':streaks,'drift_checks':checked,'drift_breaches':len(breaches),'drift_qualified':len(qualifying),'drift_recent_samples':len(live),'drift_error':''}
        log.decision('drift_assessed',f'{checked} scored checks; {len(breaches)} exceeded; {len(qualifying)} persisted. Live error comparisons are cross-source proxies; UV needs archive labels.',status=update['drift_status'])
        if qualifying:
            log.decision('team_drift_alert',f'Persistent drift on {len(qualifying)} checks. Inspect drift_log; source shift may contribute.',status='warning')
            last_request=state.get('last_drift_dispatch_attempt')
            cooling=bool(last_request and now-pd.Timestamp(last_request)<pd.Timedelta(hours=COOLDOWN_HOURS))
            if cooling:log.decision('training_suppressed','24-hour retraining request cooldown.',status='skipped')
            else:
                request_id=stable_id('retraining',city,run_id);enabled=os.getenv('AGENTWEATHER_ENABLE_DISPATCH')=='1'
                if enabled:
                    # Persist attempt before external dispatch to avoid a second
                    # request if the network response is ambiguous or run dies.
                    update.update(last_drift_dispatch_attempt=now.isoformat(),drift_request_id=request_id,retraining_status='dispatch_attempting')
                    checkpoint(store,{**state,**update},'drift_dispatch_attempt',clock)
                if enabled:
                    try:
                        notify_team(request_id,city,len(qualifying))
                        log.decision('team_issue_created','GitHub issue created for persistent drift.',output=request_id)
                    except Exception as exc:
                        log.failure(exc,outcome='team_issue_failed')
                try:
                    action,_=dispatch(request_id)
                except Exception as exc:
                    action='dispatch_failed';log.failure(exc,outcome='dispatch_failed')
                update.update(retraining_status=action,drift_request_id=request_id)
                start=len(rows);add('all','training_request',{},None,None,len(qualifying),action,request_id=request_id)
                store.write_agent_logs('drift_log',rows[start:]);log.decision('training_request',action,status=action,output=request_id)
        return update
    except Exception as exc:
        log.failure(exc,outcome='monitoring_failed');log.decision('drift_failed',safe_error(exc),status='failed')
        return {'drift_status':'failed','drift_error':safe_error(exc)}
