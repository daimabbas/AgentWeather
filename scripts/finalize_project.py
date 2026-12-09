"""Step 20: read-only evidence report; never fabricate deployment or model results."""
import argparse
import csv
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

METRICS=('temperature_c','aqi','precipitation_mm','rain_probability','humidity_pct','uv_index','wind_speed_ms','wind_direction_deg')
MODELS=('naive_24h','sarimax','random_forest','lstm')
GROUPS=('weather_raw','air_quality_raw','weather_features','weather_targets','forecast_ledger','weather_alerts','weather_reports','agent_decision_log','agent_call_log','agent_failure_log','drift_log','model_evaluation')

def load(path):
    try:
        value=json.loads(path.read_text(encoding='utf-8-sig'))
        return value if isinstance(value,dict) else {}
    except (OSError,ValueError):return {}

def number(v):
    try:
        f=float(v)
        return f'{f:,.4f}'.rstrip('0').rstrip('.') if math.isfinite(f) else 'N/A'
    except (TypeError,ValueError,OverflowError):return 'N/A'

def clean_label(v,allowed):
    return str(v) if v in allowed else 'Unverified'

def public_url(value):
    p=urlsplit(value.strip())
    if p.scheme!='https' or not p.hostname or p.username or p.password or p.query or p.fragment or any(c.isspace() or c in '<>()[]|\\' for c in value):
        raise ValueError('Use the actual public HTTPS dashboard URL, without credentials, query or fragment.')
    if p.hostname in ('localhost','127.0.0.1','0.0.0.0') or '.' not in p.hostname:raise ValueError('A public HTTPS URL is required.')
    return value.strip()

def table_scores(path):
    rows=[]
    try:
        with path.open(encoding='utf-8-sig',newline='') as f:
            for r in csv.DictReader(f):
                if r.get('metric') in METRICS and r.get('model_name') in MODELS and r.get('split') in ('validation','test') and r.get('horizon_hours') in ('0','0.0'):
                    rows.append(r)
    except (OSError,csv.Error):pass
    return rows

def cloud_summary():
    """Private, read-only inspection; return only aggregate evidence."""
    import pandas as pd
    from agentweather.config import location
    from agentweather.models.registry import connect_registry,versions,latest_champions
    from agentweather.data.store import quiet_sdk
    from dashboard.data_access import select_forecast
    city,*_=location(); store,registry=connect_registry()
    with quiet_sdk():groups={g.name for g in store.fs.get_feature_groups() if int(g.version)==store.version}
    out={'status':'read_completed','groups':sorted(groups.intersection(GROUPS)),'models':{},'counts':{},'unreadable':[]}
    for m in (*MODELS,'champions'):
        try:out['models'][m]=[int(v.version) for v in versions(registry,'agentweather_'+m)]
        except Exception:out['models'][m]=None
    try:
        active=latest_champions(registry)
        if active and active.get('city')==city and active.get('status')=='registered':
            out['champions']={m:{'model_name':v.get('model_name'),'model_version':v.get('model_version')} for m,v in active.get('champions',{}).items() if m in METRICS}
    except Exception:out['unreadable'].append('champion_manifest')
    frames={}
    for g in ('forecast_ledger','agent_decision_log','weather_alerts','weather_reports','agent_call_log','agent_failure_log','drift_log'):
        if g not in groups:continue
        try:
            df=store.read(g);df=df.loc[df.city.eq(city)].copy();frames[g]=df;out['counts'][g]=len(df)
        except Exception:out['unreadable'].append(g)
    try:
        r=select_forecast(frames.get('forecast_ledger',pd.DataFrame()),frames.get('agent_decision_log',pd.DataFrame()),decision_read_ok='agent_decision_log' in frames)
        out['verified_forecast_rows']=len(r['frame']);out['fresh']=bool(r['fresh'])
        if not r['frame'].empty:out['issued_at']=str(r['issued_at'])
        ledger=frames.get('forecast_ledger',pd.DataFrame())
        if r.get('run_id') and 'state_json' in ledger:
            states=ledger.loc[ledger.run_id.eq(r['run_id'])&ledger.record_type.eq('state')]
            out['graph_complete']=any(isinstance(s,dict) and s.get('graph_status')=='complete' and s.get('forecast_run_id')==r['run_id'] for s in (json.loads(v) for v in states.state_json.dropna()))
    except Exception:out['unreadable'].append('forecast_verification')
    if 'agent_call_log' in frames:
        f=frames['agent_call_log'];ok=f.status.eq('ok') if 'status' in f else pd.Series(False,index=f.index)
        failed=f.status.eq('failed') if 'status' in f else pd.Series(False,index=f.index)
        out['llm']={'attempts':len(f),'success':int(ok.sum()),'failed':int(failed.sum()),'fallbacks':int(f.fallback_used.eq('template').sum()) if 'fallback_used' in f else None,'mean_latency_ms':None}
        if 'latency_ms' in f:
            vals=pd.to_numeric(f.latency_ms,errors='coerce');vals=vals[vals.ge(0)&vals.lt(float('inf'))]
            if len(vals):out['llm']['mean_latency_ms']=float(vals.mean())
    if 'drift_log' in frames:
        f=frames['drift_log'];out['drift']={k:int(f.status.eq(k).sum()) if 'status' in f else None for k in ('breach','insufficient_data')}
        out['drift']['scored']=int(pd.to_numeric(f.score,errors='coerce').notna().sum()) if 'score' in f else None
        if 'action' in f:out['drift']['dispatch_requested']=int(f.action.isin(['dispatch_accepted','training_dispatched','dispatch_succeeded']).sum())
    return out

def bounded_cloud(root):
    try:
        result=subprocess.run([sys.executable,'-m','scripts.finalize_project','--cloud-worker'],cwd=root,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=180)
        if result.returncode:return {'status':'unverified: cloud read failed'}
        data=json.loads(result.stdout)
        return data if isinstance(data,dict) else {'status':'unverified: invalid result'}
    except subprocess.TimeoutExpired:return {'status':'unverified: 180-second cloud read deadline'}
    except (OSError,ValueError):return {'status':'unverified: cloud read failed'}

def report(root,cloud=None,dashboard_url=None):
    p=root/'data'/'processed';clean=load(p/'cleaning_report.json');feat=load(p/'feature_report.json');split=load(p/'split_manifest.json');train=load(p/'model_training_manifest.json');local_champ=load(p/'champion_manifest.json');state=load(p/'forecast_status.json');eda=load(p/'eda'/'eda_summary.json');cloud=cloud or {'status':'not requested'}
    lines=['# AgentWeather — Final implementation and evidence report','',f'Generated {datetime.now(timezone.utc).isoformat(timespec="seconds")} (UTC).','', '**Verification status:** This report documents implemented components and the evidence found at generation time. A missing result is not a successful test. Cloud connectivity, scheduled runs, and a public dashboard must be verified independently.','', '## 1. Objective and architecture','', 'Karachi hourly weather and air-quality forecasting: eight outputs across six groups. Python collectors → UTC cleaning → EDA and causal features → Hopsworks Feature Store → three model families plus previous-day baseline → versioned Model Registry → Forecast, Alert, Weather Report and Drift nodes in LangGraph → persistent ledger and Streamlit. GitHub Actions schedules hourly collection and daily/drift-requested training.','', '## 2. Data sources and cleaning','', 'Live: OpenWeather current-weather API and AQICN NED Main Campus feed (station A545332). Training: Open-Meteo ERA5 and CAMS Global historical modeled estimates. Recent Open-Meteo modeled inputs provide the UV and lag context for forecasts. These sources are not interchangeable and station forecast skill has not been established. Time alignment uses UTC, stable source identifiers and hourly availability cutoffs. Duplicate and invalid values are removed. Short gaps in selected model inputs use at most two past hours of forward fill; precipitation and UV are not forward-filled. Targets remain un-imputed. Rain event is precipitation ≥0.1 mm in the forecast hour; probability is learned, not observed.','', '| Data evidence | Recorded value |','|---|---:|',f'| Historical cleaned hours | {number(clean.get("historical",{}).get("hourly_rows"))} |',f'| Complete historical feature vectors | {number(feat.get("historical",{}).get("fully_populated_feature_rows"))} |',f'| Target records | {number(split.get("target_rows"))} |']
    for name in ('train','validation','test'):lines.append(f'| {name.title()} origins | {number(split.get("splits",{}).get(name,{}).get("origins"))} |')
    lines+=['', '## 3. EDA and features','', 'EDA covers time trends, distributions, local-hour/month patterns, missingness, rain occurrence, circular direction and correlations. Features include calendar cycles, lagged inputs, past-only rolling means, rainfall sums, rates of change and missingness indicators. See `notebooks/eda.ipynb` and Step 10 notes.','', f'Historical rain-event fraction: {number(eda.get("historical_rain_event_fraction"))}.', '', '## 4. Model training and validation','', 'SARIMAX, Random Forest and LSTM predict horizons +1 through +24. The previous-day persistence baseline uses the same valid hour one day earlier. Chronological 70/15/15 splits exclude the unlabelled final 24 hours and purge origins crossing split boundaries. Rain uses Brier score and wind direction uses angular MAE for model selection; other targets use RMSE. R² and MAE are also reported. Wind regression errors refer to its sine/cosine representation. Initial selection uses validation; later promotion requires improved performance on a fresh comparable validation window.','',f'Local training manifest: {"saved" if train.get("status")=="trained_not_selected" else "not verified"}.','']
    rows=table_scores(p/'model_evaluation.csv')
    if rows:
        lines+=['Local evaluation artifact (pooled 24 horizons; candidate scores, not necessarily the currently active versions):','', '| Split | Metric | Model | RMSE | MAE | R² | Brier | Angular MAE | N |','|---|---|---|---:|---:|---:|---:|---:|---:|']
        for r in rows:lines.append('| '+' | '.join([r['split'],r['metric'],r['model_name'],*[number(r.get(c)) for c in ('rmse','mae','r2','brier','angular_mae','sample_count')]])+' |')
    else:lines+=['No valid local evaluation results found. Run Step 14; do not invent scores.']
    lines+=['','## 5. Model registry and explainability','', 'Tree SHAP explains Random Forest; the statistical and neural models have separately labelled model-specific explanations. A retained older champion may not be explained by the current candidate cycle. Registry evidence below is independent of local training.','', '| Registry entry | Cloud versions |','|---|---|']
    for m in (*MODELS,'champions'):
        v=cloud.get('models',{}).get(m);lines.append(f'| agentweather_{m} | {", ".join(str(x) for x in v if isinstance(x,int)) or "None found" if isinstance(v,list) else "Not verified"} |')
    champs=cloud.get('champions') or local_champ.get('champions',{})
    lines+=['',f'Champion manifest evidence: {"cloud readback" if cloud.get("champions") else "local only; not proof of registration" if champs else "not available"}.','', '| Metric | Model | Version |','|---|---|---|']
    for m in METRICS:
        v=champs.get(m,{}) if isinstance(champs,dict) else {};lines.append(f'| {m} | {clean_label(v.get("model_name"),MODELS)} | {number(v.get("model_version"))} |')
    lines+=['','## 6. Agent performance and logs','', 'Forecast: loads champions, validates 192 values, and records decisions. Alert: fixed demonstration hazard rules and audience-specific advice. Report: Groq-assisted layout with template fallback, daily or on new alerts. Drift: PSI >0.25 and recent +24-hour error >1.5× validation reference, at least 24 unique samples and three consecutive breaches; cooldown 24 hours. Report generation and failure records are persisted privately. Local graph and cloud freshness are separate evidence.','', f'Local graph status: {clean_label(state.get("graph_status"),("running","complete","degraded","failed"))}.',f'Cloud inspection: {cloud.get("status","not requested")}.',f'Cloud feature groups present: {len(cloud.get("groups",[]))}/{len(GROUPS)}' if 'groups' in cloud else 'Cloud feature groups: not verified.',f'Last verified cloud forecast rows: {number(cloud.get("verified_forecast_rows"))}.',f'Fresh forecast at inspection: {"yes" if cloud.get("fresh") is True else "no" if cloud.get("fresh") is False else "not verified"}.',f'Completed graph checkpoint for verified forecast: {"yes" if cloud.get("graph_complete") is True else "no" if cloud.get("graph_complete") is False else "not verified"}.','', '| Operational log | Cloud rows (all available city records) |','|---|---:|']
    for g in ('agent_decision_log','weather_alerts','weather_reports','agent_call_log','agent_failure_log','drift_log'):lines.append(f'| {g} | {number(cloud.get("counts",{}).get(g))} |')
    llm=cloud.get('llm',{});drift=cloud.get('drift',{});attempts=llm.get('attempts',0)
    lines+=['',f'LLM attempts: {number(llm.get("attempts"))}; success: {number(llm.get("success"))}; failed: {number(llm.get("failed"))}; template fallbacks: {number(llm.get("fallbacks"))}; mean latency (ms): {number(llm.get("mean_latency_ms"))}.',f'LLM success rate (%): {number(100*llm["success"]/attempts if attempts else None)}.',f'Drift scored checks: {number(drift.get("scored"))}; breach records: {number(drift.get("breach"))}; insufficient-data records: {number(drift.get("insufficient_data"))}.', 'Missing or empty logs do not prove that no failures or hazards occurred. Alert precision/recall and real drift-detection sensitivity are not established without labeled events; evaluate controlled cases and compare matured alerts against suitable actual observations. Source shift and archive latency limit operational drift conclusions.','', '## 7. Issues and fixes','', 'The earlier configuration problems (empty host and incorrect AQICN station) were corrected in the connection checker. Model evaluation timestamp/type comparisons were hardened without disabling mismatch checks. Kafka/materialization delays are handled with safe diagnostics, bounded forecast runs and verified readback; actual cloud reliability still needs observed successful runs. The Drift Agent import was restored. Dashboard refuses to present unverified or stale batches as current.','', '## 8. Automation, deployment and final verification','', 'Hourly workflow runs at UTC minute 17; daily training at 00:40 UTC (05:40 Pakistan time). Drift dispatch requests the training workflow. Shared concurrency limits simultaneous cloud writers. GitHub schedule and provider quotas are not guaranteed. Dashboard: '+(dashboard_url if dashboard_url else 'not supplied; add the actual public URL before submission')+'.','', 'Manual verification still required (record actual run links/results below):','', '- [ ] GitHub CI unit tests pass on Linux.','- [ ] Hourly workflow completes and writes a fresh 192-value forecast, alert/report decisions and drift status.','- [ ] Daily training workflow registers candidates and applies selection rules.','- [ ] Controlled hazard, LLM failure/fallback, drift and retraining tests pass; distinguish synthetic test events from real logs.','- [ ] Public dashboard opens in a signed-out browser and all eight sections work.','- [ ] Provider publication permissions/attribution checked; no keys or private raw datasets tracked.','', '## 9. Conclusion and limitations','', 'The repository implements the intended serverless architecture. An end-to-end successful deployment requires evidence from real provider APIs, Hopsworks writes and reads, automated runner execution and public dashboard. Modeled historical AQI is not local station truth; forecasts and alert thresholds are experimental, not official warnings. Drift evidence takes time to mature. Do not report completion or numerical skill beyond the evidence above.','', '## References','', '- OpenWeather: https://openweathermap.org/api','- AQICN: https://aqicn.org/api/ (NED Main Campus; retain originating agency attribution)','- Open-Meteo: https://open-meteo.com/en/docs/historical-weather-api and https://open-meteo.com/en/docs/air-quality-api','- Hopsworks: https://docs.hopsworks.ai/','- LangGraph: https://docs.langchain.com/oss/python/langgraph/graph-api','- GitHub Actions: https://docs.github.com/actions','- Streamlit: https://docs.streamlit.io/deploy/streamlit-community-cloud','- SHAP: https://shap.readthedocs.io/','']
    return '\n'.join(lines)

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--cloud',action='store_true',help='Read cloud evidence with a 180-second deadline.');parser.add_argument('--dashboard-url');parser.add_argument('--cloud-worker',action='store_true',help=argparse.SUPPRESS);a=parser.parse_args(argv);root=Path(__file__).resolve().parents[1]
    if a.cloud_worker:
        try:print(json.dumps(cloud_summary(),allow_nan=False));return 0
        except Exception:return 1
    try:url=public_url(a.dashboard_url) if a.dashboard_url else None
    except ValueError as e:parser.error(str(e))
    if a.cloud:print('Reading private cloud evidence (read-only, bounded)...',flush=True)
    evidence=bounded_cloud(root) if a.cloud else None
    out=root/'reports'/'final_report.md';out.parent.mkdir(exist_ok=True);out.write_text(report(root,evidence,url),encoding='utf-8')
    if url:
        readme=root/'README.md';text=readme.read_text(encoding='utf-8') if readme.exists() else '# AgentWeather\n';begin='<!-- AGENTWEATHER_DASHBOARD_BEGIN -->';end='<!-- AGENTWEATHER_DASHBOARD_END -->';block=f'{begin}\nPublic dashboard: {url}\n{end}'
        if begin in text and end in text:text=text.split(begin,1)[0]+block+text.split(end,1)[1]
        else:text=text.rstrip()+'\n\n'+block+'\n'
        readme.write_text(text,encoding='utf-8')
    print('Saved reports/final_report.md. Review actual evidence and complete the manual checks.');print('This does not certify successful deployment.');return 0

if __name__=='__main__':raise SystemExit(main())
