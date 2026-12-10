"""Run the Step 16 LangGraph workflow and save local dashboard previews."""
import os
import sys
import json
from pathlib import Path
from uuid import uuid4
import pandas as pd
from agentweather.config import PROJECT_ROOT,location
from agentweather.data.cleaning import atomic_write
from agentweather.data.store import safe_error,SPECS
from agentweather.models.registry import connect_registry
from agentweather.agents.alert import load_rules
from agentweather.agents.graph import build_graph
from agentweather.agents.ledger import restore_state
from agentweather.agents.logging import now_utc


def main():
    os.environ.setdefault('KERAS_BACKEND','tensorflow');os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
    root=Path(PROJECT_ROOT);folder=root/'data'/'processed';run_id=uuid4().hex
    try:
        city,lat,lon,tz=location();rules=load_rules(root/'config'/'alert_rules.yaml')
        print(f'AgentWeather - LangGraph for {city}',flush=True)
        store,registry=connect_registry()
        previous=restore_state(store,city)
        state={**previous,'city':city,'run_id':run_id,'graph_status':'running'}
        print('Running Forecast → Alert → Weather Report → Drift...',flush=True)
        graph=build_graph(store=store,registry=registry,city=city,lat=lat,lon=lon,timezone_name=tz,rules=rules)
        result=graph.invoke({'payload':state})['payload']
        atomic_write(folder/'latest_forecast.csv',lambda f:pd.DataFrame(result['forecast_records']).to_csv(f,index=False))
        atomic_write(folder/'forecast_status.json',lambda f:json.dump({k:v for k,v in result.items() if k not in ('forecast_records','alerts','report_text')},f,indent=2,allow_nan=False))
        atomic_write(folder/'latest_alerts.csv',lambda f:pd.DataFrame(result['alerts'],columns=list(SPECS['weather_alerts'].schema)).to_csv(f,index=False))
        if result.get('report_text'):atomic_write(folder/'latest_weather_report.md',lambda f:f.write(result['report_text']+'\n'))
        print(f"[PASS] Forecast Agent: {result['forecast_rows']} values",flush=True)
        print(f"[PASS] Alert Agent: {result['alert_count']} active; {result['new_alert_count']} new",flush=True)
        print(f"[PASS] Weather Report Agent: {result['report_status']} ({result.get('report_method','previous report')})",flush=True)
        print(f"[{'FAIL' if result.get('drift_status')=='failed' else 'PASS'}] Drift Agent: {result.get('drift_status')}; {result.get('drift_checks',0)} scored checks; {result.get('drift_breaches',0)} breaches",flush=True)
        if result.get('drift_error'):print('Drift error: '+result['drift_error'],flush=True)
        if result.get('retraining_status'):print('Retraining: '+result['retraining_status'],flush=True)
        print('[PASS] Graph checkpoints and agent records saved to Hopsworks.',flush=True)
        print('Saved: latest_forecast.csv, latest_alerts.csv, latest_weather_report.md',flush=True)
        return 1 if result.get('drift_status')=='failed' else 0
    except Exception as exc:
        message=safe_error(exc);print('[FAIL] '+message,flush=True)
        try:atomic_write(folder/'forecast_status.json',lambda f:json.dump({'run_id':run_id,'graph_status':'failed','forecast_status':'failed','error':message,'attempted_at':now_utc().isoformat()},f,indent=2))
        except OSError:pass
        print('Review registered Step 14 models, Step 15 forecast availability and API configuration.',flush=True)
        return 1

if __name__=='__main__':
    if '--cloud-worker' in sys.argv:
        raise SystemExit(main())
    from scripts.cloud_watchdog import run_bounded
    # V2 performs multiple verified synchronous Delta writes and four node
    # checkpoints. Allow them to finish within the existing 55-minute CI job.
    # Preserve the shorter V1 watchdog; do not resurrect stalled Hudi jobs.
    seconds = 2400 if os.getenv('AGENTWEATHER_STORAGE_VERSION', '1') == '2' else 720
    raise SystemExit(run_bounded('scripts.run_agents',seconds=seconds))
