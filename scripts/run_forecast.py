"""Run Step 15 standalone. Later the same node is called by LangGraph."""
import os
import sys
import json
from pathlib import Path
from uuid import uuid4
import pandas as pd
from agentweather.config import PROJECT_ROOT, location
from agentweather.data.cleaning import atomic_write
from agentweather.data.store import safe_error
from agentweather.models.registry import connect_registry
from agentweather.agents.forecast import forecast_node, now_utc

def main():
    os.environ.setdefault('KERAS_BACKEND','tensorflow');os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
    root=Path(PROJECT_ROOT);folder=root/'data'/'processed';run_id=uuid4().hex
    store=None;previous={};city=None;stage="configuration"
    try:
        city,lat,lon,tz=location()
        print(f'AgentWeather - Forecast Agent for {city}',flush=True)
        stage="Hopsworks login / registry"
        store,registry=connect_registry()
        stage="Forecast Ledger read"
        previous=store.load_latest_state(city) or {}
        print('Loading active champions and fresh 49-hour model context...',flush=True)
        stage="context collection / feature writes / model inference"
        update=forecast_node({**previous,'run_id':run_id},store=store,registry=registry,city=city,lat=lat,lon=lon,timezone_name=tz)
        state={**previous,**update}
        # Checkpoint the state without duplicating 192 records in the state row.
        snapshot={k:v for k,v in state.items() if k!='forecast_records'}
        stage="Forecast Ledger checkpoint"
        store.save_state(city=city,run_id=run_id,saved_at=now_utc().isoformat(),state=snapshot,checkpoint_id='forecast_complete')
        atomic_write(folder/'latest_forecast.csv',lambda f:pd.DataFrame(update['forecast_records']).to_csv(f,index=False))
        atomic_write(folder/'forecast_status.json',lambda f:json.dump({k:v for k,v in update.items() if k!='forecast_records'},f,indent=2,allow_nan=False))
        print('[PASS] 192 forecast values saved and verified in Hopsworks.',flush=True)
        print('Forecast origin UTC:',update['forecast_origin'],flush=True)
        print('[WARN] '+update['forecast_limitation'],flush=True)
        if update['fallback_metrics']:print('[WARN] Baseline fallback for: '+', '.join(update['fallback_metrics']),flush=True)
        print('Saved: data/processed/latest_forecast.csv and forecast_status.json',flush=True)
        return 0
    except Exception as exc:
        message=stage+": "+safe_error(exc)
        print('[FAIL] '+message,flush=True)
        # Mark the failed attempt in the cloud when it is reachable. Retain the
        # previous successful forecast references, never refresh their timestamps.
        if store is not None and city is not None and os.getenv('AGENTWEATHER_BOUNDED_WRITES') != '1':
            try:
                failure={**previous,'run_id':run_id,'forecast_status':'failed','forecast_error':message,'attempted_at':now_utc().isoformat()}
                store.save_state(city=city,run_id=run_id,saved_at=now_utc().isoformat(),state=failure,checkpoint_id='forecast_failed')
            except Exception:pass
        # A failure marker prevents a previously saved CSV being treated as fresh.
        try:atomic_write(folder/'forecast_status.json',lambda f:json.dump({'run_id':run_id,'forecast_status':'failed','error':message,'attempted_at':now_utc().isoformat()},f,indent=2))
        except OSError:pass
        print('Do not treat previous forecasts as current. Review status and agent logs. Cloud outages can prevent cloud logging.',flush=True)
        return 1

if __name__=='__main__':
    if '--cloud-worker' in sys.argv:
        raise SystemExit(main())
    from scripts.cloud_watchdog import run_bounded
    raise SystemExit(run_bounded('scripts.run_forecast',seconds=480))
