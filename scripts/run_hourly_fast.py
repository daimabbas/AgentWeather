"""Optimized hourly run; one verified connection and grouped Delta commits."""
import os
import sys
import time
import json
from tempfile import TemporaryDirectory
from pathlib import Path
from uuid import uuid4
import pandas as pd
from agentweather.config import PROJECT_ROOT, location, required, setting
from agentweather.data.store import FeatureStore, SPECS, StoreError, quiet_sdk, prepare_raw, prepare_failures, read_csv, safe_error
from agentweather.data.cleaning import atomic_write
from agentweather.data.hourly_batch import RunRegistry
from agentweather.data.hourly_parallel import ConcurrentHourlyStore
from agentweather.data.hourly_tls import configure_trino_environment
from agentweather.agents.logging import now_utc
from agentweather.agents.alert import load_rules
from agentweather.agents.graph import build_graph
from scripts.ingest import run_ingestion


def connect(cert_dir):
    import hopsworks
    opts=dict(project=required('HOPSWORKS_PROJECT'),api_key_value=required('HOPSWORKS_API_KEY'),engine='python',hostname_verification=True,cert_folder=str(cert_dir))
    if setting('HOPSWORKS_HOST'): opts['host']=setting('HOPSWORKS_HOST')
    else: os.environ.pop('HOPSWORKS_HOST',None)
    with quiet_sdk():
        project=hopsworks.login(**opts)
        store=FeatureStore(project.get_feature_store(),project=project)
        registry=project.get_model_registry()
    bundle=configure_trino_environment(cert_dir)
    if bundle:
        print('[TLS] Using verified SDK/operator CA bundle; hostname checks enabled.',flush=True)
    else:
        print('[TLS] Using standard certificate verification.',flush=True)
    return store,registry


def stage_observations(batch,raw,city):
    for name,file in [('weather_raw','weather_raw.csv'),('air_quality_raw','air_quality_raw.csv')]:
        f=prepare_raw(name,[read_csv(raw/file,optional=True)],city=city)
        if f.empty: continue
        print(f'[READ] {name}: checking incoming IDs (verified SQL)',flush=True)
        existing=batch.existing_record_ids(name,f.record_id)
        batch.stage_live(name,f.loc[~f.record_id.isin(existing)])
    failures=prepare_failures(raw,city)
    if not failures.empty: batch.pending['ingestion_failure_log'].append(failures)


def main():
    started=time.monotonic();stage='configuration';store=None;batch=None;run_id=uuid4().hex
    root=Path(PROJECT_ROOT);folder=root/'data'/'processed';raw=root/'data'/'raw'
    os.environ.setdefault('KERAS_BACKEND','tensorflow');os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
    os.environ['AGENTWEATHER_FAST_HOURLY']='1'
    with TemporaryDirectory(prefix='aw-verified-login-') as cert_dir:
        try:
            city,lat,lon,tz=location()
            stage='verified Hopsworks login';store,registry=connect(cert_dir)
            batch=ConcurrentHourlyStore(store,city,now_utc)
            stage='Trino preflight / latest ledger state'
            previous=batch.load_latest_state(city) or {}
            # Incoming ID lookups also test the actual source tables. Do not
            # run another duplicate preflight query. No writes until both pass.
            stage='live ingestion';code=run_ingestion(raw)
            stage='observation ID lookup / Trino preflight';stage_observations(batch,raw,city)
            print(f'[PASS] Ledger/observation checks complete; {time.monotonic()-started:.1f}s elapsed.',flush=True)
            if code:
                stage='partial ingestion flush';batch.flush()
                raise StoreError('Ingestion incomplete; no new forecast marked successful.')
            stage='LangGraph nodes';compute_start=time.monotonic();rules=load_rules(root/'config'/'alert_rules.yaml')
            graph=build_graph(store=batch,registry=RunRegistry(registry),city=city,lat=lat,lon=lon,timezone_name=tz,rules=rules)
            result=graph.invoke({'payload':{**previous,'city':city,'run_id':run_id,'graph_status':'running'}})['payload']
            print(f'[TIMING] Graph computation/staging: {time.monotonic()-compute_start:.1f}s (includes drift reads and any required dispatch checkpoint).',flush=True)
            stage='verified final batch flush';batch.flush()
            if result.get('drift_status')=='failed':raise StoreError('Drift Agent failed; graph incomplete.')
            stage='local output';atomic_write(folder/'latest_forecast.csv',lambda f:pd.DataFrame(result['forecast_records']).to_csv(f,index=False))
            atomic_write(folder/'forecast_status.json',lambda f:json.dump({k:v for k,v in result.items() if k not in ('forecast_records','alerts','report_text')},f,indent=2,allow_nan=False))
            atomic_write(folder/'latest_alerts.csv',lambda f:pd.DataFrame(result['alerts'],columns=list(SPECS['weather_alerts'].schema)).to_csv(f,index=False))
            if result.get('report_text'):atomic_write(folder/'latest_weather_report.md',lambda f:f.write(result['report_text']+'\n'))
            elapsed=time.monotonic()-started
            print(f"[PASS] Forecast: {result['forecast_rows']} values; Alert: {result['alert_count']}; Report: {result['report_status']}; Drift: {result['drift_status']}",flush=True)
            print(f'[PASS] All four agents, logs and state verified. {batch.write_count} verified batch writes; pipeline {elapsed:.1f}s.',flush=True)
            print('[PERFORMANCE] '+('120-second processing target met.' if elapsed<=120 else '120-second target not met; review [TIMING] entries.'),flush=True)
            return 0
        except Exception as exc:
            msg=stage+': '+safe_error(exc)
            print('[FAIL] '+msg,flush=True)
            # Do not retry ambiguous writes or publish an unverified success.
            # Keep local failure details; pending records are not public artifacts.
            try:
                atomic_write(folder/'forecast_status.json',lambda f:json.dump({'run_id':run_id,'forecast_status':'failed','graph_status':'failed','error':msg,'attempted_at':now_utc().isoformat()},f,indent=2))
                if batch is not None:
                    saved={}
                    for name in sorted(set(batch.pending)|set(batch.live)):
                        pending=batch._combined(name)
                        if pending is not None and not pending.empty:
                            saved[name]=json.loads(pending.to_json(orient='records',date_format='iso'))
                    atomic_write(folder/'pending_logs'/f'{run_id}_fast.json',lambda f:json.dump(saved,f,indent=2))
            except Exception:pass
            if 'SSL' in msg or 'TLS' in msg:print('[ACTION] If no approved identity matched, obtain the exact Trino certificate DNS name from Hopsworks and set HOPSWORKS_TRINO_TLS_HOSTNAME. A CA PEM secret is only needed for an untrusted chain. Never disable TLS verification.',flush=True)
            return 1
        finally:
            if batch is not None: batch.close()
            if store is not None and store._trino_reader is not None:
                try:store._trino_reader.close()
                except Exception:pass

if __name__=='__main__':
    if '--cloud-worker' in sys.argv:raise SystemExit(main())
    from scripts.hourly_parallel_watchdog import run_bounded_parallel
    raise SystemExit(run_bounded_parallel('scripts.run_hourly_fast',seconds=1200))
