"""Step 15 forecast agent; callable as a LangGraph node in Step 16."""
import json
import os
from pathlib import Path
from uuid import uuid4
import joblib
import numpy as np
import pandas as pd
from agentweather.collectors.recent import (fetch_recent_context,DATASET,WEATHER,AIR,SCALE,QUALITY,CONTEXT_HOURS)
from agentweather.data.features import METRICS, RAIN_THRESHOLD_MM
from agentweather.data.store import StoreError, stable_id, safe_error, feature_columns, normalize, check_readback
from agentweather.models.baseline import OUTPUTS
from agentweather.models.training_data import sequences
from agentweather.models.registry import latest_champions,download_model,PREFIX

SOURCE_PAIR=['open_meteo_era5','open_meteo_cams_global']
UNITS={'temperature_c':'deg C','humidity_pct':'%','precipitation_mm':'mm per preceding hour','wind_speed_ms':'m/s','wind_direction_deg':'degrees','aqi':'US AQI (modeled)','uv_index':'UV Index','rain_probability':'fraction 0-1'}
FAMILIES={'sarimax','random_forest','lstm','naive_24h'}
LIMITATION=('Model-based input context uses recent Open-Meteo best-match weather and CAMS Global estimates, not ERA5 training data or NED station observations. Source-shift skill is unverified. Experimental forecasts; not official warnings.')

def now_utc():return pd.Timestamp.now(tz='UTC').floor('s')

def iso(t):return pd.Timestamp(t).isoformat()

def validate_context(frame, city, origin):
    frame=frame.copy();frame['timestamp_utc']=pd.to_datetime(frame.timestamp_utc,utc=True,errors='raise')
    frame=frame.sort_values('timestamp_utc').reset_index(drop=True)
    target=pd.date_range(end=origin,periods=CONTEXT_HOURS,freq='h',tz='UTC')
    if len(frame)!=len(target) or not (pd.DatetimeIndex(frame.timestamp_utc)==target).all():raise StoreError('Missing or duplicate recent context hours.')
    if not (frame.city.eq(city)&frame.dataset.eq(DATASET)&frame.weather_source.eq(WEATHER)&frame.air_source.eq(AIR)&frame.air_aqi_scale.eq(SCALE)).all():
        raise StoreError('Recent context provenance mismatch.')
    if not frame.is_complete_hour.astype(str).str.lower().isin(['true','1']).all():raise StoreError('Incomplete context hour.')
    captured=pd.to_datetime(frame.as_of_utc,utc=True,errors='raise')
    if captured.isna().any() or (captured<origin).any() or (captured>=origin+pd.Timedelta(hours=1)).any():raise StoreError('Invalid context collection time.')
    if not np.isfinite(frame[['raw_'+m for m in METRICS]].to_numpy(float)).all():raise StoreError('Missing raw context values.')
    if not np.isfinite(frame[feature_columns()].iloc[-1].to_numpy(float)).all():raise StoreError('Latest feature vector incomplete.')
    return frame


def store_context(store,features,raw,city,origin):
    for group,rows in raw.items():store.write(group,rows)
    expected=normalize('weather_features',features)
    # The store has already verified every submitted ID and field. Reuse the
    # verified input rather than downloading the entire feature group again.
    result=store.write('weather_features',expected,normalized=True,verify=True)
    if result.get('uploaded_rows_verified') != len(expected):
        raise StoreError('Recent context feature write was not fully verified.')
    return validate_context(expected,city,origin)


def persistence(context):
    raw=context[['raw_'+m for m in METRICS]].to_numpy(float)[-24:]
    rain=(raw[:,METRICS.index('precipitation_mm')]>=RAIN_THRESHOLD_MM).astype(float)
    return np.column_stack([raw,rain])


def validate_predictions(p):
    p=np.asarray(p,dtype=float)
    if p.shape!=(24,len(OUTPUTS)) or not np.isfinite(p).all():raise StoreError('Invalid 24-hour prediction shape or nonfinite output.')
    for i,m in enumerate(OUTPUTS):
        a=p[:,i];bounds={'temperature_c':(-100,70),'humidity_pct':(0,100),'wind_direction_deg':(0,360),'rain_probability':(0,1)}.get(m,(0,None))
        if (a<bounds[0]).any() or (bounds[1] is not None and (a>bounds[1]).any()) or (m=='wind_direction_deg' and (a>=360).any()):
            raise StoreError('Prediction outside physical bounds: '+m)
    return p


def validate_active(active,city):
    if not active or active.get('status')!='registered' or active.get('city')!=city or active.get('source_pair')!=SOURCE_PAIR or set(active.get('champions',{}))!=set(OUTPUTS):
        raise StoreError('No compatible registered champion manifest. Complete Step 14 cloud registration.')
    for e in active['champions'].values():
        family=e.get('model_name')
        if family not in FAMILIES or e.get('registry_name')!=PREFIX+family or int(e.get('model_version',0))<1 or not e.get('training_run_id'):
            raise StoreError('Invalid champion reference.')
    return active


def predict_bundle(registry,entry,context,city):
    family=entry['model_name'];path=download_model(registry,entry['registry_name'],entry['model_version'])
    meta=json.loads((path/'metadata.json').read_text(encoding='utf-8'))
    if meta.get('model_name')!=family or meta.get('run_id')!=entry['training_run_id'] or meta.get('source_pair')!=SOURCE_PAIR or meta.get('outputs')!=list(OUTPUTS) or meta.get('horizons')!=24:
        raise StoreError('Model bundle metadata does not match champion reference.')
    if family=='naive_24h':return persistence(context)
    if meta.get('city')!=city or meta.get('feature_columns')!=feature_columns():raise StoreError('Registered model city or feature schema differs.')
    if family=='random_forest':
        from agentweather.models.random_forest import predict_random_forest
        return predict_random_forest(joblib.load(path/'model.joblib'),context[feature_columns()].iloc[[-1]].to_numpy(dtype='float32'))[0]
    if family=='sarimax':
        from agentweather.models.sarimax import predict_sarimax
        return predict_sarimax(joblib.load(path/'model.joblib'),context,[len(context)-1])[0]
    if family=='lstm':
        import keras
        from agentweather.models.lstm import predict_lstm
        return predict_lstm(keras.models.load_model(path/'model.keras',compile=False),joblib.load(path/'preprocessing.joblib'),sequences(context,[len(context)-1]))[0]
    raise StoreError('Unknown model family.')


class ForecastLog:
    def __init__(self,store,city,run_id,clock):
        self.store=store;self.city=city;self.run_id=run_id;self.clock=clock
        self.decisions=[];self.failures=[]
    def flush(self):
        if self.failures:
            self.store.write_agent_logs('agent_failure_log',self.failures);self.failures.clear()
        if self.decisions:
            self.store.write_agent_logs('agent_decision_log',self.decisions);self.decisions.clear()
    def decision(self,decision,reason,*,status='ok',input_reference='',output_reference=''):
        self.decisions.append(dict(record_id=stable_id('decision',self.run_id,uuid4().hex),run_id=self.run_id,city=self.city,logged_at=iso(self.clock()),status=status,agent_name='Forecast Agent',decision=decision,reason=reason,input_reference=input_reference,output_reference=output_reference))
    def failure(self,exc,*,reference='',fallback='none',outcome='failed'):
        self.failures.append(dict(record_id=stable_id('failure',self.run_id,uuid4().hex),run_id=self.run_id,city=self.city,logged_at=iso(self.clock()),status='failed',agent_name='Forecast Agent',call_id=reference,error_type=type(exc).__name__,error=safe_error(exc),fallback=fallback,outcome=outcome))


def forecast_node(state,*,store,registry,city,lat,lon,timezone_name,context_provider=fetch_recent_context,predictor=predict_bundle,clock=now_utc):
    """Read state, acquire/verify latest features, predict and log. Return state updates.
    No LLM call is made in this node. A caller checkpoints the returned state.
    """
    run_id=state.get('run_id') or uuid4().hex;origin=pd.Timestamp(clock()).tz_convert('UTC').floor('h')
    log=ForecastLog(store,city,run_id,clock)
    try:
        print('[1/4] Loading registered champion manifest...',flush=True)
        active=validate_active(latest_champions(registry),city)
        log.decision('champions_loaded','Registered validation-selected model versions loaded.',input_reference=active['run_id'])
        print('[2/4] Fetching recent model input context...',flush=True)
        features,raw=context_provider(city=city,lat=lat,lon=lon,timezone_name=timezone_name,origin=origin,run_id=run_id,clock=clock)
        deferred=getattr(store,'deferred_writes',False) is True
        context_refs={}
        if deferred:
            expected=normalize('weather_features',features)
            context=validate_context(expected,city,origin)
            context_refs=store.stage_context(expected,raw)
            log.decision('context_staged',LIMITATION+' Input validated locally; cloud verification pending.',status=QUALITY,input_reference=iso(origin),output_reference=run_id)
        else:
            context=store_context(store,features,raw,city,origin)
            log.decision('context_verified',LIMITATION,status=QUALITY,input_reference=iso(origin),output_reference=run_id)
        print('[3/4] Generating predictions...',flush=True)
        cache={};fallbacks=[];rows=[];base=validate_predictions(persistence(context))
        for metric in OUTPUTS:
            entry=active['champions'][metric];identity=(entry['registry_name'],int(entry['model_version']))
            ref=f'{identity[0]} v{identity[1]}'
            if identity not in cache:
                try:
                    cache[identity]=(validate_predictions(predictor(registry,entry,context,city)),None)
                    log.decision('model_predicted','24 hourly predictions passed range and shape checks.',input_reference=ref)
                except Exception as exc:
                    cache[identity]=(base,safe_error(exc))
                    log.failure(exc,reference=ref,fallback='naive_24h',outcome='fallback_available')
                    log.decision('model_fallback','Selected model failed; use previous-day persistence.',status='degraded',input_reference=ref,output_reference='naive_24h')
            array,error=cache[identity];family=entry['model_name'] if error is None else 'naive_24h'
            version=str(identity[1]) if error is None else 'fallback-unregistered'
            status=QUALITY if error is None else QUALITY+'_baseline_fallback'
            if error is not None:fallbacks.append(metric)
            j=OUTPUTS.index(metric)
            log.decision('metric_selected',f'{metric}: {family}; {status}.',status=status,input_reference=ref,output_reference=run_id)
            for h in range(1,25):
                valid=origin+pd.Timedelta(hours=h)
                rows.append(dict(city=city,run_id=run_id,valid_at=iso(valid),data_cutoff=iso(origin),horizon_hours=h,metric=metric,prediction=float(array[h-1,j]),unit=UNITS[metric],model_name=family,model_version=version,status=status,state_json=json.dumps({'context_run_id':run_id,'source_pair':[WEATHER,AIR],'selected_model':ref,'quality':QUALITY,'limitation':LIMITATION})))
        # Batch decisions after forecast write instead of launching two jobs.
        issued=pd.Timestamp(clock()).tz_convert('UTC').floor('s')
        if issued<origin or issued>=origin+pd.Timedelta(hours=1):raise StoreError('Forecast processing crossed the next valid hour. Rerun; stale forecast not published.')
        for r in rows:r['issued_at']=iso(issued)
        print('[4/4] Saving forecast values and agent decisions...',flush=True)
        result=store.write_forecasts(rows)
        if deferred:
            if result.get('staged_rows')!=192:raise StoreError('Forecast ledger staging incomplete.')
            log.decision('forecast_staged','192 locally validated values staged; cloud commit/readback pending.',status=QUALITY,input_reference=run_id,output_reference=run_id)
        else:
            if result.get('uploaded_rows_verified')!=192:raise StoreError('Forecast ledger readback did not verify 192 records.')
            log.decision('forecast_saved','192 forecast values verified in Forecast Ledger.',status=QUALITY,input_reference=run_id,output_reference=run_id)
        log.flush()
        return {'run_id':run_id,'forecast_run_id':run_id,'forecast_status':QUALITY,'forecast_origin':iso(origin),'issued_at':iso(issued),'forecast_rows':len(rows),'forecast_records':rows,'context_run_id':run_id,'source_pair':[WEATHER,AIR],'forecast_limitation':LIMITATION,'fallback_metrics':fallbacks,'champion_run_id':active['run_id'], **({'context_raw_ids':context_refs,'context_raw_id_scheme':'aw-context-content-v1'} if deferred else {})}
    except Exception as exc:
        # No fabricated future values. Caller does not mark old forecasts current.
        try:
            log.failure(exc,reference=run_id);log.decision('forecast_failed',safe_error(exc),status='failed',input_reference=run_id)
            if os.getenv('AGENTWEATHER_BOUNDED_WRITES') != '1':
                log.flush()
            else:
                # Preserve the unsent records locally without another blocking cloud call.
                from agentweather.config import PROJECT_ROOT
                from agentweather.data.cleaning import atomic_write
                target=Path(PROJECT_ROOT)/'data'/'processed'/'pending_logs'/f'{run_id}.json'
                atomic_write(target,lambda f:json.dump({'agent_decision_log':log.decisions,'agent_failure_log':log.failures},f,indent=2,allow_nan=False))
        except Exception:
            pass  # Cloud outage may also prevent logging; caller exits nonzero.
        raise
