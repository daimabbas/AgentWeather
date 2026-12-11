"""Single-run batching for V2. No successful status before verified cloud flush."""
import json
import time
from collections import defaultdict
from pathlib import Path
import pandas as pd
from agentweather.data.store import SPECS, StoreError, normalize, stable_id, redact, quiet_sdk


class HourlyBatchStore:
    buffered_checkpoints = True
    def __init__(self, store, city, clock):
        if store.version != 2 or not store.uses_trino:
            raise StoreError('Fast hourly path requires Delta V2 + verified Trino.')
        self.store, self.city, self.clock = store, city, clock
        self.pending = defaultdict(list)
        self.live = {}
        self.last_checkpoint = None
        self.last_saved_at = None
        self.write_count = 0
        self.flush_failed = False

    def __getattr__(self, name): return getattr(self.store,name)

    def _write(self,name,frame):
        if frame.empty: return {'uploaded_rows_verified':0}
        begin=time.monotonic()
        result=self.store.write(name,frame,normalized=True)
        if result.get('uploaded_rows_verified') != len(frame):
            raise StoreError(f'{name}: incomplete verified write.')
        self.write_count+=1
        print(f'[TIMING] {name}: {len(frame)} rows committed and verified in {time.monotonic()-begin:.1f}s',flush=True)
        return result

    def stage_live(self,name,frame):
        if name not in ('weather_raw','air_quality_raw'): raise StoreError('Invalid live group.')
        if not frame.empty: self.live[name]=frame.copy()

    def write(self,name,frame,*,normalized=False,verify=True):
        incoming=frame.copy() if normalized else normalize(name,frame)
        expected=len(incoming)
        if name in self.live:
            incoming=pd.concat([self.live[name],incoming],ignore_index=True)
            if incoming.record_id.duplicated().any(): raise StoreError('Duplicate IDs in combined raw write.')
        result=self._write(name,incoming)
        if name in self.live: del self.live[name]
        # Only report rows belonging to this caller, not the staged live rows.
        return {**result,'uploaded_rows_verified':expected}

    def write_forecasts(self,records):
        frame=pd.DataFrame(records).rename(columns={'issued_at':'event_time'}).copy()
        frame['record_type']='forecast'
        frame['record_id']=[stable_id('forecast',r['city'],r['run_id'],r['valid_at'],r['metric'],r.get('model_version')) for r in records]
        return self.write('forecast_ledger',frame)

    def write_agent_logs(self,name,records):
        if name not in ('agent_decision_log','agent_call_log','agent_failure_log','drift_log','weather_alerts','weather_reports','ingestion_failure_log'):
            raise StoreError('Invalid hourly log group.')
        f=normalize(name,records)
        if not f.empty: self.pending[name].append(f)
        return {'staged_rows':len(f),'status':'staged_not_verified'}

    def save_state(self,*,city,run_id,saved_at,state,checkpoint_id):
        t=pd.Timestamp(saved_at).tz_convert('UTC')
        if self.last_saved_at is not None and t<=self.last_saved_at:
            t=self.last_saved_at+pd.Timedelta(milliseconds=1)
        self.last_saved_at=t
        row={'record_id':stable_id('state',city,run_id,checkpoint_id),'city':city,'run_id':run_id,
             'record_type':'state','event_time':t.isoformat(),'status':'saved','state_json':redact(json.dumps(state,allow_nan=False,ensure_ascii=False))}
        self.pending['forecast_ledger'].append(normalize('forecast_ledger',[row]))
        self.last_checkpoint=dict(state)
        # External dispatch must not happen until the cooldown marker is durable.
        if checkpoint_id=='drift_dispatch_attempt': self.flush()
        return {'status':'staged_not_verified'}

    def load_latest_state(self,city):
        with quiet_sdk(): groups=self.store.fs.get_feature_groups()
        if not any(g.name=='forecast_ledger' and g.version==2 for g in groups): return None
        f=self.store.trino_reader().query('forecast_ledger',['record_id','state_json'],scope='latest_state',city=city)
        return None if f.empty else json.loads(f.iloc[0].state_json)

    def read(self,name):
        # Only the drift node reads through this wrapper. Restrict the SQL to its
        # documented windows, not the growing archive of every hourly snapshot.
        return self.store.trino_reader().query(name,list(SPECS[name].schema),scope='drift',city=self.city,now=self.clock())

    def flush(self):
        if self.flush_failed:
            raise StoreError('Previous batch flush failed; refusing automatic replay of ambiguous writes.')
        try:
            for name in list(self.live):
                self._write(name,self.live[name]); del self.live[name]
            # Persist data and LLM results before decision records; final state
            # is the commit marker, written only after every log is verified.
            order=('ingestion_failure_log','weather_alerts','weather_reports','agent_call_log',
                   'agent_failure_log','drift_log','agent_decision_log','forecast_ledger')
            for name in order:
                if not self.pending.get(name): continue
                frame=pd.concat(self.pending[name],ignore_index=True)
                if frame.record_id.duplicated().any(): raise StoreError(f'{name}: duplicate staged record IDs.')
                self._write(name,frame); del self.pending[name]
        except Exception:
            self.flush_failed=True
            raise


class RunRegistry:
    """Cache only metadata and versioned model downloads for this one run."""
    class Model:
        def __init__(self,model,cache,key): self.model,self.cache,self.key=model,cache,key
        def __getattr__(self,name): return getattr(self.model,name)
        def download(self):
            if self.key not in self.cache:
                self.cache[self.key]=self.model.download()
            return self.cache[self.key]
    def __init__(self,registry): self.registry=registry;self.paths={};self.lists={};self.models={}
    def get_models(self,name):
        if name not in self.lists:
            self.lists[name]=[self.Model(m,self.paths,(name,int(m.version))) for m in self.registry.get_models(name)]
        return self.lists[name]
    def get_model(self,name,version):
        key=(name,int(version))
        if key not in self.models:
            m=self.registry.get_model(name,version=int(version))
            self.models[key]=None if m is None else self.Model(m,self.paths,key)
        return self.models[key]
