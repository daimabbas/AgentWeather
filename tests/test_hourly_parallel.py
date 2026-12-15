import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Lock, Barrier
from unittest.mock import Mock, patch
from types import SimpleNamespace
import pandas as pd
from agentweather.data.hourly_parallel import ConcurrentHourlyStore, raw_content_ids, write_missing
from agentweather.data.store import StoreError, normalize, SPECS
from agentweather.agents.forecast import forecast_node, persistence
from agentweather.agents.ledger import checkpoint
from test_forecast_agent import fresh, context, manifest, CLOCK, ORIGIN
from test_feature_store import raw, CITY, T

class ContentTests(unittest.TestCase):
    def test_unchanged_estimate_reuses_id_revision_gets_new_id(self):
        _,r=fresh();f=r['weather_raw'];a=raw_content_ids('weather_raw',f)
        b=f.copy();b['ingested_at']=pd.to_datetime(b.ingested_at,utc=True)+pd.Timedelta(hours=1);b['record_id']=['new-run-id-'+str(i) for i in range(len(b))]
        c=raw_content_ids('weather_raw',b)
        self.assertEqual(a.record_id.tolist(),c.record_id.tolist())
        b.loc[0,'temperature_c']+=1
        d=raw_content_ids('weather_raw',b)
        self.assertNotEqual(d.record_id.iloc[0],a.record_id.iloc[0]);self.assertEqual(d.record_id.iloc[1:].tolist(),a.record_id.iloc[1:].tolist())
    def test_actual_observation_cannot_be_content_addressed(self):
        with self.assertRaises(StoreError):raw_content_ids('weather_raw',[dict(raw(),record_id='x')])
    def test_skip_exact_reused_context(self):
        _,r=fresh();f=raw_content_ids('weather_raw',r['weather_raw']);a=f.copy();a['ingested_at']-=pd.Timedelta(hours=1)
        store=Mock();store.group.return_value=SimpleNamespace(id=1);store.read_trino.return_value=a
        result=write_missing(store,'weather_raw',f)
        self.assertEqual(result,{'verified':49,'written':0,'reused':49});store.write.assert_not_called()
    def test_write_only_missing_and_verify(self):
        _,r=fresh();f=raw_content_ids('weather_raw',r['weather_raw']);store=Mock();store.group.return_value=SimpleNamespace(id=1);store.read_trino.return_value=f.iloc[:48];store.write.return_value={'uploaded_rows_verified':1}
        result=write_missing(store,'weather_raw',f)
        self.assertEqual(result,{'verified':49,'written':1,'reused':48});self.assertEqual(store.write.call_args.args[1].record_id.tolist(),f.record_id.iloc[-1:].tolist())
    def test_conflict_and_read_failure_never_write(self):
        _,r=fresh();f=raw_content_ids('weather_raw',r['weather_raw']);store=Mock();store.group.return_value=SimpleNamespace(id=1);a=f.copy();a.loc[0,'temperature_c']+=10;store.read_trino.return_value=a
        with self.assertRaisesRegex(StoreError,'mismatch'):write_missing(store,'weather_raw',f)
        store.write.assert_not_called();store.read_trino.side_effect=StoreError('unavailable')
        with self.assertRaises(StoreError):write_missing(store,'weather_raw',f)
        store.write.assert_not_called()
    def test_new_group_and_incomplete_verification(self):
        _,r=fresh();f=raw_content_ids('weather_raw',r['weather_raw']);store=Mock();store.group.return_value=SimpleNamespace(id=None);store.write.return_value={'uploaded_rows_verified':48}
        with self.assertRaisesRegex(StoreError,'incomplete'):write_missing(store,'weather_raw',f)
        store.read_trino.assert_not_called()

class BatchTests(unittest.TestCase):
    def setUp(self):
        self.store=Mock(version=2,uses_trino=True)
        self.batch=ConcurrentHourlyStore(self.store,CITY,CLOCK,workers=3,executor_factory=lambda:ThreadPoolExecutor(max_workers=3));self.addCleanup(self.batch.close)
    def stage(self):
        f,r=fresh();self.batch.stage_context(normalize('weather_features',f),r)
        self.batch.save_state(city=CITY,run_id='r',saved_at=CLOCK(),state={'graph_status':'complete'},checkpoint_id='drift')
    def test_parallel_context_and_ledger_last(self):
        self.stage();barrier=Barrier(3,timeout=5);lock=Lock();finished=[]
        def worker(name,f):
            if name!='forecast_ledger':
                barrier.wait()
                with lock:finished.append(name)
            else:self.assertEqual(set(finished),{'weather_raw','air_quality_raw','weather_features'})
            return {'verified':len(f),'written':len(f),'reused':0}
        with patch('agentweather.data.hourly_parallel.commit_worker',side_effect=worker):self.batch.flush()
        self.assertEqual(self.batch.write_count,4);self.assertFalse(self.batch.pending)
    def test_failure_prevents_ledger_commit(self):
        self.stage();seen=[]
        def worker(name,f):
            seen.append(name)
            if name=='weather_raw':raise StoreError('write failed')
            return {'verified':len(f),'written':len(f),'reused':0}
        with patch('agentweather.data.hourly_parallel.commit_worker',side_effect=worker):
            with self.assertRaisesRegex(StoreError,'ledger not published'):self.batch.flush()
            self.assertNotIn('forecast_ledger',seen)
            with self.assertRaisesRegex(StoreError,'no automatic replay'):self.batch.flush()
    def test_forecast_computes_without_cloud_writes_and_refs_checkpoint(self):
        with patch('agentweather.agents.forecast.latest_champions',return_value=manifest()):
            result=forecast_node({'run_id':'run1','city':CITY},store=self.batch,registry=object(),city=CITY,lat=24.8,lon=67.,timezone_name='Asia/Karachi',context_provider=context,predictor=lambda r,e,f,c:persistence(f),clock=CLOCK)
        self.assertEqual(result['forecast_rows'],192);self.assertEqual(len(result['context_raw_ids']['weather_raw']),49)
        self.assertEqual(len(self.batch.pending['forecast_ledger'][0]),192)
        self.store.write.assert_not_called();self.assertIsNone(self.batch.executor)
        decisions=pd.concat(self.batch.pending['agent_decision_log']);self.assertIn('forecast_staged',set(decisions.decision));self.assertNotIn('forecast_saved',set(decisions.decision))
        checkpoint(self.batch,{**result,'city':CITY,'graph_status':'complete'},'drift',CLOCK)
        ledger=self.batch._combined('forecast_ledger');self.assertEqual(len(ledger),193)
        state=json.loads(ledger.loc[ledger.record_type.eq('state'),'state_json'].iloc[0]);self.assertEqual(state['context_raw_ids'],result['context_raw_ids'])
    def test_drift_reads_include_current_staged_data(self):
        f,r=fresh();norm=normalize('weather_features',f);self.store.trino_reader.return_value.query.return_value=norm.iloc[:0]
        self.batch.stage_context(norm,r);self.assertEqual(len(self.batch.read('weather_features')),49)
    def test_live_and_context_one_batch(self):
        f,r=fresh();self.batch.stage_context(normalize('weather_features',f),r)
        self.batch.stage_live('weather_raw',normalize('weather_raw',[dict(raw(),record_id='live')]))
        self.assertEqual(len(self.batch._combined('weather_raw')),50)
    def test_dispatch_marker_still_durable(self):
        with patch('agentweather.data.hourly_parallel.commit_worker',side_effect=lambda n,f:{'verified':len(f),'written':len(f),'reused':0}) as worker:
            self.batch.save_state(city=CITY,run_id='r',saved_at=CLOCK(),state={'retraining_status':'dispatch_attempting'},checkpoint_id='drift_dispatch_attempt')
            self.assertEqual(worker.call_args.args[0],'forecast_ledger');self.assertFalse(self.batch.pending)

if __name__=='__main__':unittest.main()
