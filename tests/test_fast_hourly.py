import os
import ssl
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock,patch
from types import SimpleNamespace
import pandas as pd
from agentweather.data.hourly_batch import HourlyBatchStore,RunRegistry
from agentweather.data.hourly_tls import configure_ca
from agentweather.data.store import StoreError, normalize
from agentweather.data.trino_reader import TrinoReader
from scripts.configure_fast_hourly import patch_hourly,runtime_requirements
from test_feature_store import raw,CITY,T

CLOCK=lambda:pd.Timestamp(T)
class BatchTests(unittest.TestCase):
    def setUp(self):
        self.store=Mock(version=2,uses_trino=True)
        self.store.write.side_effect=lambda name,frame,**kw:{'uploaded_rows_verified':len(frame)}
        self.batch=HourlyBatchStore(self.store,CITY,CLOCK)
    def log(self,i):
        return dict(record_id=str(i),run_id='r',city=CITY,logged_at=T,agent_name='test',decision='test',status='ok')
    def test_raw_merge_single_verified_write(self):
        live=normalize('weather_raw',[dict(raw(),record_id='live')]);context=normalize('weather_raw',[dict(raw(),record_id='context')])
        self.batch.stage_live('weather_raw',live)
        result=self.batch.write('weather_raw',context,normalized=True)
        self.assertEqual(result['uploaded_rows_verified'],1)
        self.assertEqual(len(self.store.write.call_args.args[1]),2)
        self.assertEqual(self.store.write.call_count,1)
        self.assertFalse(self.batch.live)
    def test_logs_and_checkpoints_batched_and_final_state_last(self):
        for i in range(20):self.batch.write_agent_logs('agent_decision_log',[self.log(i)])
        for node in ('forecast','alert','report','drift'):
            self.batch.save_state(city=CITY,run_id='r',saved_at=T,state={'graph_status':'complete' if node=='drift' else 'running'},checkpoint_id=node)
        self.store.write.assert_not_called()
        self.batch.flush()
        calls=self.store.write.call_args_list
        self.assertEqual([c.args[0] for c in calls],['agent_decision_log','forecast_ledger'])
        self.assertEqual([len(c.args[1]) for c in calls],[20,4])
        self.assertTrue(calls[-1].args[1].event_time.is_monotonic_increasing)
        self.assertFalse(self.batch.pending)
    def test_dispatch_marker_durable_before_return(self):
        self.batch.write_agent_logs('agent_decision_log',[self.log(1)])
        self.batch.save_state(city=CITY,run_id='r',saved_at=T,state={'retraining_status':'dispatch_attempting'},checkpoint_id='drift_dispatch_attempt')
        self.assertEqual([c.args[0] for c in self.store.write.call_args_list],['agent_decision_log','forecast_ledger'])
    def test_failed_log_does_not_publish_state(self):
        self.batch.write_agent_logs('agent_decision_log',[self.log(1)])
        self.batch.save_state(city=CITY,run_id='r',saved_at=T,state={'graph_status':'complete'},checkpoint_id='drift')
        self.store.write.return_value={};self.store.write.side_effect=None
        with self.assertRaises(StoreError):self.batch.flush()
        self.assertEqual(self.store.write.call_count,1)
        self.assertTrue(self.batch.flush_failed)
        self.assertTrue(self.batch.pending['forecast_ledger'])
        with self.assertRaisesRegex(StoreError,'refusing automatic replay'):self.batch.flush()
        self.assertEqual(self.store.write.call_count,1)
    def test_registry_download_reused(self):
        reg=Mock();model=Mock(version=1);model.download.return_value='/models/v1';reg.get_models.return_value=[model];reg.get_model.return_value=model
        r=RunRegistry(reg);self.assertEqual(r.get_models('x')[0].download(),r.get_model('x',1).download());model.download.assert_called_once()

class SQLTests(unittest.TestCase):
    def setUp(self):
        self.route=Mock(cafile='/trusted/ca.pem')
        route_patch=patch('agentweather.data.trino_reader.resolve_verified_route',return_value=self.route)
        route_patch.start();self.addCleanup(route_patch.stop)
    def test_reuse_and_filtered_drift_sql(self):
        project=Mock();api=project.get_trino_api.return_value;conn=api.connect.return_value;c=conn.cursor.return_value;c.description=[('record_id',)];c.fetchall.return_value=[]
        with patch.dict(os.environ,{'AGENTWEATHER_FAST_HOURLY':'1','AGENTWEATHER_TRINO_CA_FILE':'/trusted/ca.pem'}):
            r=TrinoReader(project,'test_featurestore')
            r.query('forecast_ledger',['record_id'],scope='drift',city=CITY,now=CLOCK())
            sql,params=c.execute.call_args.args
            self.assertIn('"horizon_hours" = 24',sql);self.assertEqual(params[0],CITY)
            r.query('forecast_ledger',['record_id'],scope='latest_state',city=CITY)
            self.assertIn('LIMIT 1',c.execute.call_args.args[0]);api.connect.assert_called_once()
            self.assertEqual(api.connect.call_args.kwargs['verify'],'/trusted/ca.pem');r.close();conn.close.assert_called_once()
    def test_tls_failure_stops_and_retains_verify(self):
        project=Mock();api=project.get_trino_api.return_value;conn=api.connect.return_value
        conn.cursor.return_value.execute.side_effect=ssl.SSLCertVerificationError('bad certificate')
        with patch.dict(os.environ,{'AGENTWEATHER_FAST_HOURLY':'1','AGENTWEATHER_TRINO_CA_FILE':''}):
            reader=TrinoReader(project,'test_featurestore')
            with self.assertRaisesRegex(StoreError,'TLS verify_code'):reader.query('weather_raw',['record_id'])
            self.assertEqual(api.connect.call_args.kwargs['verify'],'/trusted/ca.pem')
            self.assertIsNone(reader._connection)
    def test_no_ca_no_tls_bypass(self):
        with TemporaryDirectory() as path,patch.dict(os.environ,{'HOPSWORKS_TRINO_CA_PEM':''}):self.assertIsNone(configure_ca(path))
    def test_invalid_operator_ca_rejected(self):
        with TemporaryDirectory() as path,patch.dict(os.environ,{'HOPSWORKS_TRINO_CA_PEM':'bad certificate'}):
            with self.assertRaises(ValueError):configure_ca(path)

class WorkflowTests(unittest.TestCase):
    def test_keep_cron_and_env_and_idempotence(self):
        p=Path(__file__).resolve().parents[1]/'.github/workflows/hourly.yml';text=p.read_text();new=patch_hourly(text)
        self.assertIn('AGENTWEATHER_STORAGE_VERSION:',new);self.assertIn('cron:',new)
        self.assertEqual(patch_hourly(new),new)
        self.assertIn('actions/cache@v4',new);self.assertIn('scripts.run_hourly_fast',new)
    def test_runtime_keeps_models(self):
        text=(Path(__file__).resolve().parents[1]/'requirements-ci.txt').read_text();new=runtime_requirements(text)
        self.assertIn('tensorflow',new);self.assertIn('statsmodels',new);self.assertIn('hopsworks[python]',new);self.assertNotIn('\nshap',new)

if __name__=='__main__':unittest.main()
