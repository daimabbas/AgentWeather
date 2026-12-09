"""Offline safeguards for Step 18; does not contact external services."""
import unittest
from unittest.mock import patch
from agentweather.data import store as s
from scripts.run_hourly import main
from test_feature_store import FakeFS,raw,CITY
from types import SimpleNamespace
import pandas as pd

class KafkaException(Exception):pass

class Tests(unittest.TestCase):
    def setUp(self):
        self.fs=FakeFS();self.store=s.FeatureStore(self.fs,feature_factory=SimpleNamespace)
        self.frame=s.prepare_raw('weather_raw',[pd.DataFrame([raw()]),pd.DataFrame([raw('open_meteo_era5')])],city=CITY)
        self.group=self.store.group('weather_raw');self.group.save(self.group.features)
    def test_transient_retry_same_ids(self):
        original=self.group.insert
        with patch.object(self.group,'insert',side_effect=[KafkaException('NOT_LEADER_FOR_PARTITION'),None]) as insert,patch.object(s.time,'sleep'):
            result=self.store.write('weather_raw',self.frame,normalized=True,verify=False)
        self.assertEqual(insert.call_count,2)
        self.assertTrue(insert.call_args_list[0].args[0].equals(insert.call_args_list[1].args[0]))
        self.assertFalse(insert.call_args.kwargs['write_options']['internal_kafka'])
        self.assertEqual(result['submitted_rows'],2)
    def test_permission_fails_without_retry_or_secret(self):
        with patch.object(self.group,'insert',side_effect=KafkaException('TOPIC_AUTHORIZATION_FAILED key=secret123')) as insert:
            with self.assertRaises(s.StoreError) as err:self.store.write('weather_raw',self.frame,normalized=True)
        self.assertIn('weather_raw write',str(err.exception));self.assertIn('TOPIC_AUTHORIZATION_FAILED',str(err.exception));self.assertNotIn('secret123',str(err.exception));self.assertEqual(insert.call_count,1)
    def test_unknown_kafka_error_not_retried(self):
        with patch.object(self.group,'insert',side_effect=KafkaException('private broker endpoint')) as insert:
            with self.assertRaises(s.StoreError) as err:self.store.write('weather_raw',self.frame,normalized=True)
        self.assertIn('unclassified',str(err.exception));self.assertNotIn('private broker',str(err.exception));self.assertEqual(insert.call_count,1)
    def test_ingestion_failure_uploads_logs_but_skips_graph(self):
        calls=[]
        def go(name):calls.append(name);return int(name=='scripts.ingest')
        self.assertEqual(main(go),1);self.assertEqual(calls,['scripts.ingest','scripts.sync_observations'])
    def test_failed_cloud_write_prevents_graph(self):
        calls=[]
        def go(name):calls.append(name);return int(name=='scripts.sync_observations')
        self.assertEqual(main(go),1);self.assertEqual(len(calls),2)
    def test_success_calls_graph(self):
        calls=[]
        def go(name):calls.append(name);return 0
        self.assertEqual(main(go),0);self.assertEqual(calls[-1],'scripts.run_agents')
    def test_graph_failure_propagates(self):
        self.assertEqual(main(lambda name:int(name=='scripts.run_agents')),1)


class SelectionWatermarkTests(unittest.TestCase):
    def test_candidate_only_run_does_not_advance_promotion_cutoff(self):
        from scripts.evaluate_models import selection_cutoff
        p=pd.DataFrame({'valid_at':pd.to_datetime(['2026-12-02T00:00:00Z'])})
        previous={'last_evaluated_target':'2026-12-01T00:00:00+00:00'}
        self.assertEqual(selection_cutoff(p,previous,[]),previous['last_evaluated_target'])
        self.assertEqual(selection_cutoff(p,previous,[{'promoted':False}]),'2026-12-02T00:00:00+00:00')

if __name__=='__main__':unittest.main()
