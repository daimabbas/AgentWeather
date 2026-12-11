"""Offline tests for SQL routing, value verification and safe cutover."""
import os
from pathlib import Path
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import pandas as pd
from agentweather.data import store as s
from agentweather.data.trino_reader import TrinoReader, identifier
from scripts.probe_trino_read import probe
from scripts.configure_trino_workflows import patch_workflow, main as patch_all, ANCHORS
from test_delta_migration import FS
from test_feature_store import raw, CITY


class TrinoTests(unittest.TestCase):
    def setUp(self):
        self.env=patch.dict(os.environ, {'AGENTWEATHER_V2_READ_ENGINE':'trino'})
        self.env.start(); self.addCleanup(self.env.stop)
        self.fs=FS(); self.fs.name='daim_agentweather_featurestore'
        self.project=Mock()
        self.route=Mock(cafile='/test/trusted-ca.pem')
        route_patch=patch('agentweather.data.trino_reader.resolve_verified_route',return_value=self.route)
        route_patch.start(); self.addCleanup(route_patch.stop)
        self.store=s.FeatureStore(self.fs,version=2,feature_factory=SimpleNamespace,project=self.project)
        self.conn=self.project.get_trino_api.return_value.connect.return_value
        self.cursor=self.conn.cursor.return_value
        self.frame=s.prepare_raw('weather_raw',[pd.DataFrame([raw()]),pd.DataFrame([raw('open_meteo_era5')])],city=CITY)
        self.group=self.store.group('weather_raw')
        self.group.insert(self.frame)

    def result(self, frame):
        self.cursor.description=[(c,) for c in frame.columns]
        self.cursor.fetchall.return_value=list(frame.itertuples(index=False,name=None))

    def test_full_read_uses_trino_not_arrow(self):
        self.result(self.frame)
        with patch.object(self.group,'read',side_effect=AssertionError('Flight not allowed')):
            got=self.store.read('weather_raw')
        self.assertEqual(s.check_readback('weather_raw',self.frame,got)['uploaded_rows_verified'],2)
        self.assertIn('"delta"."daim_agentweather_featurestore"."weather_raw_2"',self.cursor.execute.call_args.args[0])
        self.assertTrue(self.project.get_trino_api.return_value.connect.call_args.kwargs['verify'])
        self.cursor.close.assert_called_once();self.conn.close.assert_called_once()

    def test_primary_key_lookup_is_parameterized(self):
        self.result(self.frame[['record_id']])
        keys=self.store.existing_record_ids('weather_raw',self.frame.record_id)
        self.assertEqual(keys,set(self.frame.record_id))
        sql,params=self.cursor.execute.call_args.args
        self.assertIn('WHERE "record_id" IN (?, ?)',sql)
        self.assertEqual(params,sorted(keys))
        self.assertNotIn(params[0],sql)

    def test_invalid_identifier_and_projection_rejected(self):
        with self.assertRaises(ValueError):identifier('bad;DROP')
        with self.assertRaises(s.StoreError):self.store.read_trino('weather_raw',['bad_column'])
        self.cursor.execute.assert_not_called()

    def test_empty_keys_do_not_query(self):
        self.assertTrue(self.store.read_trino('weather_raw',['record_id'],ids=[]).empty)
        self.cursor.execute.assert_not_called()

    def test_exact_verified_write_has_no_flight_read(self):
        self.result(self.frame)
        with patch.object(self.group,'read',side_effect=AssertionError('Flight not allowed')):
            got=self.store.write('weather_raw',self.frame,normalized=True)
        self.assertEqual(got['uploaded_rows_verified'],2)
        self.assertIsNone(got['cloud_rows'])

    def test_changed_value_refused(self):
        wrong=self.frame.copy();wrong.loc[0,'temperature_c']=999
        self.result(wrong)
        with self.assertRaisesRegex(s.StoreError,'readback mismatch'):
            self.store._delta_readback('weather_raw',self.frame)

    def test_transport_failure_does_not_resubmit(self):
        self.cursor.execute.side_effect=TimeoutError('secret credentials')
        with patch.object(self.group,'insert',wraps=self.group.insert) as insert,patch.object(self.group,'read') as read:
            with self.assertRaises(s.StoreError) as caught:self.store.write('weather_raw',self.frame,normalized=True)
            self.assertNotIn('secret credentials',str(caught.exception))
            insert.assert_called_once();read.assert_not_called()

    def test_read_only_retry_is_bounded(self):
        self.result(self.frame)
        self.cursor.execute.side_effect=[TimeoutError('temporary'),None]
        with patch('agentweather.data.trino_reader.time.sleep'):
            got=self.store.read('weather_raw')
        self.assertEqual(len(got),2)
        self.assertEqual(self.cursor.execute.call_count,2)

    def test_empty_read_is_not_verified(self):
        self.result(self.frame.head(0))
        result,missing=self.store._delta_readback('weather_raw',self.frame)
        self.assertIsNone(result);self.assertEqual(len(missing),2)

    def test_duplicate_keys_rejected(self):
        self.result(pd.concat([self.frame,self.frame],ignore_index=True))
        with self.assertRaisesRegex(s.StoreError,'duplicate record IDs'):
            self.store.read('weather_raw')

    def test_v1_does_not_use_trino(self):
        self.assertFalse(s.FeatureStore(self.fs,version=1,project=self.project).uses_trino)

    def test_probe_verifies_complete_batch(self):
        batch=s.normalize('air_quality_raw',[dict(record_id=f'key-{i}',city=CITY,station_id='model',source='open_meteo_cams_global_recent',observed_at=t,ingested_at='2026-12-10T23:24:11Z',aqi=100,uv_index=0) for i,t in enumerate(pd.date_range('2026-12-08T23:00Z',periods=49,freq='h'))])
        self.result(batch)
        self.assertEqual(probe(self.store,CITY)['uploaded_rows_verified'],49)
        self.assertEqual(self.cursor.execute.call_count,2)

    def test_probe_rejects_partial_batch(self):
        self.result(s.normalize('air_quality_raw',[dict(record_id='one',city=CITY,station_id='model',source='open_meteo_cams_global_recent',observed_at='2026-12-10T23:00Z',ingested_at='2026-12-10T23:24:11Z',aqi=100,uv_index=0)]))
        with self.assertRaisesRegex(s.StoreError,'No complete'):
            probe(self.store,CITY)


class WorkflowTests(unittest.TestCase):
    def test_patch_preserves_schedule_and_is_idempotent(self):
        import yaml
        root=Path(__file__).resolve().parents[1]/'.github'/'workflows'
        for name in ANCHORS:
            original=(root/name).read_text()
            updated=patch_workflow(original.replace("'17 * * * *'","'23 * * * *'"),name)
            self.assertEqual(patch_workflow(updated,name),updated)
            yaml.safe_load(updated)
            if name=='hourly.yml':
                if 'scripts.run_hourly_fast' in updated:
                    self.assertIn('AGENTWEATHER_V2_READ_ENGINE:',updated)
                    self.assertNotIn('Verify Trino AQI read before new writes',updated)
                else:
                    self.assertLess(updated.index('Verify Trino AQI read before new writes'),updated.index(ANCHORS[name]))

    def test_bad_anchor_does_not_partially_write(self):
        with TemporaryDirectory() as directory:
            root=Path(directory); folder=root/'.github'/'workflows';folder.mkdir(parents=True)
            original='      AGENTWEATHER_STORAGE_VERSION: 2\n'+ANCHORS['hourly.yml']+'\n'
            (folder/'hourly.yml').write_text(original)
            (folder/'training.yml').write_text('invalid')
            with self.assertRaises(ValueError):patch_all(root)
            self.assertEqual((folder/'hourly.yml').read_text(),original)

if __name__=='__main__':unittest.main()
