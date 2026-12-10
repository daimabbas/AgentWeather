"""Offline checks for the hourly Delta verification path; no cloud access."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
import pandas as pd
from agentweather.data import store as s
from agentweather.agents.forecast import store_context
from test_delta_migration import FS
from test_feature_store import raw, CITY
from test_forecast_agent import fresh, FakeStore, ORIGIN

class DeadlineTests(unittest.TestCase):
    def setUp(self):
        self.store=s.FeatureStore(FS(),version=2,feature_factory=SimpleNamespace)
        self.frame=s.prepare_raw('weather_raw',[pd.DataFrame([raw()]),pd.DataFrame([raw('open_meteo_era5')])],city=CITY)
        self.group=self.store.group('weather_raw')
        self.group.id=1
        self.store.fs.groups['weather_raw',2]=self.group
        self.group.data=self.frame.copy()
        self.query=Mock()
        self.group.get_feature=Mock()
        self.group.filter=Mock(return_value=self.query)

    def test_complete_filtered_read_skips_full_download(self):
        self.query.read.return_value=self.frame.copy()
        with patch.dict('os.environ',{'AGENTWEATHER_BOUNDED_WRITES':'1'}),patch.object(self.store,'read') as full:
            result,remaining=self.store._delta_readback('weather_raw',self.frame)
        self.assertEqual(result['uploaded_rows_verified'],2)
        self.assertIsNone(result['cloud_rows'])
        self.assertTrue(remaining.empty)
        full.assert_not_called()
        self.group.get_feature.assert_called_once_with('record_id')
        self.group.get_feature.return_value.isin.assert_called_once_with(self.frame.record_id.tolist())

    def test_partial_filter_requires_full_read(self):
        self.query.read.return_value=self.frame.head(1)
        with patch.dict('os.environ',{'AGENTWEATHER_BOUNDED_WRITES':'1'}),patch.object(self.store,'read',wraps=self.store.read) as full:
            result,remaining=self.store._delta_readback('weather_raw',self.frame)
        full.assert_called_once_with('weather_raw')
        self.assertEqual(result['uploaded_rows_verified'],2)
        self.assertEqual(result['cloud_rows'],2)

    def test_filter_does_not_bypass_value_checks(self):
        bad=self.frame.copy();bad.loc[0,'temperature_c']=999
        self.query.read.return_value=bad
        with patch.dict('os.environ',{'AGENTWEATHER_BOUNDED_WRITES':'1'}):
            with self.assertRaisesRegex(s.StoreError,'readback mismatch'):
                self.store._delta_readback('weather_raw',self.frame)

    def test_unsupported_filter_falls_back(self):
        self.query.read.side_effect=NotImplementedError('unsupported')
        with patch.dict('os.environ',{'AGENTWEATHER_BOUNDED_WRITES':'1'}):
            result,_=self.store._delta_readback('weather_raw',self.frame)
        self.assertEqual(result['uploaded_rows_verified'],2)

    def test_context_reuses_verified_inputs(self):
        store=FakeStore();features,raw=fresh()
        with patch.object(store,'read',side_effect=AssertionError('redundant full read')):
            result=store_context(store,features,raw,CITY,ORIGIN)
        self.assertEqual(len(result),49)

    def test_unverified_context_refused(self):
        store=FakeStore();features,raw=fresh()
        original=store.write
        def write(name,*args,**kwargs):
            result=original(name,*args,**kwargs)
            if name=='weather_features':result['uploaded_rows_verified']=48
            return result
        with patch.object(store,'write',side_effect=write):
            with self.assertRaisesRegex(s.StoreError,'not fully verified'):
                store_context(store,features,raw,CITY,ORIGIN)

if __name__=='__main__':unittest.main()
