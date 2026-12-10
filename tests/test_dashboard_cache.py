import json
import os
import sys
import tempfile
import types
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
from dashboard import data_access as d


class CacheTests(unittest.TestCase):
    def setUp(self):
        d.clear_read_cache()
        self.addCleanup(d.clear_read_cache)
        self.env = patch.dict(os.environ, {'AGENTWEATHER_STORAGE_VERSION':'2', 'HOPSWORKS_PROJECT':'test', 'HOPSWORKS_API_KEY':'test-key'})
        self.env.start(); self.addCleanup(self.env.stop)
        self.store = Mock()
        self.registry = Mock()
        self.groups = set(g for gs in d.GROUPS.values() for g in gs)
        self.connect = patch.object(d, '_connect', return_value=(self.store,self.registry,self.groups)).start()
        self.addCleanup(patch.stopall)
        self.read = patch.object(d, '_read_group', side_effect=lambda store,group,city: pd.DataFrame({'group':[group],'value':[1]})).start()
        self.bundle = patch.object(d, '_read_registry', return_value={'active':{'run_id':'r1'},'explanations':pd.DataFrame({'feature':['x']}),'explanation_error':None}).start()

    def test_overview_forecast_navigation_no_duplicate_reads(self):
        first = d.load_cloud('Overview','Karachi')
        self.assertEqual(self.read.call_count,4)
        self.assertFalse(first['cache_hit'])
        self.assertTrue(d.page_cached('24-hour forecasts','Karachi'))
        second = d.load_cloud('24-hour forecasts','Karachi')
        self.assertTrue(second['cache_hit'])
        self.assertEqual(self.read.call_count,4)
        self.assertEqual(self.connect.call_count,1)
        self.assertEqual(second['fetched_at'],first['fetched_at'])

    def test_theme_rerun_same_page_cached(self):
        d.load_cloud('Overview','Karachi')
        self.assertTrue(d.load_cloud('Overview','Karachi')['cache_hit'])
        self.assertEqual(self.read.call_count,4)

    def test_agent_activity_only_missing_call_log(self):
        d.load_cloud('Overview','Karachi')
        d.load_cloud('Agent activity','Karachi')
        self.assertEqual(self.read.call_count,5)
        self.assertEqual(self.read.call_args.args[1],'agent_call_log')

    def test_model_and_explainability_share_bundle(self):
        m = d.load_cloud('Model performance','Karachi')
        e = d.load_cloud('Explainability','Karachi')
        self.assertEqual(self.bundle.call_count,1)
        self.assertEqual(self.read.call_count,1)
        self.assertEqual(self.connect.call_count,1)
        self.assertTrue(m['explanations'].empty)
        self.assertEqual(e['explanations'].feature.tolist(),['x'])

    def test_cache_isolation_by_storage_version_city_and_key(self):
        d.load_cloud('24-hour forecasts','Karachi')
        os.environ['AGENTWEATHER_STORAGE_VERSION']='1'
        self.assertFalse(d.page_cached('24-hour forecasts','Karachi'))
        d.load_cloud('24-hour forecasts','Karachi')
        self.assertFalse(d.page_cached('24-hour forecasts','Lahore'))
        os.environ['HOPSWORKS_API_KEY']='new-test-key'
        self.assertFalse(d.page_cached('24-hour forecasts','Karachi'))
        self.assertEqual(self.connect.call_count,2)

    def test_returned_frame_cannot_mutate_cache(self):
        a = d.load_cloud('Overview','Karachi')
        a['tables']['forecast_ledger'].loc[0,'value']=999
        b = d.load_cloud('Overview','Karachi')
        self.assertEqual(b['tables']['forecast_ledger'].value.tolist(),[1])

    def test_missing_group_retried_early_without_reloading_other_tables(self):
        self.groups.remove('weather_alerts')
        with patch.object(d.time,'monotonic',return_value=10):
            a=d.load_cloud('Overview','Karachi')
        self.assertIn('weather_alerts',a['errors'])
        self.assertEqual(self.read.call_count,3)
        self.groups.add('weather_alerts')
        with patch.object(d.time,'monotonic',return_value=26):
            b=d.load_cloud('Overview','Karachi')
        self.assertNotIn('weather_alerts',b['errors'])
        self.assertEqual(self.read.call_count,4)

    def test_core_pair_retried_together_after_expiry(self):
        with patch.object(d.time,'monotonic',return_value=10):
            d.load_cloud('24-hour forecasts','Karachi')
        with patch.object(d.time,'monotonic',return_value=311):
            d.load_cloud('24-hour forecasts','Karachi')
        self.assertEqual(self.read.call_count,4)

    def test_history_longer_ttl(self):
        with patch.object(d.time,'monotonic',return_value=10):
            d.load_cloud('Historical EDA','Karachi')
        with patch.object(d.time,'monotonic',return_value=500):
            self.assertTrue(d.page_cached('Historical EDA','Karachi'))
            d.load_cloud('Historical EDA','Karachi')
        self.assertEqual(self.read.call_count,1)

    def test_failed_refresh_never_uses_expired_snapshot(self):
        with patch.object(d.time,'monotonic',return_value=10):
            d.load_cloud('24-hour forecasts','Karachi')
        self.connect.side_effect=ConnectionError('private diagnostic')
        with patch.object(d.time,'monotonic',return_value=311):
            b=d.load_cloud('24-hour forecasts','Karachi')
        self.assertFalse(b['tables'])
        self.assertIsNone(b['fetched_at'])
        self.assertEqual(b['errors']['connection'],'ConnectionError')


class ProjectionTests(unittest.TestCase):
    def test_history_projection_keeps_only_modeled_rows_and_columns(self):
        store=Mock();store.version=2
        fg=store.fs.get_feature_group.return_value
        rows=[]
        for city,dataset in [('Karachi',d.HISTORICAL),('Karachi','live'),('Lahore',d.HISTORICAL)]:
            rows.append({'city':city,'dataset':dataset,'weather_source':'open_meteo_era5','air_source':'open_meteo_cams_global', **{c:1 for c in d._history_columns()}})
        fg.select.return_value.read.return_value=pd.DataFrame(rows)
        module=types.SimpleNamespace(quiet_sdk=nullcontext)
        with patch.dict(sys.modules,{'agentweather.data.store':module}):
            out=d._read_group(store,'weather_features','Karachi')
        self.assertEqual(len(out),1)
        self.assertEqual(out.columns.tolist(),d._history_columns())
        store.read.assert_not_called()

    def test_projection_falls_back_to_existing_sdk_read(self):
        store=Mock();store.version=2
        store.fs.get_feature_group.return_value.select.side_effect=RuntimeError('unsupported')
        store.read.return_value=pd.DataFrame([{'city':'Karachi','dataset':d.HISTORICAL,'weather_source':'open_meteo_era5','air_source':'open_meteo_cams_global', **{c:1 for c in d._history_columns()}}])
        with patch.dict(sys.modules,{'agentweather.data.store':types.SimpleNamespace(quiet_sdk=nullcontext)}):
            out=d._read_group(store,'weather_features','Karachi')
        self.assertEqual(len(out),1)
        store.read.assert_called_once_with('weather_features')

    def test_same_registry_version_does_not_download_again(self):
        d.clear_read_cache();self.addCleanup(d.clear_read_cache)
        model=Mock();model.version=4
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp);(path/'explanations').mkdir()
            (path/'champion_manifest.json').write_text(json.dumps({'city':'Karachi','status':'registered','run_id':'r','champions':{}}))
            pd.DataFrame([{'model_name':'random_forest','method':'SHAP','metric':'aqi','horizon_hours':1,'feature':'x','importance':1.0}]).to_csv(path/'explanations/model_explanations.csv',index=False)
            model.download.return_value=tmp
            with patch.dict(sys.modules,{'agentweather.data.store':types.SimpleNamespace(quiet_sdk=nullcontext),'agentweather.models.registry':types.SimpleNamespace(versions=lambda *args:[model])}):
                d._read_registry(None,('scope',),'Karachi')
                d._read_registry(None,('scope',),'Karachi')
            model.download.assert_called_once()

if __name__=='__main__': unittest.main()
