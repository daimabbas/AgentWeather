import json
import unittest
from unittest.mock import patch, Mock
import pandas as pd
from dashboard import snapshot as s, data_access as d
from scripts.publish_dashboard_snapshot import publish_data

NOW=pd.Timestamp.now(tz='UTC').floor('min')
ORIGIN=NOW.floor('h')-pd.Timedelta(hours=1) if NOW.minute<5 else NOW.floor('h')
ISSUE=ORIGIN+pd.Timedelta(minutes=2)

def inputs():
    ledger=pd.DataFrame([dict(record_type='forecast',run_id='run-1',event_time=ISSUE,data_cutoff=ORIGIN,valid_at=ORIGIN+pd.Timedelta(hours=h),horizon_hours=h,metric=m,prediction=.3 if m=='rain_probability' else 10,model_name='random_forest',model_version='1',status='experimental',state_json='PRIVATE_STATE') for m in d.METRICS for h in range(1,25)])
    decisions=pd.DataFrame([dict(run_id='run-1',logged_at=ISSUE+pd.Timedelta(seconds=1),agent_name='Forecast Agent',decision='forecast_saved',status='ok',reason='PRIVATE_REASON')])
    return {'forecast_ledger':ledger,'agent_decision_log':decisions}

def make(tables=None,errors=None,previous=None,hourly=None):
    return publish_data('Karachi',2,inputs() if tables is None else tables,errors or {},None,pd.DataFrame(),now=NOW,previous=previous,hourly=hourly)

class SnapshotTests(unittest.TestCase):
    def setUp(self):
        s.clear_snapshot_cache(); self.addCleanup(s.clear_snapshot_cache)
        self.env=patch.dict('os.environ',{'AGENTWEATHER_HOURLY_RESULT':''});self.env.start();self.addCleanup(self.env.stop)
    def test_complete_roundtrip(self):
        p=make();f=s.forecast_from_snapshot(s.decode(json.loads(json.dumps(p)),'Karachi',2),NOW)
        self.assertEqual(len(f['frame']),192);self.assertTrue(f['fresh'])
    def test_no_private_state_or_reason(self):
        p=make();text=json.dumps(p)
        self.assertNotIn('PRIVATE_STATE',text);self.assertNotIn('PRIVATE_REASON',text);self.assertNotIn('state_json',text)
    def test_public_llm_projection(self):
        t=inputs();t['agent_call_log']=pd.DataFrame([dict(agent_name='Weather Report Agent',logged_at=ISSUE,model='model',status='ok',prompt='PRIVATE_PROMPT',response='PRIVATE_RESPONSE',error='PRIVATE_ERROR',latency_ms=4)])
        text=json.dumps(make(t));self.assertNotIn('PRIVATE_',text);self.assertIn('latency_ms',text)
    def test_newer_failed_attempt_demotes_batch(self):
        t=inputs();t['agent_decision_log']=pd.concat([t['agent_decision_log'],pd.DataFrame([dict(run_id='run-2',logged_at=ISSUE+pd.Timedelta(minutes=1),agent_name='Forecast Agent',decision='forecast_failed',status='failed')])]);p=make(t)
        self.assertFalse(s.forecast_from_snapshot(s.decode(p,'Karachi',2),NOW)['fresh'])
    def test_newer_partial_batch_demotes(self):
        t=inputs();extra=t['forecast_ledger'].head(2).assign(run_id='run-2',event_time=ISSUE+pd.Timedelta(minutes=1));t['forecast_ledger']=pd.concat([t['forecast_ledger'],extra]);p=make(t)
        self.assertFalse(s.forecast_from_snapshot(s.decode(p,'Karachi',2),NOW)['fresh'])
    def test_missing_core_preserves_prior_but_not_fresh(self):
        first=make();p=make({}, {'forecast_ledger':'Cloud read unavailable','agent_decision_log':'Cloud read unavailable'},first)
        f=s.forecast_from_snapshot(s.decode(p,'Karachi',2),NOW)
        self.assertFalse(f['fresh']);self.assertEqual(len(f['frame']),192)
    def test_missing_decisions_not_current(self):
        t=inputs();del t['agent_decision_log'];p=make(t,{'agent_decision_log':'Group not created yet'})
        self.assertFalse(s.forecast_from_snapshot(s.decode(p,'Karachi',2),NOW)['fresh'])
    def test_missing_verification_not_promoted(self):
        p=make();p['forecast_verification']['verified']=False
        self.assertTrue(s.forecast_from_snapshot(s.decode(p,'Karachi',2),NOW)['frame'].empty)
    def test_stale_forecast(self):
        data=s.decode(make(),'Karachi',2)
        self.assertFalse(s.forecast_from_snapshot(data,NOW+pd.Timedelta(hours=3))['fresh'])
    def test_failed_hourly_marks_stale(self):
        p=make(hourly={'conclusion':'failure','started_at':NOW.isoformat()})
        self.assertFalse(s.forecast_from_snapshot(s.decode(p,'Karachi',2),NOW)['fresh'])
    def test_transport_failure_preserves_but_demotes(self):
        fetch=Mock(side_effect=[make(),ConnectionError()]);
        with patch.object(s.time,'monotonic',return_value=10):a=s.load_snapshot('Karachi',2,fetch)
        with patch.object(s.time,'monotonic',return_value=80):b=s.load_snapshot('Karachi',2,fetch)
        self.assertTrue(a['transport_ok']);self.assertFalse(b['transport_ok']);self.assertEqual(len(b['tables']['forecast_ledger']),192)
        self.assertFalse(s.forecast_from_snapshot(b,NOW)['fresh'])
    def test_shared_cache_single_download(self):
        fetch=Mock(return_value=make())
        with patch.object(s.time,'monotonic',return_value=10):
            for _ in range(12):s.load_snapshot('Karachi',2,fetch)
        fetch.assert_called_once()
    def test_missing_snapshot_no_cloud_fallback(self):
        f=Mock(side_effect=ConnectionError());a=s.load_snapshot('Karachi',2,f)
        self.assertFalse(a['snapshot_available']);self.assertFalse(a['tables']);f.assert_called_once()
    def test_wrong_city_and_version_rejected(self):
        p=make()
        with self.assertRaises(ValueError):s.decode(p,'Lahore',2)
        with self.assertRaises(ValueError):s.decode(p,'Karachi',1)
    def test_unexpected_columns_rejected(self):
        p=make();p['tables']['forecast_ledger']['columns'].append('state_json')
        with self.assertRaises(ValueError):s.decode(p,'Karachi',2)
    def test_historical_source_gate(self):
        t=inputs();t['weather_features']=pd.DataFrame([{'timestamp_utc':NOW,'raw_aqi':10,'dataset':d.HISTORICAL,'weather_source':'open_meteo_era5','air_source':'open_meteo_cams_global'}, {'timestamp_utc':NOW+pd.Timedelta(hours=1),'raw_aqi':999,'dataset':'live_provider_readings','weather_source':'openweather','air_source':'aqicn'}]);p=make(t);f=s.decode(p,'Karachi',2)['tables']['weather_features']
        self.assertEqual(f.raw_aqi.tolist(),[10]);self.assertEqual(set(f),{'timestamp_utc','raw_aqi'})
    def test_empty_snapshot_is_not_forecast(self):
        p=make({});data=s.decode(p,'Karachi',2);self.assertTrue(s.forecast_from_snapshot(data,NOW)['frame'].empty)

if __name__=='__main__':unittest.main()
