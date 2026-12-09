"""Offline unit tests with a fake Hopsworks store; no network or real credentials."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch
import numpy as np
import pandas as pd
from agentweather.data import store as s
from agentweather.data.features import build_features, validate_clean, METRICS

T='2026-06-01T00:00:00+00:00'
CITY='Karachi'


def raw(source='openweather', **overrides):
    r={'city':CITY,'source':source,'station_id':'location:24.860700,67.001100','data_kind':'synthetic_test','observed_at':T,'ingested_at':'2026-06-02T00:00:00+00:00','temperature_c':28.0,'humidity_pct':65.0,'precipitation_mm':0.0,'rain_last_1h_mm':0.0,'wind_speed_ms':3.0,'wind_direction_deg':359.0}
    r.update(overrides)
    return r


def clean(n=72,live=False):
    times=pd.date_range(T,periods=n,freq='h')
    df=pd.DataFrame({'city':CITY,'dataset':s.LIVE if live else s.HISTORICAL,'timestamp_utc':times,'as_of_utc':times,'is_complete_hour':True,'weather_source':'openweather' if live else 'open_meteo_era5','air_source':'aqicn' if live else 'open_meteo_cams_global','air_aqi_scale':'test'})
    for m in METRICS:
        df[m]=np.arange(n,dtype=float)
        df['input_'+m]=df[m]
    if live:
        df['uv_index']=np.nan; df['input_uv_index']=np.nan
    return validate_clean(df,city=CITY,dataset=s.LIVE if live else s.HISTORICAL)


def feature_frames():
    h,names=build_features(clean(),timezone_name='Asia/Karachi')
    l,_=build_features(clean(2,True),timezone_name='Asia/Karachi')
    # Simulate local CSV read: all timestamps explicit offset-bearing text.
    for f in (h,l):
        for col in ('timestamp_utc','as_of_utc'):
            f[col]=f[col].astype(str)
    return h,l,{'schema_version':1,'city':CITY,'feature_columns':names}


class FakeGroup:
    def __init__(self,fs,opts):
        self.fs=fs; self.name=opts['name']; self.version=opts['version']; self.id=None
        self.features=opts['features']; self.primary_key=opts['primary_key']; self.event_time=opts['event_time']; self.opts=opts
        self.data=pd.DataFrame(columns=[f.name for f in self.features]); self.last_insert=None
    def insert(self,df,**opts):
        self.last_insert=opts
        self.id=1; self.fs.groups[self.name]=self
        self.data=(df.copy() if self.data.empty else pd.concat([self.data,df],ignore_index=True).drop_duplicates('record_id',keep='last'))
    def save(self,features):
        self.id=1; self.fs.groups[self.name]=self
    def read(self,**opts):
        return self.data.copy()


class FakeFS:
    def __init__(self): self.groups={}
    def get_or_create_feature_group(self,**opts):
        return self.groups.get(opts['name']) or FakeGroup(self,opts)
    def get_feature_group(self,name,version): return self.groups[name]
    def get_feature_groups(self): return list(self.groups.values())


class StoreTests(TestCase):
    def setUp(self):
        self.fs=FakeFS(); self.store=s.FeatureStore(self.fs,feature_factory=SimpleNamespace)
    def sample(self):
        return s.prepare_raw('weather_raw',[pd.DataFrame([raw()]),pd.DataFrame([raw('open_meteo_era5')])],city=CITY)
    def test_manifest_matches_step10(self):
        _,_,manifest=feature_frames()
        self.assertEqual(s.feature_columns(),manifest['feature_columns'])
        self.assertEqual(len(s.feature_columns()),132)
    def test_distinct_sources_and_null_fields(self):
        f=self.sample()
        self.assertEqual(len(f),2); self.assertEqual(f.record_id.nunique(),2)
        self.assertTrue(f.uv_index.isna().all()); self.assertTrue(f.rain_probability.isna().all())
        self.assertEqual(str(f.observed_at.dtype),'datetime64[ns]')
    def test_duplicate_live_keeps_earliest(self):
        a=raw();b=raw(ingested_at='2026-06-03T00:00:00Z',temperature_c=50)
        f=s.prepare_raw('weather_raw',[pd.DataFrame([b,a]),pd.DataFrame()],city=CITY)
        self.assertEqual(len(f),1); self.assertEqual(f.temperature_c.iloc[0],28)
    def test_archive_latest_revision(self):
        a=raw('open_meteo_era5');b=raw('open_meteo_era5',ingested_at='2026-06-03T00:00:00Z',temperature_c=30)
        f=s.prepare_raw('weather_raw',[pd.DataFrame(),pd.DataFrame([a,b])],city=CITY)
        self.assertEqual(len(f),1); self.assertEqual(f.temperature_c.iloc[0],30)
    def test_equivalent_timestamps_have_same_id(self):
        a=raw();b=raw(observed_at='2026-06-01T05:00:00+05:00')
        f=s.prepare_raw('weather_raw',[pd.DataFrame([a,b]),pd.DataFrame()],city=CITY)
        self.assertEqual(len(f),1)
    def test_naive_source_timestamp_rejected(self):
        with self.assertRaises(s.StoreError):s.prepare_raw('weather_raw',[pd.DataFrame([raw(observed_at='2026-06-01T00:00:00')]),pd.DataFrame()],city=CITY)
    def test_feature_frame_historical_live_and_missingness(self):
        h,l,m=feature_frames();f=s.prepare_features([h,l],m,city=CITY)
        self.assertEqual(len(f),74);self.assertEqual(f.record_id.nunique(),74)
        self.assertEqual(f.complete_feature_vector.sum(),24)
        self.assertTrue(f.loc[f.dataset.eq(s.LIVE),'raw_uv_index'].isna().all())
    def test_archive_asof_is_not_fabricated(self):
        h,l,m=feature_frames();h['as_of_utc']=''
        f=s.prepare_features([h,l],m,city=CITY)
        self.assertTrue(f.loc[f.dataset.eq(s.HISTORICAL),'as_of_utc'].isna().all())
        l['as_of_utc']=''
        with self.assertRaises(s.StoreError):s.prepare_features([h,l],m,city=CITY)
    def test_manifest_drift_rejected(self):
        h,l,m=feature_frames();m['feature_columns']=m['feature_columns'][:-1]
        with self.assertRaises(s.StoreError):s.prepare_features([h,l],m,city=CITY)
    def test_upsert_readback_and_retry(self):
        f=self.sample();r=self.store.write('weather_raw',f,normalized=True)
        self.assertEqual(r['uploaded_rows_verified'],2)
        self.store.write('weather_raw',f,normalized=True)
        g=self.fs.groups['weather_raw'];self.assertEqual(len(g.data),2)
        self.assertEqual(g.last_insert['operation'],'upsert');self.assertFalse(g.last_insert['overwrite'])
        self.assertTrue(g.last_insert['write_options']['wait_for_job'])
        self.assertFalse(g.opts['online_enabled']);self.assertTrue(g.opts['stream'])
    def test_verify_rejects_missing_and_changed_values(self):
        f=self.sample()
        with self.assertRaises(s.StoreError):s.check_readback('weather_raw',f,f.iloc[:1])
        actual=f.copy();actual.loc[0,'temperature_c']=999
        with self.assertRaises(s.StoreError):s.check_readback('weather_raw',f,actual)
    def test_verify_rejects_duplicate_cloud_rows(self):
        f=self.sample()
        with self.assertRaises(s.StoreError):s.check_readback('weather_raw',f,pd.concat([f,f]))
    def test_future_groups_empty_no_fake_data(self):
        for n in s.FUTURE_GROUPS:
            self.store.initialize_future(n)
            self.store.initialize_future(n)
            self.assertTrue(self.fs.groups[n].data.empty)
        self.assertEqual(len(self.fs.groups),9)
    def test_training_reads_only_archive(self):
        h,l,m=feature_frames();f=s.prepare_features([h,l],m,city=CITY)
        self.store.write('weather_features',f,normalized=True)
        out=self.store.read_training_data(CITY)
        self.assertEqual(len(out),72);self.assertTrue(out.dataset.eq(s.HISTORICAL).all())
        self.assertEqual(str(out.timestamp_utc.dtype),'datetime64[ns, UTC]')
    def test_ledger_persistent_state_and_forecasts(self):
        self.assertIsNone(self.store.load_latest_state(CITY))
        self.store.save_state(city=CITY,run_id='run1',saved_at=T,state={'alert':'none'},checkpoint_id='node1')
        self.store.write_forecasts([dict(city=CITY,run_id='run1',issued_at=T,valid_at='2026-06-01T01:00:00Z',metric='temperature_c',prediction=29,unit='C',status='ok',horizon_hours=1,model_version='1')])
        fresh=s.FeatureStore(self.fs,feature_factory=SimpleNamespace)
        self.assertEqual(fresh.load_latest_state(CITY),{'alert':'none'})
        self.assertEqual(len(self.fs.groups['forecast_ledger'].data),2)
    def test_secret_redaction_and_logs(self):
        with patch.dict('os.environ',{'GROQ_API_KEY':'synthetic-secret'}):
            self.store.write_agent_logs('agent_call_log',[dict(record_id='attempt-1',city=CITY,run_id='r',agent_name='report',model='test',status='failed',attempt_number=1,logged_at=T,prompt='test',response='synthetic-secret')])
            self.assertEqual(self.fs.groups['agent_call_log'].data.response.iloc[0],'[REDACTED]')
            self.assertNotIn('synthetic-secret',s.safe_error(ValueError('synthetic-secret')))
    def test_local_failures_no_fake_rows(self):
        with TemporaryDirectory() as temp:
            folder=Path(temp)
            self.assertTrue(s.prepare_failures(folder,CITY).empty)
            row=dict(run_id='r',city=CITY,source='OpenWeather',logged_at=T,status='failed',error_type='Timeout',message='test')
            pd.DataFrame([row,row]).to_csv(folder/'ingestion_failures.csv',index=False)
            self.assertEqual(len(s.prepare_failures(folder,CITY)),1)

if __name__=='__main__':main()
