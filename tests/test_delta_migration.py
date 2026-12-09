"""Offline tests only: version routing, direct-write path and migration safeguards."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import pandas as pd
from agentweather.data import store as s
from scripts.migrate_delta_v2 import migrate, REQUIRED
from test_feature_store import raw, CITY, feature_frames, T

class Group:
    def __init__(self,fs,**opts):
        self.fs=fs; self.name=opts['name']; self.version=opts['version']; self.id=None
        self.features=opts['features']; self.primary_key=opts['primary_key'];self.event_time=opts['event_time']
        self.time_travel_format=opts['time_travel_format'];self.stream=opts['stream'];self.data=pd.DataFrame();self.last_insert={}
    def insert(self,frame,**opts):
        self.id=1; self.fs.groups[self.name,self.version]=self;self.last_insert=opts
        self.data=(frame.copy() if self.data.empty else pd.concat([self.data,frame],ignore_index=True).drop_duplicates('record_id',keep='last'))
    def read(self,**opts):return self.data.copy()
class FS:
    def __init__(self):self.groups={}
    def get_or_create_feature_group(self,**opts):return self.groups.get((opts['name'],opts['version'])) or Group(self,**opts)
    def get_feature_group(self,name,version):return self.groups[name,version]
    def get_feature_groups(self):return list(self.groups.values())

class Tests(unittest.TestCase):
    def setUp(self):
        self.fs=FS();self.v1=s.FeatureStore(self.fs,version=1,feature_factory=SimpleNamespace);self.v2=s.FeatureStore(self.fs,version=2,feature_factory=SimpleNamespace)
        self.raw=s.prepare_raw('weather_raw',[pd.DataFrame([raw()]),pd.DataFrame([raw('open_meteo_era5')])],city=CITY)
    def seed(self):
        h,l,m=feature_frames()
        tables={'weather_raw':self.raw,'air_quality_raw':s.normalize('air_quality_raw',[dict(record_id='air1',city=CITY,source='open_meteo_cams_global',station_id='x',observed_at=T,ingested_at=T,aqi=80)]), 'weather_features':s.prepare_features([h,l],m,city=CITY), 'weather_targets':s.normalize('weather_targets',[dict(record_id='t1',city=CITY,dataset=s.HISTORICAL,timestamp_utc=T,valid_at='2026-06-02T00:00:00Z',horizon_hours=24,target_temperature_c=30)]),'model_evaluation':s.normalize('model_evaluation',[dict(record_id='e1',city=CITY,run_id='run1',metric='temperature_c',model_name='random_forest',split='validation',logged_at=T,rmse=1)] )}
        for name,f in tables.items(): self.v1.write(name,f,normalized=True)
        return tables
    def test_default_and_explicit_versions(self):
        with patch.dict(os.environ,{'AGENTWEATHER_STORAGE_VERSION':'2'}):
            self.assertEqual(s.FeatureStore(self.fs).version,2)
            self.assertEqual(s.FeatureStore(self.fs,version=1).version,1)
        with patch.dict(os.environ,{'AGENTWEATHER_STORAGE_VERSION':'3'}):
            with self.assertRaises(s.StoreError):s.FeatureStore(self.fs)
    def test_direct_delta_write_verifies_even_if_verify_false(self):
        with patch.dict(os.environ,{'AGENTWEATHER_BOUNDED_WRITES':'1'}):
            result=self.v2.write('weather_raw',self.raw,normalized=True,verify=False)
        g=self.fs.groups['weather_raw',2]
        self.assertEqual(g.last_insert,dict(overwrite=False,operation='upsert',wait=True))
        self.assertFalse(g.stream);self.assertEqual(g.time_travel_format,'DELTA')
        self.assertEqual(result['uploaded_rows_verified'],2)
        self.assertNotIn(('weather_raw',1),self.fs.groups)
    def test_migrate_preserves_source_and_repeat(self):
        tables=self.seed();self.v2.write('weather_raw',self.raw.head(1),normalized=True)
        for _ in range(2):
            copied,skipped=migrate(self.v1,self.v2)
            self.assertEqual(set(copied),set(REQUIRED));self.assertEqual(skipped,[])
            for name,f in tables.items():
                self.assertTrue(self.v1.read(name).equals(f));self.assertEqual(len(self.v2.read(name)),len(f))
    def test_missing_required_refused(self):
        with self.assertRaises(s.StoreError):migrate(self.v1,self.v2)
        self.assertEqual(len(self.fs.groups),0)
    def test_v2_extra_ids_refused(self):
        self.seed();extra=self.raw.head(1).copy();extra['record_id']='not-in-v1';self.v2.write('weather_raw',extra,normalized=True)
        with self.assertRaisesRegex(s.StoreError,'IDs absent'):migrate(self.v1,self.v2)
        self.assertEqual(self.v2.read('weather_raw').record_id.tolist(),['not-in-v1'])
    def test_unreadable_optional_requires_opt_in(self):
        self.seed();self.v1.save_state(city=CITY,run_id='r',saved_at=T,state={'graph_status':'failed'},checkpoint_id='test')
        g=self.fs.groups['forecast_ledger',1]
        with patch.object(g,'read',side_effect=RuntimeError('not readable')):
            with self.assertRaisesRegex(s.StoreError,'forecast_ledger V1 read failed'):migrate(self.v1,self.v2)
            _,skipped=migrate(self.v1,self.v2,allow_unreadable_optional=True)
            self.assertEqual(skipped,['forecast_ledger']);self.assertNotIn(('forecast_ledger',2),self.fs.groups)
    def test_state_read_uses_v2(self):
        self.v1.save_state(city=CITY,run_id='v1',saved_at=T,state={'old':True},checkpoint_id='x')
        self.assertIsNone(self.v2.load_latest_state(CITY))
        self.v2.save_state(city=CITY,run_id='v2',saved_at=T,state={'new':True},checkpoint_id='x')
        self.assertEqual(self.v2.load_latest_state(CITY),{'new':True})
        self.assertEqual(self.v1.load_latest_state(CITY),{'old':True})
    def test_resume_does_not_rewrite_verified_rows(self):
        from unittest.mock import patch
        self.seed()
        migrate(self.v1,self.v2)
        g=self.fs.groups['weather_raw',2]
        with patch.object(g,'insert',side_effect=AssertionError('unexpected rewrite')):
            copied,_=migrate(self.v1,self.v2)
        self.assertEqual(copied['weather_raw'],len(self.raw))
    def test_conflicting_existing_v2_value_refused(self):
        self.seed(); bad=self.raw.head(1).copy(); bad['temperature_c']=999.
        self.v2.write('weather_raw',bad,normalized=True)
        with self.assertRaisesRegex(s.StoreError,'readback mismatch'):
            migrate(self.v1,self.v2)
        self.assertEqual(self.v2.read('weather_raw').temperature_c.iloc[0],999.)
    def test_small_batches(self):
        tables=self.seed()
        copied,_=migrate(self.v1,self.v2,batch_size=1)
        self.assertEqual(copied['weather_raw'],len(self.raw))
        for name,frame in tables.items():
            s.check_readback(name,frame,self.v2.read(name))
if __name__=='__main__':unittest.main()
