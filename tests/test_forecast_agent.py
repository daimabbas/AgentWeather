import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from agentweather.collectors.recent import fetch_recent_context, W_FIELDS, A_FIELDS, DATASET, WEATHER, AIR
from agentweather.agents.forecast import (forecast_node,validate_context,validate_predictions,persistence,validate_active,SOURCE_PAIR,QUALITY)
from agentweather.models.baseline import OUTPUTS
from agentweather.data.store import StoreError,normalize

ORIGIN=pd.Timestamp('2026-06-30T14:00:00Z')
CLOCK=lambda:ORIGIN+pd.Timedelta(minutes=10)

def payload(fields):
    ts=pd.date_range(end=ORIGIN+pd.Timedelta(hours=12),periods=96,freq='h',tz='UTC')
    values={'temperature_c':26.,'humidity_pct':65.,'precipitation_mm':0.2,'wind_speed_ms':4.,'wind_direction_deg':350.,'aqi':120.,'uv_index':3.}
    hourly={'time':ts.strftime('%Y-%m-%dT%H:%M').tolist()};units={}
    for name,(m,lo,hi,unit) in fields.items():
        hourly[name]=[values[m]]*len(ts);units[name]=unit or 'index'
        if m=='temperature_c':hourly[name][-12:]=[69.]*12 # future values must never enter X
    return {'hourly':hourly,'hourly_units':units,'utc_offset_seconds':0,'latitude':24.8,'longitude':67.}

def request(url,params):return payload(A_FIELDS if 'air-quality' in url else W_FIELDS)
def context(**kw):return fetch_recent_context(**kw,request=request)
def fresh():return context(city='Karachi',lat=24.8,lon=67.,timezone_name='Asia/Karachi',origin=ORIGIN,run_id='run1',clock=CLOCK)

def manifest(family='naive_24h'):
    return {'city':'Karachi','status':'registered','run_id':'trained1','source_pair':SOURCE_PAIR,'champions':{m:{'model_name':family,'registry_name':'agentweather_'+family,'model_version':1,'training_run_id':'trained1'} for m in OUTPUTS}}

class FakeStore:
    def __init__(self):self.tables={};self.forecasts=[];self.logs={}
    def write(self,name,frame,normalized=False,verify=True):
        self.tables[name]=frame.copy() if normalized else normalize(name,frame)
        return {'uploaded_rows_verified':len(frame)}
    def read(self,name):return self.tables[name].copy()
    def write_forecasts(self,rows):
        self.forecasts=rows
        return {'uploaded_rows_verified':len(rows)}
    def write_agent_logs(self,name,rows):
        self.logs.setdefault(name,[]).extend(rows)
        # Check the existing Step 11 schema, including required fields.
        normalize(name,pd.DataFrame(rows))

class Tests(unittest.TestCase):
    def test_recent_context(self):
        features,raw=fresh();self.assertEqual(len(features),49);self.assertTrue(features.complete_feature_vector.iloc[-1]);self.assertEqual(features.raw_temperature_c.max(),26.)
        self.assertEqual(features.timestamp_utc.max(),ORIGIN);self.assertTrue(features.dataset.eq(DATASET).all())
        self.assertEqual(set(raw),{'weather_raw','air_quality_raw'})
        self.assertEqual(raw['weather_raw'].source.iloc[0],WEATHER);self.assertEqual(raw['air_quality_raw'].source.iloc[0],AIR)
    def test_context_missing(self):
        def missing(url,params):
            p=request(url,params)
            if 'air-quality' in url:p['hourly']['uv_index']=[None]*96
            return p
        with self.assertRaises(StoreError):fetch_recent_context(city='Karachi',lat=24.8,lon=67.,timezone_name='Asia/Karachi',origin=ORIGIN,run_id='r',request=missing,clock=CLOCK)
    def test_unit_mismatch(self):
        def bad(url,params):
            p=request(url,params)
            if 'air-quality' not in url:p['hourly_units']['wind_speed_10m']='km/h'
            return p
        with self.assertRaises(StoreError):fetch_recent_context(city='Karachi',lat=24.8,lon=67.,timezone_name='Asia/Karachi',origin=ORIGIN,run_id='r',request=bad,clock=CLOCK)
    def test_invalid_source(self):
        f,_=fresh();f.loc[0,'weather_source']='open_meteo_era5'
        with self.assertRaises(StoreError):validate_context(f,'Karachi',ORIGIN)
    def test_baseline(self):
        f,_=fresh();p=persistence(f);self.assertEqual(p.shape,(24,8));self.assertTrue((p[:,-1]==1).all())
        self.assertTrue(np.isfinite(validate_predictions(p)).all())
    def test_bad_predictions(self):
        f,_=fresh();p=persistence(f);p[0,-1]=1.2
        with self.assertRaises(StoreError):validate_predictions(p)
    def test_manifest(self):
        self.assertEqual(validate_active(manifest(),'Karachi')['run_id'],'trained1')
        m=manifest();m['status']='local_preview'
        with self.assertRaises(StoreError):validate_active(m,'Karachi')
    def run_node(self,store,predictor=None,clock=CLOCK):
        with patch('agentweather.agents.forecast.latest_champions',return_value=manifest()):
            return forecast_node({'run_id':'run1'},store=store,registry=object(),city='Karachi',lat=24.8,lon=67.,timezone_name='Asia/Karachi',context_provider=context,predictor=predictor or (lambda r,e,f,c:persistence(f)),clock=clock)
    def test_full_run(self):
        store=FakeStore();calls=[]
        def predict(r,e,f,c):calls.append(e);return persistence(f)
        out=self.run_node(store,predict);self.assertEqual(len(calls),1);self.assertEqual(out['forecast_rows'],192);self.assertEqual(len(store.forecasts),192)
        self.assertEqual(out['forecast_status'],QUALITY);self.assertEqual(len({(r['metric'],r['valid_at']) for r in store.forecasts}),192)
        self.assertTrue(all(pd.Timestamp(r['valid_at'])>CLOCK() for r in store.forecasts))
        self.assertGreater(len(store.logs['agent_decision_log']),8)
        # Verify the actual ledger schema used in Step 11.
        frame=pd.DataFrame(store.forecasts).rename(columns={'issued_at':'event_time'});frame['record_type']='forecast';frame['record_id']=[str(i) for i in range(len(frame))]
        self.assertEqual(len(normalize('forecast_ledger',frame)),192)
    def test_fallback(self):
        store=FakeStore()
        def fail(*a):raise RuntimeError('unavailable model')
        out=self.run_node(store,fail);self.assertEqual(set(out['fallback_metrics']),set(OUTPUTS));self.assertEqual(len(store.logs['agent_failure_log']),1)
        self.assertTrue(all(r['model_version']=='fallback-unregistered' for r in store.forecasts))
    def test_no_manifest(self):
        store=FakeStore()
        with patch('agentweather.agents.forecast.latest_champions',return_value=None):
            with self.assertRaises(StoreError):forecast_node({'run_id':'r'},store=store,registry=object(),city='Karachi',lat=24.8,lon=67.,timezone_name='Asia/Karachi',context_provider=context,clock=CLOCK)
        self.assertFalse(store.forecasts);self.assertEqual(len(store.logs['agent_failure_log']),1)
    def test_hour_crossing(self):
        store=FakeStore();counter=[0]
        def clock():
            counter[0]+=1
            return CLOCK() if counter[0]<8 else ORIGIN+pd.Timedelta(hours=1)
        with self.assertRaises(StoreError):self.run_node(store,clock=clock)
        self.assertFalse(store.forecasts)

if __name__=='__main__':unittest.main()
