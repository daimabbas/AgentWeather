import os
import unittest
from unittest.mock import patch, Mock
from pathlib import Path
import tempfile
import json
import numpy as np
import pandas as pd
from agentweather.agents.drift import (psi,operational_rows,mature_forecasts,paired_labels,validation_reference,dispatch_training,drift_node,PSI_THRESHOLD)
from agentweather.collectors.recent import DATASET,WEATHER,AIR
from agentweather.data.store import normalize,SPECS,StoreError
from agentweather.models.baseline import OUTPUTS

NOW=pd.Timestamp('2026-12-01T12:00Z')
ENTRY={'model_name':'random_forest','registry_name':'agentweather_random_forest','model_version':1,'training_run_id':'tr1'}
REF={'edges':[0.,1.,2.],'counts':[0,50,50,0]}

def forecasts():
    return pd.DataFrame([dict(city='Karachi',record_type='forecast',metric='temperature_c',model_name='random_forest',model_version='1',horizon_hours=24,event_time=NOW-pd.Timedelta(hours=25),data_cutoff=NOW-pd.Timedelta(hours=25),valid_at=NOW-pd.Timedelta(hours=1),prediction=30.)])

def raw_weather(stamp,source='openweather',value=31.):
    return pd.DataFrame([dict(city='Karachi',source=source,observed_at=stamp,ingested_at=stamp+pd.Timedelta(minutes=1),temperature_c=value,precipitation_mm=value,precipitation_period='preceding_1h_ending_at_observed_at')])

def ops(n):
    return pd.DataFrame([dict(city='Karachi',dataset=DATASET,weather_source=WEATHER,air_source=AIR,timestamp_utc=t,as_of_utc=t+pd.Timedelta(minutes=2),complete_feature_vector=True,temperature_c_now=10.) for t in pd.date_range(end=NOW-pd.Timedelta(hours=1),periods=n,freq='h')])

class FakeStore:
    def __init__(self,n=0):self.logs={};self.n=n;self.state={}
    def read(self,name):
        if name=='weather_features':return ops(max(self.n,1)).iloc[:self.n]
        return pd.DataFrame(columns=list(SPECS[name].schema))
    def write_agent_logs(self,name,rows):normalize(name,rows);self.logs.setdefault(name,[]).extend(rows)
    def save_state(self,**kwargs):self.state=kwargs['state']

def manifest():return {'city':'Karachi','status':'registered','champions':{m:ENTRY.copy() for m in OUTPUTS}}

def state():return {'city':'Karachi','run_id':'r1','forecast_run_id':'r1'}

class Tests(unittest.TestCase):
    def test_stable_psi(self):self.assertLess(psi(np.r_[np.full(50,.5),np.full(50,1.5)],REF),.01)
    def test_shifted_psi(self):self.assertGreater(psi(np.full(100,10),REF),PSI_THRESHOLD)
    def test_small_sample(self):self.assertIsNone(psi([1,2],REF))
    def test_invalid_bins(self):
        with self.assertRaises(StoreError):psi(np.ones(100),{'edges':[2,1],'counts':[50,50,0]})
    def test_duplicate_operational_hours(self):
        f=ops(24);self.assertEqual(len(operational_rows(pd.concat([f,f]),'Karachi',NOW)),24)
    def test_matured_only(self):
        f=forecasts();future=f.copy();future['valid_at']=NOW+pd.Timedelta(hours=1)
        self.assertEqual(len(mature_forecasts(pd.concat([f,f,future]),'Karachi',ENTRY,'temperature_c',NOW)),1)
    def test_version_filter(self):
        f=forecasts();f['model_version']='2';self.assertTrue(mature_forecasts(f,'Karachi',ENTRY,'temperature_c',NOW).empty)
    def test_live_label(self):
        f=forecasts();a,p=paired_labels(f,raw_weather(f.valid_at.iloc[0]),'temperature_c','Karachi',NOW,'openweather');np.testing.assert_allclose(a,[31]);np.testing.assert_allclose(p,[30])
    def test_wrong_source_and_future_label(self):
        f=forecasts();a,_=paired_labels(f,raw_weather(NOW+pd.Timedelta(hours=1)),'temperature_c','Karachi',NOW,'openweather');self.assertEqual(len(a),0)
        a,_=paired_labels(f,raw_weather(f.valid_at.iloc[0],WEATHER),'temperature_c','Karachi',NOW,'openweather');self.assertEqual(len(a),0)
    def test_archive_exact_hour(self):
        f=forecasts();r=raw_weather(f.valid_at.iloc[0]+pd.Timedelta(minutes=5),'open_meteo_era5');a,_=paired_labels(f,r,'temperature_c','Karachi',NOW,'open_meteo_era5');self.assertEqual(len(a),0)
    def test_validation_version_horizon(self):
        f=pd.DataFrame([dict(city='Karachi',metric='temperature_c',model_name='random_forest',model_version='1',run_id='tr1',split='validation',horizon_hours=24,rmse=2.)]);self.assertEqual(validation_reference(f,'Karachi',ENTRY,'temperature_c'),2.)
        f['horizon_hours']=1;self.assertIsNone(validation_reference(f,'Karachi',ENTRY,'temperature_c'))
    @patch.dict(os.environ,{'AGENTWEATHER_ENABLE_DISPATCH':'0'})
    def test_local_dispatch(self):self.assertEqual(dispatch_training('r1')[0],'pending_configuration')
    @patch.dict(os.environ,{'AGENTWEATHER_ENABLE_DISPATCH':'1','GITHUB_REPOSITORY':'owner/repo','GITHUB_TOKEN':'fake'})
    @patch('agentweather.agents.drift.requests.post')
    def test_dispatch_success(self,post):
        post.return_value.status_code=204;self.assertEqual(dispatch_training('r1')[0],'dispatch_accepted');self.assertEqual(post.call_args.kwargs['json']['inputs'],{'drift_request_id':'r1'})
    @patch('agentweather.agents.drift.latest_champions',return_value=manifest())
    def test_first_run_insufficient(self,_):
        store=FakeStore();r=drift_node(state(),store=store,registry=None,clock=lambda:NOW);self.assertEqual(r['drift_status'],'insufficient_data');self.assertTrue(store.logs['drift_log']);self.assertEqual(r['drift_checks'],0)
    @patch.dict(os.environ,{'AGENTWEATHER_ENABLE_DISPATCH':'0'})
    @patch('agentweather.agents.drift.latest_champions',return_value=manifest())
    def test_three_checks_and_same_hour(self,_):
        with tempfile.TemporaryDirectory() as path:
            Path(path,'reference_distributions.json').write_text(json.dumps({'temperature_c_now':REF}))
            store=FakeStore(48);s=state();call=Mock(return_value=('pending_configuration',''))
            with patch('agentweather.agents.drift.download_model',return_value=Path(path)):
                for h in (0,0,1,2):
                    s['run_id']=f'r{h}-{len(store.logs.get("drift_log",[]))}'
                    s.update(drift_node(s,store=store,registry=None,clock=lambda:NOW+pd.Timedelta(hours=h),dispatch=call))
                self.assertEqual(call.call_count,1);self.assertEqual(s['retraining_status'],'pending_configuration')

if __name__=='__main__':unittest.main()
