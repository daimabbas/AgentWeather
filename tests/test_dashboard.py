import json
import unittest
from unittest.mock import patch
import pandas as pd
import numpy as np
from dashboard.data_access import METRICS,valid_batch,select_forecast,public_table,historical_frame,circular_mean,latest_eval,load_cloud

ORIGIN=pd.Timestamp('2026-06-01T08:00:00Z')
ISSUE=ORIGIN+pd.Timedelta(minutes=5)
NOW=ORIGIN+pd.Timedelta(minutes=20)

def batch(run='r1',origin=ORIGIN):
    return pd.DataFrame([dict(record_type='forecast',run_id=run,event_time=origin+pd.Timedelta(minutes=5),data_cutoff=origin,valid_at=origin+pd.Timedelta(hours=h),horizon_hours=h,metric=m,prediction=0.5 if m=='rain_probability' else 10,model_name='random_forest',model_version='1',status='experimental') for h in range(1,25) for m in METRICS])

def decision(run='r1',when=ISSUE+pd.Timedelta(seconds=1),kind='forecast_saved'):
    return pd.DataFrame([dict(run_id=run,logged_at=when,agent_name='Forecast Agent',decision=kind,status='ok')])

class DashboardTest(unittest.TestCase):
    def test_verified_batch(self):
        r=select_forecast(batch(),decision(),NOW)
        self.assertTrue(r['fresh']);self.assertEqual(len(r['frame']),192)
    def test_unconfirmed_batch(self):
        self.assertTrue(select_forecast(batch(),pd.DataFrame(),NOW)['frame'].empty)
    def test_partial_batch(self):
        self.assertIsNone(valid_batch(batch().iloc[:-1]))
    def test_duplicate_horizon(self):
        f=batch();f.loc[1,['metric','horizon_hours']]=f.loc[0,['metric','horizon_hours']]
        self.assertIsNone(valid_batch(f))
    def test_invalid_probability(self):
        f=batch();f.loc[f.metric.eq('rain_probability'),'prediction']=1.1
        self.assertIsNone(valid_batch(f))
    def test_invalid_time(self):
        f=batch();f.loc[0,'valid_at']=ORIGIN+pd.Timedelta(hours=10)
        self.assertIsNone(valid_batch(f))
    def test_stale(self):
        self.assertFalse(select_forecast(batch(),decision(),ORIGIN+pd.Timedelta(hours=3))['fresh'])
    def test_newer_failed_run(self):
        d=pd.concat([decision(),decision('r2',ISSUE+pd.Timedelta(minutes=10),'forecast_failed')])
        r=select_forecast(batch(),d,NOW)
        self.assertFalse(r['fresh']);self.assertEqual(r['run_id'],'r1')
    def test_newer_partial_write(self):
        f=pd.concat([batch(),batch('r2',ORIGIN+pd.Timedelta(hours=1)).iloc[:4]])
        self.assertFalse(select_forecast(f,decision(),ORIGIN+pd.Timedelta(hours=1,minutes=20))['fresh'])
    def test_missing_decision_table(self):
        self.assertFalse(select_forecast(batch(),decision(),NOW,False)['fresh'])
    def test_checkpoint_confirms_batch(self):
        state=dict(record_type='state',run_id='r1',event_time=ISSUE+pd.Timedelta(seconds=3),state_json=json.dumps(dict(forecast_run_id='r1',forecast_rows=192,forecast_status='experimental')))
        r=select_forecast(pd.concat([batch(),pd.DataFrame([state])]),pd.DataFrame(),NOW)
        self.assertEqual(len(r['frame']),192)
    def test_newer_failed_checkpoint(self):
        f=pd.concat([batch(),pd.DataFrame([dict(record_type='state',run_id='r2',event_time=ISSUE+pd.Timedelta(minutes=2),state_json='{}')])])
        self.assertFalse(select_forecast(f,decision(),NOW)['fresh'])
    def test_public_log_allowlist(self):
        frame=pd.DataFrame([dict(logged_at=ISSUE,agent_name='Weather Report Agent',status='failed',prompt='secret',response='secret',error='secret',latency_ms=5)])
        result=public_table('agent_call_log',frame)
        self.assertFalse({'prompt','response','error'}&set(result.columns));self.assertEqual(len(result),1)
    def test_eda_rain_label_missing(self):
        f=historical_frame(pd.DataFrame({'timestamp_utc':pd.date_range(ORIGIN,periods=3,freq='h'),'raw_precipitation_mm':[0,.2,np.nan]}))
        self.assertEqual(list(f.rain_event.iloc[:2]),[0,1]);self.assertTrue(pd.isna(f.rain_event.iloc[2]))
    def test_circular_mean(self):
        angle=circular_mean([359,1]);self.assertLess(min(abs(angle),abs(angle-360)),1e-6)
    def test_eval_bound_to_active_cycle(self):
        f=pd.DataFrame([dict(run_id='a',logged_at=ORIGIN),dict(run_id='b',logged_at=ISSUE)])
        self.assertEqual(latest_eval(f,{'run_id':'a'})[1],'a')
        self.assertEqual(latest_eval(f,None)[1],'b')

if __name__=='__main__':unittest.main()
