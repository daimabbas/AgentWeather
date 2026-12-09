import os
import json
import unittest
from pathlib import Path
from unittest.mock import patch
import pandas as pd
from agentweather.agents.alert import load_rules,alert_node,forecast_table
from agentweather.agents.report import report_node,select_report,report_facts
from agentweather.agents.ledger import checkpoint,restore_state
from agentweather.agents.graph import pending_drift
from agentweather.data.store import normalize,StoreError
from agentweather.models.baseline import OUTPUTS

ROOT=Path(__file__).resolve().parents[1]
ORIGIN=pd.Timestamp('2026-06-30T14:00:00Z')
CLOCK=lambda:ORIGIN+pd.Timedelta(minutes=10)
VALUES={'aqi':180.,'temperature_c':42.,'precipitation_mm':12.,'rain_probability':.9,'humidity_pct':90.,'uv_index':10.,'wind_speed_ms':15.,'wind_direction_deg':270.}

class FakeStore:
    def __init__(self):self.logs={};self.state={}
    def write_agent_logs(self,name,rows):
        normalize(name,rows);self.logs.setdefault(name,[]).extend(rows)
    def save_state(self,**kwargs):self.state=json.loads(json.dumps(kwargs['state'],allow_nan=False))
    def load_latest_state(self,city):return self.state

def state(values=None):
    values=VALUES if values is None else values
    return dict(city='Karachi',run_id='r1',forecast_run_id='r1',forecast_origin=ORIGIN.isoformat(),forecast_records=[dict(city='Karachi',run_id='r1',metric=m,prediction=values[m],valid_at=(ORIGIN+pd.Timedelta(hours=h)).isoformat()) for h in range(1,25) for m in OUTPUTS])

def reply(model,prompt):return json.dumps({'headline_index':0,'paragraph_order':[5,1,2,3,4]})

class Tests(unittest.TestCase):
    def setUp(self):self.store=FakeStore();self.rules=load_rules(ROOT/'config'/'alert_rules.yaml')
    def alert(self,s):return alert_node(s,store=self.store,rules=self.rules,clock=CLOCK)
    def test_full_hazards(self):
        a=self.alert(state());self.assertEqual(a['alert_count'],7);self.assertEqual(a['new_alert_count'],7)
        self.assertEqual(len(self.store.logs['agent_decision_log']),len(self.rules)+1)
        self.assertEqual({x['rule_id'] for x in a['alerts'] if x['metric']=='aqi'},{'aqi_unhealthy'})
        self.assertIn('270 degrees',next(x['source'] for x in a['alerts'] if x['metric']=='wind_speed_ms'))
    def test_duplicate_and_resolution(self):
        s=state();s.update(self.alert(s));again=self.alert(s);self.assertEqual(again['new_alert_count'],0);self.assertTrue(all(a['status']=='continuing' for a in again['alerts']))
        clean=state(dict(aqi=30,temperature_c=25,precipitation_mm=0,rain_probability=0,humidity_pct=60,uv_index=2,wind_speed_ms=3,wind_direction_deg=90));clean.update(active_alert_fingerprints=again['active_alert_fingerprints']);resolved=self.alert(clean);self.assertEqual(resolved['alert_count'],0)
        self.assertEqual(self.alert({**s,'active_alert_fingerprints':resolved['active_alert_fingerprints']})['new_alert_count'],7)
    def test_incomplete_forecast(self):
        s=state();s['forecast_records'].pop()
        with self.assertRaises(StoreError):forecast_table(s)
    def test_mixed_run(self):
        s=state();s['forecast_records'][0]['run_id']='wrong'
        with self.assertRaises(StoreError):forecast_table(s)
    def test_humidity_requires_heat(self):
        s=state({**VALUES,'temperature_c':25});a=self.alert(s);self.assertNotIn('humid_heat',[x['rule_id'] for x in a['alerts']])
    @patch.dict(os.environ,{'GROQ_API_KEY':'test-key-not-real','GROQ_MODEL':'fake-model'})
    def test_groq_report(self):
        s=state();s.update(self.alert(s));r=report_node(s,store=self.store,timezone_name='Asia/Karachi',clock=CLOCK,request=reply)
        self.assertEqual(r['report_method'],'groq_layout');self.assertEqual(r['pending_report_alerts'],[]);self.assertIn('experimental',r['report_text']);self.assertEqual(self.store.logs['agent_call_log'][0]['status'],'ok');self.assertNotIn('test-key-not-real',self.store.logs['agent_call_log'][0]['prompt'])
    @patch.dict(os.environ,{'GROQ_API_KEY':'test-key-not-real','GROQ_MODEL':'fake-model'})
    def test_invalid_llm_fallback(self):
        s=state();s.update(self.alert(s));r=report_node(s,store=self.store,timezone_name='Asia/Karachi',clock=CLOCK,request=lambda m,p:'{"headline_index":99,"paragraph_order":[]}')
        self.assertEqual(r['report_method'],'template');self.assertEqual(self.store.logs['agent_call_log'][0]['status'],'failed');self.assertEqual(self.store.logs['agent_failure_log'][0]['fallback'],'template')
    def test_skip_same_day(self):
        s=state();s.update(self.alert(s));s.update(last_report_date='2026-06-30',report_id='previous',pending_report_alerts=[]);r=report_node(s,store=self.store,timezone_name='Asia/Karachi',clock=CLOCK,request=lambda *_:self.fail('unexpected LLM call'));self.assertEqual(r['report_status'],'skipped')
    @patch.dict(os.environ,{'GROQ_API_KEY':'','GROQ_MODEL':''})
    def test_missing_key_fallback(self):
        s=state();s.update(self.alert(s));r=report_node(s,store=self.store,timezone_name='Asia/Karachi',clock=CLOCK);self.assertEqual(r['report_method'],'template');self.assertNotIn('agent_call_log',self.store.logs)
    def test_fact_validation(self):
        s=state();s.update(self.alert(s));facts,heads=report_facts(s,'Asia/Karachi')
        with self.assertRaises(StoreError):select_report('{"headline_index":0,"paragraph_order":[1,1,2,3,4]}',facts,heads)
    def test_ledger(self):
        s=state();s.update(self.alert(s));checkpoint(self.store,s,'alert',CLOCK);r=restore_state(self.store,'Karachi');self.assertNotIn('forecast_records',r);self.assertNotIn('alerts',r);self.assertEqual(r['last_node'],'alert');self.assertEqual(r['new_alert_count'],7)
    def test_drift_pending(self):self.assertEqual(pending_drift(state(),store=self.store,clock=CLOCK)['drift_status'],'pending_step17')

if __name__=='__main__':unittest.main()
