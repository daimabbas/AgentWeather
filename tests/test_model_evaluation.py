import unittest
import numpy as np
import pandas as pd
from agentweather.models.baseline import OUTPUTS
from agentweather.models.evaluate import FAMILIES,validate_predictions,evaluate,choose_initial,comparison_window,should_promote
from agentweather.models.explain import reference_distributions,rf_shap
from agentweather.data.store import StoreError,feature_columns,normalize
from agentweather.models.registry import register,latest_champions
from scripts.evaluate_models import cloud_metrics


def predictions():
    rows=[]
    for split,t in [('validation','2025-01-01'),('test','2025-02-01')]:
        ts=pd.Timestamp(t,tz='UTC')
        for m in OUTPUTS:
            for h in range(1,25):
                for j,f in enumerate(FAMILIES):
                    a=float(h%2) if m=='rain_probability' else float(10+h)
                    err=(0.1 if m=='rain_probability' else 1.)*(j+1 if split=='validation' else 4-j)
                    p=np.clip(a+err,0,1) if m=='rain_probability' else a+err
                    rows.append(dict(model_name=f,split=split,metric=m,timestamp_utc=ts,valid_at=ts+pd.Timedelta(hours=h),horizon_hours=h,actual=a,prediction=p))
    return pd.DataFrame(rows)

class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.p=predictions();cls.s=evaluate(validate_predictions(cls.p))
    def test_exact_metric_count(self):self.assertEqual(len(self.s),4*2*8*25)
    def test_duplicate(self):
        with self.assertRaises(StoreError):validate_predictions(pd.concat([self.p,self.p.iloc[:1]]))
    def test_missing_row(self):
        with self.assertRaises(StoreError):validate_predictions(self.p.iloc[1:])
    def test_inconsistent_actual(self):
        p=self.p.copy();p.loc[0,'actual']+=2
        with self.assertRaises(StoreError):validate_predictions(p)
    def test_bad_horizon(self):
        p=self.p.copy();p.loc[0,'horizon_hours']=25
        with self.assertRaises(StoreError):validate_predictions(p)
    def test_validation_only(self):self.assertTrue(all(v['model_name']=='naive_24h' for v in choose_initial(self.s).values()))
    def test_probability_score(self):self.assertEqual(choose_initial(self.s)['rain_probability']['primary_score'],'brier')
    def test_circular_score(self):self.assertEqual(choose_initial(self.s)['wind_direction_deg']['primary_score'],'angular_mae')
    def test_no_fresh_window(self):self.assertTrue(comparison_window(self.p,{'last_evaluated_target':'2025-02-03T00:00:00Z'},1).empty)
    def test_fresh_window(self):self.assertEqual(len(comparison_window(self.p,{'last_evaluated_target':'2024-12-30T00:00:00Z'},1)),len(self.p)//2)
    def test_strict_promotion(self):self.assertTrue(should_promote(1,2));self.assertFalse(should_promote(2,2));self.assertFalse(should_promote(3,2));self.assertFalse(should_promote(np.nan,2))
    def test_reference_counts(self):
        d=reference_distributions(np.array([[1,2],[1,3],[1,4]],float),['a','b']);self.assertEqual(sum(d['a']['counts']),3);self.assertEqual(sum(d['b']['counts']),3)
    def test_cloud_schema(self):
        refs={m:{'model_version':1} for m in FAMILIES};champions={m:{**v,'model_version':1} for m,v in choose_initial(self.s).items()};r=cloud_metrics(self.s,{'city':'Karachi','run_id':'test'},refs,champions);self.assertEqual(len(normalize('model_evaluation',r)),1600)
    def test_registry_idempotent(self):
        class Existing: description='AgentWeather run abc';version=2
        class R:
            def get_models(self,name):return [Existing()]
        self.assertEqual(register(R(),'test','fake','abc'),2)

if __name__=='__main__':unittest.main()
