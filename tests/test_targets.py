import unittest
import numpy as np
import pandas as pd
from agentweather.data.features import METRICS
from agentweather.data.store import feature_columns, HISTORICAL, normalize, StoreError
from agentweather.data.targets import validate_history,make_targets,partition
from agentweather.models.baseline import predict_baseline,evaluate_baseline,score

class TargetsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        n=500; ts=pd.date_range('2025-01-01',periods=n,freq='h',tz='UTC')
        cols={c:np.arange(n,dtype=float) for c in feature_columns()}
        cols.update({'raw_'+c:np.arange(n,dtype=float) for c in METRICS})
        cols.update(city='Karachi',dataset=HISTORICAL,timestamp_utc=ts,weather_source='open_meteo_era5',air_source='open_meteo_cams_global',complete_feature_vector=True,is_complete_hour=True)
        cls.df=validate_history(pd.DataFrame(cols),'Karachi');cls.targets=make_targets(cls.df)
        cls.parts,cls.report=partition(cls.df);cls.pred=predict_baseline(cls.df,cls.targets,cls.parts)
    def test_target_count(self): self.assertEqual(len(self.targets),476*24)
    def test_24_hour_shift(self):
        r=self.targets.iloc[23];self.assertEqual(r.target_temperature_c,24);self.assertEqual(r.valid_at-r.timestamp_utc,pd.Timedelta(hours=24))
    def test_unlabelled_tail(self): self.assertEqual(self.targets.timestamp_utc.max(),self.df.timestamp_utc.iloc[-25])
    def test_missing_label(self):
        df=self.df.copy();df.loc[1,'raw_precipitation_mm']=np.nan
        row=make_targets(df).iloc[0];self.assertTrue(pd.isna(row.target_rain_event))
    def test_rain_event(self): self.assertEqual(self.targets.iloc[0].target_rain_event,1)
    def test_boundaries(self):
        for a,b in [('train','validation'),('validation','test')]:
            self.assertLess(self.parts.loc[self.parts.split.eq(a),'timestamp_utc'].max()+pd.Timedelta(hours=24),self.parts.loc[self.parts.split.eq(b),'timestamp_utc'].min())
    def test_persistence(self):
        g=self.pred.loc[self.pred.metric.eq('temperature_c')];self.assertTrue((g.actual-g.prediction==24).all());self.assertTrue((g.baseline_source_at<=g.timestamp_utc).all())
    def test_wind_wrap(self): self.assertAlmostEqual(score('wind_direction_deg',[359],[1])['angular_mae'],2)
    def test_brier(self): self.assertEqual(score('rain_probability',[0,1],[1,1])['brier'],0.5)
    def test_constant_r2(self): self.assertIsNone(score('aqi',[2,2],[2,2])['r2'])
    def test_schema(self): self.assertEqual(len(normalize('weather_targets',self.targets.iloc[:50])),50)
    def test_scores(self): self.assertEqual(len(evaluate_baseline(self.pred)),2*8*25)
    def test_gap(self):
        with self.assertRaises(StoreError): validate_history(self.df.drop(index=1),'Karachi')
if __name__=='__main__':unittest.main()
