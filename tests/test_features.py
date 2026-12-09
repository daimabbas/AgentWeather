"""Offline tests for causal features and EDA; data is synthetic, not real weather."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
import pandas as pd
from agentweather.data.features import METRICS, FeatureError, validate_clean, build_features, run_features
from agentweather.data.eda import rain_event, describe, circular_summary, correlation_frame, run_eda

CITY='Karachi'
TZ='Asia/Karachi'
HIST='historical_model_estimates'
LIVE='live_provider_readings'


def clean_fixture(n=72, live=False):
    ts=pd.date_range('2026-06-01',periods=n,freq='h',tz='UTC')
    df=pd.DataFrame({'timestamp_utc':ts,'city':CITY,'dataset':LIVE if live else HIST,
                     'weather_source':'openweather' if live else 'open_meteo_era5',
                     'air_source':'aqicn' if live else 'open_meteo_cams_global',
                     'as_of_utc':ts if live else pd.NaT,'is_complete_hour':True})
    for i,m in enumerate(METRICS):
        v=np.arange(n,dtype=float)/10+i
        df[m]=v
        df['input_'+m]=v
    if live:
        df['uv_index']=np.nan
        df['input_uv_index']=np.nan
        if n: df.loc[n-1,'is_complete_hour']=False
    return df


def checked(frame, live=False):
    return validate_clean(frame,city=CITY,dataset=LIVE if live else HIST)


class FeatureTests(unittest.TestCase):
    def test_local_time(self):
        f,n=build_features(checked(clean_fixture()),timezone_name=TZ)
        self.assertEqual(f.hour.iloc[0],5)
        self.assertIn('hour_sin',n)

    def test_lag_and_rolling(self):
        data=checked(clean_fixture());f,n=build_features(data,timezone_name=TZ)
        self.assertAlmostEqual(f.temperature_c_lag_24h.iloc[30],data.temperature_c.iloc[6])
        self.assertAlmostEqual(f.temperature_c_rolling_mean_6h.iloc[30],data.temperature_c.iloc[25:31].mean())
        self.assertTrue(pd.isna(f.temperature_c_lag_48h.iloc[47]))
        self.assertEqual(int(f.complete_feature_vector.sum()),24)

    def test_future_changes_cannot_modify_past(self):
        a=checked(clean_fixture());b=a.copy();b.loc[40:,'input_temperature_c']=1000
        f,n=build_features(a,timezone_name=TZ);g,_=build_features(b,timezone_name=TZ)
        pd.testing.assert_frame_equal(f.loc[:39,n],g.loc[:39,n])

    def test_raw_values_not_overwritten_by_imputation(self):
        data=checked(clean_fixture());data.loc[10,'temperature_c']=np.nan
        f,n=build_features(data,timezone_name=TZ)
        self.assertTrue(pd.isna(f.raw_temperature_c.iloc[10]))
        self.assertEqual(f.temperature_c_input_imputed.iloc[10],1)
        self.assertTrue(pd.notna(f.temperature_c_now.iloc[10]))

    def test_missing_rolling_window(self):
        data=checked(clean_fixture());data.loc[9,'input_precipitation_mm']=np.nan
        f,n=build_features(data,timezone_name=TZ)
        self.assertTrue(pd.isna(f.precipitation_mm_rolling_sum_3h.iloc[10]))

    def test_live_schema_partial_uv(self):
        h,n=build_features(checked(clean_fixture()),timezone_name=TZ)
        l,m=build_features(checked(clean_fixture(2,live=True),live=True),timezone_name=TZ)
        self.assertEqual(n,m);self.assertEqual(len(l),1)
        self.assertTrue(pd.isna(l.uv_index_now.iloc[0]));self.assertFalse(l.complete_feature_vector.iloc[0])
        self.assertFalse(any('rain_probability' in x for x in n))
        self.assertFalse(any(x.startswith('raw_') for x in n))

    def test_reject_duplicate_and_gap(self):
        a=clean_fixture()
        with self.assertRaises(FeatureError):checked(pd.concat([a,a.iloc[[0]]]))
        with self.assertRaises(FeatureError):checked(a.drop(index=10))

    def test_reject_source_mix(self):
        a=clean_fixture();a.loc[4,'air_source']='aqicn'
        with self.assertRaises(FeatureError):checked(a)

    def test_direction_encoding(self):
        a=checked(clean_fixture());a.loc[0,'input_wind_direction_deg']=359;a.loc[1,'input_wind_direction_deg']=1
        f,n=build_features(a,timezone_name=TZ)
        self.assertLess(abs(f.wind_direction_sin_now.iloc[1]-f.wind_direction_sin_now.iloc[0]),.04)
        self.assertNotIn('wind_direction_deg_now',n)

    def test_rain_event_and_missing(self):
        r=rain_event(pd.Series([0.,.09,.1,1.,np.nan]))
        self.assertEqual(r.iloc[:4].tolist(),[0,0,1,1]);self.assertTrue(pd.isna(r.iloc[4]))

    def test_circular_summary(self):
        x=circular_summary(pd.Series([359,1]))['circular_mean_deg']
        self.assertTrue(x<1 or x>359)
        self.assertIsNone(circular_summary(pd.Series([0,180]))['circular_mean_deg'])
        self.assertIsNone(describe(pd.Series([0,0,0,0,100]))['iqr_outlier_flags'])

    def test_manifest_and_output(self):
        with TemporaryDirectory() as d:
            p=Path(d);clean_fixture().to_csv(p/'historical_clean.csv',index=False);clean_fixture(2,live=True).to_csv(p/'live_clean.csv',index=False)
            report=run_features(p,city=CITY,timezone_name=TZ)
            manifest=json.loads((p/'feature_manifest.json').read_text())
            self.assertEqual(report['historical']['fully_populated_feature_rows'],24)
            self.assertEqual(report['live']['fully_populated_feature_rows'],0)
            self.assertEqual(len(manifest['feature_columns']),report['feature_count'])
            self.assertTrue((p/'live_features.csv').exists())

    def test_full_eda_output(self):
        import matplotlib
        matplotlib.use('Agg')
        with TemporaryDirectory() as d:
            p=Path(d);clean_fixture().to_csv(p/'historical_clean.csv',index=False);clean_fixture(2,live=True).to_csv(p/'live_clean.csv',index=False)
            report=run_eda(p,city=CITY,timezone_name=TZ)
            self.assertEqual(len(report['figures']),10)
            self.assertEqual(report['live']['uv_index']['missing'],1)
            self.assertEqual(report['historical_rows'],72)
            self.assertTrue(all((p/'eda'/'figures'/f).stat().st_size>0 for f in report['figures']))
            self.assertNotIn('wind_direction_deg',correlation_frame(checked(clean_fixture())).columns)

if __name__=='__main__':unittest.main()
