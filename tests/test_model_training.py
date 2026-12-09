import unittest
import numpy as np
import pandas as pd
from agentweather.data.features import METRICS,build_features
from agentweather.data.store import HISTORICAL
from agentweather.models.training_data import prepare,prediction_frame,decode_channels,CHANNELS,sequences,raw_channels
from agentweather.models.random_forest import train_random_forest,predict_random_forest
from agentweather.models.sarimax import train_sarimax,predict_sarimax,calendar_exog


def sample(n=500):
    t=np.arange(n,dtype=float);ts=pd.date_range('2025-01-01',periods=n,freq='h',tz='UTC');r=np.random.default_rng(17)
    values={'temperature_c':27+5*np.sin(t/24*2*np.pi)+r.normal(0,.4,n),'humidity_pct':65-12*np.sin(t/24*2*np.pi)+r.normal(0,2,n),'precipitation_mm':np.where((t.astype(int)%37)<3,0.5+r.uniform(0,.5,n),0),'wind_speed_ms':3+np.sin(t/24*2*np.pi)+r.uniform(0,.4,n),'wind_direction_deg':(170+t*1.4)%360,'aqi':85+15*np.sin(t/24*2*np.pi)+r.normal(0,4,n),'uv_index':np.maximum(0,7*np.sin((t%24-6)/24*2*np.pi))}
    df=pd.DataFrame({'city':'Karachi','dataset':HISTORICAL,'timestamp_utc':ts,'as_of_utc':None,'is_complete_hour':True,'weather_source':'open_meteo_era5','air_source':'open_meteo_cams_global','air_aqi_scale':'US AQI',**values})
    for m in METRICS:df['input_'+m]=df[m]
    return build_features(df,timezone_name='Asia/Karachi')[0]


class ModelTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df=sample();cls.data=prepare(cls.df,'Karachi');cls.ev=~cls.data['masks']['train'];cls.rf=train_random_forest(cls.data,trees=3,jobs=1);cls.sar=train_sarimax(cls.data,maxiter=20)
    def test_horizons_and_channels(self):self.assertEqual(self.data['y'].shape[1:],(24,8));self.assertEqual(self.data['actual'].shape[1:],(24,8))
    def test_splits(self):
        p=self.data['parts'];self.assertLess(p.loc[p.split.eq('train'),'timestamp_utc'].max()+pd.Timedelta(hours=24),p.loc[p.split.eq('validation'),'timestamp_utc'].min());self.assertLess(p.loc[p.split.eq('validation'),'timestamp_utc'].max()+pd.Timedelta(hours=24),p.loc[p.split.eq('test'),'timestamp_utc'].min())
    def test_baseline_h24(self):
        d=self.data;idx=d['indices'][0];self.assertAlmostEqual(d['baseline'][0,23,0],self.df.raw_temperature_c.iloc[idx])
    def test_sequence_end(self):
        d=self.data;idx=d['indices'][0];self.assertAlmostEqual(float(d['seq'][0,-1,0]),float(self.df.temperature_c_now.iloc[idx]),places=4)
    def test_no_future_input(self):
        idx=self.data['indices'][0];before=sequences(self.df,[idx]);after=self.df.copy();after.loc[idx+1:,'temperature_c_now']=999;np.testing.assert_array_equal(before,sequences(after,[idx]))
    def test_random_forest(self):
        p=predict_random_forest(self.rf,self.data['x'][self.ev]);self.assertEqual(p.shape,self.data['actual'][self.ev].shape);self.assertTrue(np.isfinite(p).all());self.assertTrue(((p[...,-1]>=0)&(p[...,-1]<=1)).all())
    def test_sarimax(self):
        p=predict_sarimax(self.sar,self.data['history'],self.data['indices'][self.ev]);self.assertEqual(p.shape,self.data['actual'][self.ev].shape);self.assertTrue(np.isfinite(p).all())
    def test_sarimax_future_invariance(self):
        h=self.data['history'];i=self.data['indices'][self.ev][0];p=predict_sarimax(self.sar,h,[i]);other=h.copy();other.loc[i+1:,'raw_temperature_c']=999;np.testing.assert_allclose(p,predict_sarimax(self.sar,other,[i]))
    def test_sarimax_recursion_matches_statsmodels(self):
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        h=self.data['history'];i=self.data['indices'][self.ev][0];r=self.sar['channels']['temperature_c'];v=(h.raw_temperature_c.iloc[:i+1].to_numpy()-r['center'])/r['scale'];model=SARIMAX(v,exog=calendar_exog(h.timestamp_utc.iloc[:i+1]),order=(1,0,0),trend='c',enforce_stationarity=True);fitted=model.filter([r['params'][k] for k in model.param_names]);t=h.timestamp_utc.iloc[i];future=pd.date_range(t+pd.Timedelta(hours=1),periods=24,freq='h');ref=fitted.get_forecast(24,exog=calendar_exog(future)).predicted_mean*r['scale']+r['center'];np.testing.assert_allclose(predict_sarimax(self.sar,h,[i])[0,:,0],ref,rtol=1e-6,atol=1e-6)
    def test_prediction_records(self):
        d=self.data;f=prediction_frame(d,'naive_24h',d['baseline'][self.ev]);self.assertEqual(len(f),int(self.ev.sum())*24*8);self.assertTrue((f.valid_at-f.timestamp_utc==pd.to_timedelta(f.horizon_hours,unit='h')).all())
    def test_output_ranges(self):
        values=np.ones((1,24,8));values[...,CHANNELS.index('humidity_pct')]=120;values[...,CHANNELS.index('precipitation_mm')]=-2;p=decode_channels(values,np.ones((1,24))*1.5);self.assertEqual(p[0,0,1],100);self.assertEqual(p[0,0,2],0);self.assertEqual(p[0,0,-1],1)

if __name__=='__main__':unittest.main()
