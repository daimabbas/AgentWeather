"""Previous-day persistence forecast and comparable evaluation functions."""
import numpy as np
import pandas as pd
from agentweather.data.features import METRICS, RAIN_THRESHOLD_MM

OUTPUTS=(*METRICS,'rain_probability')


def score(metric,actual,predicted):
    a=np.asarray(actual,dtype=float);p=np.asarray(predicted,dtype=float)
    good=np.isfinite(a)&np.isfinite(p);a,p=a[good],p[good]
    result=dict(sample_count=int(len(a)),rmse=None,mae=None,r2=None,brier=None,angular_mae=None)
    if not len(a): return result
    if metric=='wind_direction_deg':
        result['angular_mae']=float(np.abs((p-a+180)%360-180).mean())
        # Regression scores in unit-vector space, rather than discontinuous degrees.
        a=np.column_stack([np.sin(np.deg2rad(a)),np.cos(np.deg2rad(a))]);p=np.column_stack([np.sin(np.deg2rad(p)),np.cos(np.deg2rad(p))])
    error=p-a
    result['rmse']=float(np.sqrt(np.mean(error**2)))
    result['mae']=float(np.mean(np.abs(error)))
    denom=np.sum((a-a.mean(axis=0))**2)
    if len(a)>=2 and denom>1e-12: result['r2']=float(1-np.sum(error**2)/denom)
    if metric=='rain_probability': result['brier']=float(np.mean(error**2))
    return result


def predict_baseline(history,targets,partitions):
    """For valid time v, use raw observation at v-24h (never after issue time)."""
    origins=partitions[['timestamp_utc','split']]
    data=targets.merge(origins,on='timestamp_utc',how='inner',validate='many_to_one')
    data=data.loc[data.split.isin(['validation','test'])].copy()
    data['baseline_source_at']=data.valid_at-pd.Timedelta(hours=24)
    if (data.baseline_source_at>data.timestamp_utc).any(): raise ValueError('Baseline leakage')
    raw=history.set_index('timestamp_utc')
    result=[]
    for metric in OUTPUTS:
        rain=metric=='rain_probability'
        past=raw['raw_precipitation_mm' if rain else 'raw_'+metric].reindex(data.baseline_source_at).to_numpy()
        if rain: past=np.where(np.isfinite(past),(past>=RAIN_THRESHOLD_MM).astype(float),np.nan)
        out=data[['timestamp_utc','valid_at','horizon_hours','baseline_source_at','split']].copy()
        out['metric']=metric
        out['actual']=data['target_rain_event' if rain else 'target_'+metric].to_numpy()
        out['prediction']=past
        result.append(out)
    return pd.concat(result,ignore_index=True)


def evaluate_baseline(predictions):
    records=[]
    for (split,metric),g in predictions.groupby(['split','metric'],sort=True):
        for h,part in [(0,g),*list(g.groupby('horizon_hours'))]:
            records.append({'split':split,'metric':metric,'horizon_hours':int(h),'model_name':'naive_24h',
                            'primary_score':'brier' if metric=='rain_probability' else 'angular_mae' if metric=='wind_direction_deg' else 'rmse',
                            **score(metric,part.actual,part.prediction)})
    return pd.DataFrame(records)
