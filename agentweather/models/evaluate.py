"""Compare all candidates on identical origins; validation only selects models."""
import numpy as np
import pandas as pd
from agentweather.models.baseline import OUTPUTS,score
from agentweather.data.store import StoreError

FAMILIES=('naive_24h','sarimax','random_forest','lstm')
KEYS=['split','timestamp_utc','valid_at','horizon_hours','metric']

def primary(metric):
    return 'brier' if metric=='rain_probability' else 'angular_mae' if metric=='wind_direction_deg' else 'rmse'

def validate_predictions(frame, models=FAMILIES):
    p=frame.copy()
    if set(KEYS+['actual','prediction','model_name'])-set(p):raise StoreError('Missing prediction columns. Run Step 13.')
    if set(p.model_name)!=set(models) or set(p.metric)!=set(OUTPUTS) or set(p.split)!= {'validation','test'}:raise StoreError('Unexpected models, metrics or splits.')
    for c in ('timestamp_utc','valid_at'):p[c]=pd.to_datetime(p[c],utc=True,errors='raise')
    for c in ('actual','prediction','horizon_hours'):p[c]=pd.to_numeric(p[c],errors='raise')
    if not np.isfinite(p[['actual','prediction','horizon_hours']]).all().all() or not p.horizon_hours.isin(range(1,25)).all():raise StoreError('Invalid forecast values or horizons.')
    if not (p.valid_at-p.timestamp_utc==pd.to_timedelta(p.horizon_hours,unit='h')).all():raise StoreError('Forecast timestamp mismatch.')
    if p.duplicated(['model_name',*KEYS]).any():raise StoreError('Duplicate model prediction rows.')
    if p.groupby(['model_name','split','timestamp_utc']).size().ne(24*len(OUTPUTS)).any():raise StoreError('Incomplete forecasts at an origin.')
    base=p.loc[p.model_name.eq(models[0])].set_index(KEYS).actual.sort_index()
    for m in models[1:]:
        other=p.loc[p.model_name.eq(m)].set_index(KEYS).actual.sort_index()
        if not other.index.equals(base.index) or not np.allclose(other,base,rtol=1e-10,atol=1e-10):raise StoreError('Candidates do not have identical labels and origins.')
    return p

def evaluate(p):
    rows=[]
    for (model,split,metric),g in p.groupby(['model_name','split','metric'],sort=True):
        for h,v in [(0,g),*list(g.groupby('horizon_hours'))]:
            rows.append(dict(model_name=model,split=split,metric=metric,horizon_hours=int(h),primary_score=primary(metric),period_start=v.timestamp_utc.min(),period_end=v.valid_at.max(),**score(metric,v.actual,v.prediction)))
    return pd.DataFrame(rows)

def choose_initial(scores):
    selected={}
    for metric in OUTPUTS:
        s=scores.loc[scores.split.eq('validation')&scores.horizon_hours.eq(0)&scores.metric.eq(metric)].copy()
        key=primary(metric);s=s.loc[s[key].notna()].sort_values([key,'model_name'])
        if s.empty:raise StoreError(f'No comparable validation score for {metric}.')
        # Prefer baseline when exactly tied, otherwise deterministic ordering.
        best=s.iloc[0];b=s.loc[s.model_name.eq('naive_24h')]
        if not b.empty and float(b.iloc[0][key])<=float(best[key])+1e-12:best=b.iloc[0]
        selected[metric]={'model_name':best.model_name,'primary_score':key,'validation_score':float(best[key])}
    return selected

def comparison_window(predictions, previous, minimum=24):
    """Use only fresh validation origins later than the last reported prior label."""
    cutoff=pd.Timestamp(previous['last_evaluated_target'])
    p=predictions.loc[predictions.split.eq('validation')&(predictions.timestamp_utc>cutoff)]
    return p if p.timestamp_utc.nunique()>=minimum else p.iloc[:0]

def should_promote(challenger,incumbent):
    return np.isfinite(challenger) and np.isfinite(incumbent) and challenger < incumbent-1e-12
