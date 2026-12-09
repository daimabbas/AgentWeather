"""Shared, leakage-safe training arrays and output contract for all candidates."""
import numpy as np
import pandas as pd
from agentweather.data.features import METRICS, RAIN_THRESHOLD_MM
from agentweather.data.store import feature_columns, StoreError
from agentweather.data.targets import validate_history, partition
from agentweather.models.baseline import OUTPUTS

HORIZON=24
LOOKBACK=48
CHANNELS=tuple(c for m in METRICS for c in (('wind_direction_sin','wind_direction_cos') if m=='wind_direction_deg' else (m,)))
SEQUENCE_COLUMNS=tuple(c+'_now' for c in CHANNELS)+('hour_sin','hour_cos','weekday_sin','weekday_cos','month_sin','month_cos')


def raw_channels(history):
    values=[]
    for m in METRICS:
        x=history['raw_'+m].to_numpy(float)
        if m=='wind_direction_deg': values.extend([np.sin(np.deg2rad(x)),np.cos(np.deg2rad(x))])
        else: values.append(x)
    return np.column_stack(values)


def sequences(history, indices):
    idx=np.asarray(indices,dtype=int)
    if (idx<LOOKBACK-1).any() or (idx>=len(history)).any():
        raise StoreError('Insufficient past context for the 48-hour LSTM window.')
    cols=history.loc[:,list(SEQUENCE_COLUMNS)].to_numpy(dtype=np.float32)
    return cols[idx[:,None]-np.arange(LOOKBACK-1,-1,-1)[None,:]]


def decode_channels(values, probability):
    """Return physical forecasts, always in the same order as OUTPUTS."""
    values=np.asarray(values,dtype=float)
    probability=np.asarray(probability,dtype=float)
    d={m:values[...,i] for i,m in enumerate(CHANNELS)}
    d['wind_direction_deg']=np.rad2deg(np.arctan2(d['wind_direction_sin'],d['wind_direction_cos']))%360
    d['humidity_pct']=np.clip(d['humidity_pct'],0,100)
    for m in ('precipitation_mm','wind_speed_ms','aqi','uv_index'): d[m]=np.maximum(d[m],0)
    d['rain_probability']=np.clip(probability,0,1)
    out=np.stack([d[m] for m in OUTPUTS],axis=-1)
    if not np.isfinite(out).all(): raise StoreError('Model produced nonfinite predictions.')
    return out


def prepare(history,city):
    history=validate_history(history,city)
    parts,report=partition(history)
    index=history.set_index('timestamp_utc').index
    idx=index.get_indexer(parts.timestamp_utc)
    if (idx<LOOKBACK-1).any():
        parts=parts.loc[idx>=LOOKBACK-1].reset_index(drop=True);idx=idx[idx>=LOOKBACK-1]
    raw=history[['raw_'+m for m in METRICS]].to_numpy(float)
    channels=raw_channels(history)
    future_idx=idx[:,None]+np.arange(1,HORIZON+1)[None,:]
    actual=raw[future_idx]
    y=channels[future_idx]
    rain=(actual[...,METRICS.index('precipitation_mm')]>=RAIN_THRESHOLD_MM).astype(float)
    seq=sequences(history,idx)
    past_idx=future_idx-24
    baseline=raw[past_idx]
    eligible=np.isfinite(y).all(axis=(1,2)) & np.isfinite(seq).all(axis=(1,2)) & np.isfinite(channels[idx]).all(axis=1) & np.isfinite(baseline).all(axis=(1,2))
    # Identical complete origins and labels for every candidate and baseline.
    removed=int((~eligible).sum())
    parts=parts.loc[eligible].reset_index(drop=True);idx=idx[eligible]
    x=parts[feature_columns()].to_numpy(dtype=np.float32)
    y=y[eligible].astype(np.float32);rain=rain[eligible].astype(np.float32);seq=seq[eligible]
    actual=np.concatenate([actual[eligible],rain[...,None]],axis=-1)
    baseline=baseline[eligible];base_rain=(baseline[...,METRICS.index('precipitation_mm')]>=RAIN_THRESHOLD_MM).astype(float)
    baseline=np.concatenate([baseline,base_rain[...,None]],axis=-1)
    masks={s:parts.split.eq(s).to_numpy() for s in ('train','validation','test')}
    if any(m.sum()<1 for m in masks.values()): raise StoreError('At least one split has no common complete training/evaluation origins.')
    for s,m in masks.items():
        t=parts.loc[m,'timestamp_utc'];report['splits'][s]={'origins':int(m.sum()),'start':t.min().isoformat(),'end':t.max().isoformat(),'last_target':(t.max()+pd.Timedelta(hours=24)).isoformat()}
    report['excluded_incomplete_common_origins']=removed
    return dict(history=history,parts=parts,indices=idx,x=x,seq=seq,y=y,rain=rain,actual=actual,baseline=baseline,masks=masks,report=report)


def prediction_frame(data, model, predicted):
    """Predicted array must contain validation then test origins in original chronological order."""
    mask=~data['masks']['train'];parts=data['parts'].loc[mask].reset_index(drop=True)
    actual=data['actual'][mask];predicted=np.asarray(predicted)
    if predicted.shape!=actual.shape or not np.isfinite(predicted).all(): raise StoreError(f'{model}: invalid forecast shape or nonfinite values.')
    n=len(parts);h=np.tile(np.arange(1,25),n)
    origins=parts.timestamp_utc.repeat(24).reset_index(drop=True)
    meta=pd.DataFrame({'timestamp_utc':origins,'valid_at':origins+pd.to_timedelta(h,unit='h'),'horizon_hours':h,'split':parts.split.repeat(24).to_numpy()})
    frames=[]
    for j,metric in enumerate(OUTPUTS):
        out=meta.copy();out['metric']=metric;out['actual']=actual[...,j].reshape(-1);out['prediction']=predicted[...,j].reshape(-1);out['model_name']=model;frames.append(out)
    return pd.concat(frames,ignore_index=True)
