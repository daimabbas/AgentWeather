"""Operational model context, NOT station observations or ERA5 reanalysis.
Only valid times through the current UTC hour enter our model. The provider's
stitched recent forecasts are not guaranteed historical as-issued observations.
"""
import numpy as np
import pandas as pd
from agentweather.collectors.common import request_json, number
from agentweather.data.features import METRICS, build_features
from agentweather.data.store import StoreError, stable_id, normalize

DATASET = 'operational_model_context'
WEATHER = 'open_meteo_forecast_best_match'
AIR = 'open_meteo_cams_global_recent'
SCALE = 'Open-Meteo US EPA-based AQI'
QUALITY = 'degraded_source_shift'
CONTEXT_HOURS = 49  # maximum lag is 48, inclusive of the origin
W_FIELDS = {'temperature_2m':('temperature_c',-100,70,'°C'),
            'relative_humidity_2m':('humidity_pct',0,100,'%'),
            'precipitation':('precipitation_mm',0,None,'mm'),
            'wind_speed_10m':('wind_speed_ms',0,None,'m/s'),
            'wind_direction_10m':('wind_direction_deg',0,360,'°')}
A_FIELDS = {'us_aqi':('aqi',0,None,None),'uv_index':('uv_index',0,None,None)}

def parse_context(payload, fields, index):
    if payload.get('error') or payload.get('utc_offset_seconds') != 0:
        raise StoreError('Recent context API error or non-UTC response.')
    h=payload.get('hourly');units=payload.get('hourly_units')
    if not isinstance(h,dict) or not isinstance(units,dict) or not isinstance(h.get('time'),list):
        raise StoreError('Recent context is missing hourly data or units.')
    ts=pd.to_datetime(h['time'],utc=True,errors='coerce')
    if ts.isna().any() or ts.duplicated().any() or (ts!=ts.floor('h')).any():
        raise StoreError('Recent context contains invalid hourly timestamps.')
    result={}
    for key,(name,lo,hi,unit) in fields.items():
        values=h.get(key)
        if not isinstance(values,list) or len(values)!=len(ts) or key not in units or (unit is not None and units[key]!=unit):
            raise StoreError('Recent context field or unit mismatch: '+key)
        # Reindex first: discard every future value. Missing past values stay missing.
        s=pd.Series(values,index=ts).reindex(index).map(lambda v:number(v,lo,hi)).astype(float)
        if name=='wind_direction_deg':s=s%360
        result[name]=s
    frame=pd.DataFrame(result,index=index)
    if not np.isfinite(frame.to_numpy()).all():
        raise StoreError('Recent context incomplete for required 49 hours; no forecast published.')
    return frame


def fetch_recent_context(*,city,lat,lon,timezone_name,origin,run_id,request=request_json,clock=None):
    if clock is None:clock=lambda:pd.Timestamp.now(tz='UTC')
    origin=pd.Timestamp(origin)
    if origin.tzinfo is None or origin!=origin.floor('h'):
        raise StoreError('Forecast origin must be a timezone-aware whole hour.')
    origin=origin.tz_convert('UTC')
    index=pd.date_range(end=origin,periods=CONTEXT_HOURS,freq='h',tz='UTC',name='timestamp_utc')
    common={'latitude':lat,'longitude':lon,'timezone':'GMT','past_days':4,'forecast_days':1}
    w=request('https://api.open-meteo.com/v1/forecast',{**common,'hourly':','.join(W_FIELDS),'models':'best_match','temperature_unit':'celsius','wind_speed_unit':'ms','precipitation_unit':'mm'})
    a=request('https://air-quality-api.open-meteo.com/v1/air-quality',{**common,'hourly':','.join(A_FIELDS),'domains':'cams_global'})
    captured=pd.Timestamp(clock()).tz_convert('UTC').floor('s')
    if captured<origin or captured>=origin+pd.Timedelta(hours=1):
        raise StoreError('Context collection crossed the forecast hour; rerun for a fresh origin.')
    weather=parse_context(w,W_FIELDS,index);air=parse_context(a,A_FIELDS,index)
    clean=weather.join(air).reset_index()
    for m in METRICS:clean['input_'+m]=clean[m]
    clean['city']=city;clean['dataset']=DATASET;clean['as_of_utc']=captured;clean['is_complete_hour']=True
    clean['weather_source']=WEATHER;clean['air_source']=AIR;clean['air_aqi_scale']=SCALE
    features,names=build_features(clean,timezone_name=timezone_name)
    features['record_id']=[stable_id('operational_context',city,run_id,t.isoformat()) for t in features.timestamp_utc]
    # Keep estimates distinct from real observations. Snapshot IDs retain the
    # actual collection time, rather than overwriting earlier issued inputs.
    raw={}
    for group,source,payload,frame in [('weather_raw',WEATHER,w,weather),('air_quality_raw',AIR,a,air)]:
        rows=frame.reset_index().rename(columns={'timestamp_utc':'observed_at'})
        rows['city']=city;rows['source']=source;rows['station_id']=f'location:{lat:.6f},{lon:.6f}'
        rows['data_kind']='recent_model_estimate_not_observation';rows['ingested_at']=captured
        rows['latitude']=lat;rows['longitude']=lon
        rows['provider_latitude']=number(payload.get('latitude'),-90,90);rows['provider_longitude']=number(payload.get('longitude'),-180,180)
        rows['attribution']='Open-Meteo; CAMS Global' if group=='air_quality_raw' else 'Open-Meteo; best-match weather model'
        if group=='weather_raw':rows['precipitation_period']='preceding_1h_ending_at_observed_at'
        else:rows['aqi_scale']=SCALE
        rows['record_id']=[stable_id('operational_raw',city,run_id,source,t.isoformat()) for t in rows.observed_at]
        raw[group]=rows
    return features,raw
