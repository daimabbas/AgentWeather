"""Step 12: timestamp-safe 1..24 hour labels and chronological partitions."""
import numpy as np
import pandas as pd
from agentweather.data.features import METRICS, RAIN_THRESHOLD_MM
from agentweather.data.store import HISTORICAL, feature_columns, stable_id, StoreError

HORIZONS = range(1, 25)
LABELS = ['target_'+m for m in METRICS] + ['target_rain_event']


def validate_history(frame, city):
    names = feature_columns()
    required = {'city','dataset','timestamp_utc','weather_source','air_source',
                'complete_feature_vector','is_complete_hour', *names, *['raw_'+m for m in METRICS]}
    if required-set(frame.columns):
        raise StoreError('Missing historical feature columns; complete Steps 10 and 11.')
    df = frame.loc[frame.city.eq(city)&frame.dataset.eq(HISTORICAL)].copy()
    if df.empty or not (df.weather_source.eq('open_meteo_era5') & df.air_source.eq('open_meteo_cams_global')).all():
        raise StoreError('Historical source pair is missing or invalid.')
    df['timestamp_utc'] = pd.to_datetime(df.timestamp_utc,utc=True,errors='raise')
    df = df.sort_values('timestamp_utc').reset_index(drop=True)
    ts = df.timestamp_utc
    if ts.isna().any() or ts.duplicated().any() or (ts != ts.dt.floor('h')).any() or (ts.diff().dropna()!=pd.Timedelta(hours=1)).any():
        raise StoreError('Historical timestamps must be unique, consecutive UTC hours. Rerun cleaning.')
    if not df.is_complete_hour.astype(str).str.lower().isin(['true','1']).all():
        raise StoreError('Incomplete historical hours are not valid label sources.')
    for c in names+['raw_'+m for m in METRICS]:
        df[c] = pd.to_numeric(df[c],errors='coerce').replace([np.inf,-np.inf],np.nan)
    return df


def make_targets(df):
    """Store all matured origins; never fill missing labels or use live sources."""
    n = len(df)-24
    if n <= 0:
        raise StoreError('At least 25 historical hours are needed for targets.')
    origin = df.iloc[:n]
    tables=[]
    for h in HORIZONS:
        future = df.iloc[h:h+n].reset_index(drop=True)
        rows = origin[['city','dataset','timestamp_utc']].reset_index(drop=True).copy()
        rows['valid_at']=future.timestamp_utc
        rows['horizon_hours']=h
        for m in METRICS:
            rows['target_'+m]=future['raw_'+m]
        rain=rows.target_precipitation_mm
        rows['target_rain_event']=(rain>=RAIN_THRESHOLD_MM).astype(float).where(rain.notna())
        rows['record_id']=[stable_id('target',c,d,t.isoformat(),h) for c,d,t in zip(rows.city,rows.dataset,rows.timestamp_utc)]
        tables.append(rows)
    return pd.concat(tables,ignore_index=True).sort_values(['timestamp_utc','horizon_hours']).reset_index(drop=True)


def partition(df):
    """Select complete X rows, reserve final 24, purge labels crossing each boundary."""
    names=feature_columns()
    usable = df.iloc[:-24].loc[lambda x:x[names].notna().all(axis=1)].copy()
    n=len(usable)
    a,b=int(n*.70),int(n*.85)
    if a<25 or b-a<25 or n-b<1:
        raise StoreError('Insufficient complete rows for a 70/15/15 split with 24-hour boundary purges.')
    val_start=usable.timestamp_utc.iloc[a]; test_start=usable.timestamp_utc.iloc[b]
    ts=usable.timestamp_utc; end=ts+pd.Timedelta(hours=24)
    usable['split']=np.select([(ts<val_start)&(end<val_start),
                               (ts>=val_start)&(ts<test_start)&(end<test_start),
                               ts>=test_start],['train','validation','test'],default='purged')
    counts=usable.split.value_counts().to_dict()
    if any(not counts.get(s) for s in ('train','validation','test')):
        raise StoreError('A partition is empty after leakage prevention.')
    report={'eligible_origins_before_purge':n,'warmup_or_missing_feature_rows':len(df)-24-n,
            'unlabelled_tail_hours':24,'purged_origins':int(counts.get('purged',0)),
            'validation_start_utc':val_start.isoformat(),'test_start_utc':test_start.isoformat(),
            'rain_event_threshold_mm':RAIN_THRESHOLD_MM,'feature_columns':names,'splits':{}}
    for s in ('train','validation','test'):
        t=usable.loc[usable.split.eq(s),'timestamp_utc']
        report['splits'][s]={'origins':len(t),'start':t.min().isoformat(),'end':t.max().isoformat(),
                             'last_target':(t.max()+pd.Timedelta(hours=24)).isoformat()}
    return usable.loc[usable.split.ne('purged')].reset_index(drop=True),report
