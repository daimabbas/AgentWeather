"""Step 10 exploratory analysis on raw valid values, not imputed model inputs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from agentweather.data.cleaning import atomic_write
from agentweather.data.features import METRICS, RAIN_THRESHOLD_MM, FeatureError, load_clean

UNITS = {'temperature_c': '°C', 'humidity_pct': '%', 'precipitation_mm': 'mm/hour',
         'wind_speed_ms': 'm/s', 'wind_direction_deg': 'degrees', 'aqi': 'US AQI scale',
         'uv_index': 'UV Index', 'rain_event': '0=no rain, 1=rain'}


def rain_event(values):
    """Unknown rainfall remains unknown. An event is not a predicted probability."""
    return values.ge(RAIN_THRESHOLD_MM).astype(float).where(values.notna())


def number(value):
    return float(value) if pd.notna(value) and np.isfinite(value) else None


def circular_summary(values):
    rad = np.deg2rad(values.dropna())
    if len(rad) == 0:
        return {'circular_mean_deg': None, 'resultant_length': None}
    s, c = np.sin(rad).mean(), np.cos(rad).mean()
    length = np.hypot(s, c)
    mean = float(np.degrees(np.arctan2(s, c)) % 360) if length > 1e-8 else None
    if mean is not None and np.isclose(mean, 360):
        mean = 0.0
    return {'circular_mean_deg': mean, 'resultant_length': number(length)}


def describe(series, *, direction=False, binary=False):
    x = series.dropna()
    n = len(series)
    stats = {'rows': n, 'valid': len(x), 'missing': n-len(x),
             'missing_pct': (100*(n-len(x))/n) if n else None}
    if direction:
        return {**stats, **circular_summary(x), 'iqr_outlier_flags': None}
    if x.empty:
        return {**stats, **dict.fromkeys(['mean','std','min','q1','median','q3','max','iqr_outlier_flags'])}
    q1, q3 = x.quantile([.25,.75])
    spread = q3-q1
    # Zero-inflated rain/UV distributions can have IQR=0. Don't label every positive value an outlier.
    flags = int(((x < q1-1.5*spread) | (x > q3+1.5*spread)).sum()) if spread > 0 and not binary else None
    return {**stats, 'mean': number(x.mean()), 'std': number(x.std()), 'min': number(x.min()),
            'q1': number(q1), 'median': number(x.median()), 'q3': number(q3), 'max': number(x.max()),
            'iqr_outlier_flags': flags}


def circular_group_mean(group):
    return circular_summary(group)['circular_mean_deg']


def patterns(df, metric, tz):
    local = df.timestamp_utc.dt.tz_convert(tz)
    s = df[metric]
    by_hour = s.groupby(local.dt.hour)
    by_month = s.groupby(local.dt.strftime('%Y-%m'))
    if metric == 'wind_direction_deg':
        hourly, monthly = by_hour.agg(circular_group_mean), by_month.agg(circular_group_mean)
    else:
        hourly, monthly = by_hour.mean(), by_month.mean()
    return hourly.reindex(range(24)), monthly


def plot_metric(df, metric, tz, dest):
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    fig, axes = plt.subplots(2,2,figsize=(12,7), layout='constrained')
    t = df.timestamp_utc.dt.tz_convert(tz)
    x = df[metric]
    direction = metric == 'wind_direction_deg'
    unit = UNITS[metric]
    fig.suptitle(f'{metric.replace("_", " ").title()} | archive estimates', fontsize=15)
    ax = axes[0,0]
    if direction:
        ax.scatter(t, x, s=3, alpha=.6)
        ax.set_ylim(0,360)
    else:
        ax.plot(t, x, linewidth=.65)
    ax.set(title='Historical time series', ylabel=unit)
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=6))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d', tz=t.dt.tz))
    ax = axes[0,1]
    if x.notna().any():
        if metric == 'rain_event':
            counts = x.value_counts().reindex([0.,1.],fill_value=0)
            ax.bar(['No rain','Rain'], counts.values)
        else:
            ax.hist(x.dropna(), bins=np.linspace(0,360,25) if direction else 30, edgecolor='white')
            ax.set_xlabel(unit)
    else:
        ax.text(.5,.5,'No valid values',transform=ax.transAxes,ha='center')
    ax.set(title='Distribution', ylabel='Hours')
    hourly, monthly = patterns(df,metric,tz)
    title = 'Circular mean' if direction else ('Rain event frequency' if metric == 'rain_event' else 'Mean')
    for ax, series, xlabel in [(axes[1,0],hourly,'Local hour'),(axes[1,1],monthly,'Local month')]:
        if len(series):
            ax.plot(list(range(len(series))), pd.to_numeric(series,errors='coerce').to_numpy(dtype=float), marker='.', linestyle='none' if direction else '-')
            if xlabel == 'Local month':
                ix = np.arange(0,len(series),max(1,int(np.ceil(len(series)/8))))
                ax.set_xticks(ix, [str(series.index[i]) for i in ix], rotation=30)
            else:
                ax.set_xticks(range(0,24,3))
        if direction:
            ax.set_ylim(0,360)
        if metric == 'rain_event':
            ax.set_ylim(0,1)
        ax.set(title=title+' by '+xlabel.lower(),xlabel=xlabel,ylabel=unit if metric!='rain_event' else 'Fraction of valid hours')
    for ax in axes.flat:
        ax.grid(alpha=.2)
    try:
        fig.savefig(dest,dpi=130)
    finally:
        plt.close(fig)


def plot_missingness(hist, live, dest):
    import matplotlib.pyplot as plt
    metrics = list(METRICS)+['rain_event']
    def percent(frame):
        return frame[metrics].isna().mean().to_numpy()*100 if len(frame) else [np.nan]*len(metrics)
    fig, ax = plt.subplots(figsize=(11,6),layout='constrained')
    y = np.arange(len(metrics))
    ax.barh(y-.18,percent(hist),height=.36,label=f'Archive ({len(hist)} rows)')
    ax.barh(y+.18,percent(live),height=.36,label=f'Live ({len(live)} rows)')
    ax.set(yticks=y,yticklabels=metrics,xlim=(0,100),xlabel='Missing raw values (%)',title='Missingness by source pair (not imputed inputs)')
    ax.legend()
    try:
        fig.savefig(dest,dpi=130)
    finally:
        plt.close(fig)


def correlation_frame(df):
    corr = df[[m for m in METRICS if m!='wind_direction_deg']].copy()
    corr['wind_direction_sin'] = np.sin(np.deg2rad(df.wind_direction_deg))
    corr['wind_direction_cos'] = np.cos(np.deg2rad(df.wind_direction_deg))
    return corr.corr(min_periods=3)


def plot_correlation(corr,dest):
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,8),layout='constrained')
    image=ax.imshow(corr.to_numpy(),vmin=-1,vmax=1,cmap='coolwarm')
    ax.set_xticks(range(len(corr)),corr.columns,rotation=45,ha='right')
    ax.set_yticks(range(len(corr)),corr.index)
    ax.set_title('Archive Pearson correlation | circular wind components')
    for i in range(len(corr)):
        for j in range(len(corr)):
            val=corr.iloc[i,j]
            ax.text(j,i,f'{val:.2f}' if pd.notna(val) else 'NA',ha='center',va='center',fontsize=8)
    fig.colorbar(image,ax=ax,shrink=.8)
    try:
        fig.savefig(dest,dpi=130)
    finally:
        plt.close(fig)


def run_eda(processed_dir, *, city, timezone_name):
    folder=Path(processed_dir)
    hist=load_clean(folder/'historical_clean.csv',city=city,dataset='historical_model_estimates')
    live=load_clean(folder/'live_clean.csv',city=city,dataset='live_provider_readings')
    if hist.empty:
        raise FeatureError('Historical clean data is empty.')
    # Only closed hours for comparable hourly summaries, no pooling of providers.
    live_input_rows=len(live)
    live=live.loc[live.is_complete_hour].copy()
    for frame in (hist,live):
        frame['rain_event']=rain_event(frame.precipitation_mm)
    metrics=list(METRICS)+['rain_event']
    out=folder/'eda'; figs=out/'figures'; figs.mkdir(parents=True,exist_ok=True)
    summary={'city':city,'timezone':timezone_name,'rain_event_threshold_mm':RAIN_THRESHOLD_MM,
             'rain_probability_note':'No observed probability; analyze the observed/estimated binary rain event instead.',
             'historical_rows':len(hist),'live_complete_rows':len(live),'live_partial_rows_excluded':live_input_rows-len(live),
             'historical':{},'live':{},'source_pairs':{'historical':['ERA5','CAMS Global'],'live':['OpenWeather','AQICN']},
             'limitations':['Archive estimates are not station observations. Live summaries are descriptive, not a matched-time source validation.',
                            'IQR flags are exploratory only. Skipped for direction, binary events and zero-IQR distributions.',
                            'Rain event frequency is not a calibrated forecast probability.','Keep raw and derived station data private; follow source terms.']}
    records=[]
    for name,frame in [('historical',hist),('live',live)]:
        for m in metrics:
            stats=describe(frame[m],direction=m=='wind_direction_deg',binary=m=='rain_event')
            summary[name][m]=stats
            records.append({'dataset':name,'metric':m,'unit':UNITS[m],**stats})
    summary['historical_rain_event_fraction']=summary['historical']['rain_event']['mean']
    corr=correlation_frame(hist)
    for m in metrics:
        plot_metric(hist,m,timezone_name,figs/f'{m}.png')
    plot_missingness(hist,live,figs/'missingness.png')
    plot_correlation(corr,figs/'correlation.png')
    atomic_write(out/'eda_metric_summary.csv',lambda f:pd.DataFrame(records).to_csv(f,index=False))
    atomic_write(out/'correlation.csv',lambda f:corr.to_csv(f))
    for m in metrics:
        h, mo=patterns(hist,m,timezone_name)
        # Long-form, no assumption that all months are present.
        p=pd.concat([h.rename('value').rename_axis('period').reset_index().assign(group='local_hour'),
                     mo.rename('value').rename_axis('period').reset_index().assign(group='local_month')],ignore_index=True)
        atomic_write(out/f'{m}_patterns.csv',lambda f:p.to_csv(f,index=False))
    summary['figures']=[f'{m}.png' for m in metrics]+['missingness.png','correlation.png']
    atomic_write(out/'eda_summary.json',lambda f:json.dump(summary,f,indent=2,allow_nan=False))
    return summary
