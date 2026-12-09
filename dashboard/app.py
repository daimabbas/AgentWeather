"""AgentWeather — Streamlit read-only public dashboard.
Run from repository root: python -m streamlit run dashboard/app.py
"""
from pathlib import Path
import os
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from dashboard.data_access import METRICS,GROUPS,load_cloud,select_forecast,historical_frame,circular_mean,latest_eval,dt

st.set_page_config(page_title='AgentWeather | Weather intelligence',page_icon='🌤️',layout='wide',initial_sidebar_state='expanded')
# Environment variables from st.secrets are available in Community Cloud;
# explicitly load only these keys before the shared config reads local .env.
try:
    for key in ('CITY','LATITUDE','LONGITUDE','CITY_TIMEZONE','HOPSWORKS_PROJECT','HOPSWORKS_HOST','HOPSWORKS_API_KEY','AGENTWEATHER_STORAGE_VERSION'):
        if key in st.secrets and str(st.secrets[key]).strip():
            os.environ[key]=str(st.secrets[key])
except FileNotFoundError:
    pass
from agentweather.config import location,ConfigError

COLOR='#1768ac'

@st.cache_data(ttl=300,max_entries=16,show_spinner=False)
def snapshot(page,city,storage_version):
    return load_cloud(page,city)


def caption_time(value):
    if value is None or pd.isna(value):return 'Unavailable'
    try:return pd.Timestamp(value).tz_convert(tz).strftime('%d %b %Y, %I:%M %p %Z')
    except (TypeError,ValueError):return 'Unavailable'


def table(name):return data['tables'].get(name,pd.DataFrame())


def display_table(df):
    if df.empty:st.info('No records available for this view.');return
    frame=df.copy()
    # Show only selected columns. Format timestamps in local time.
    for c in ('logged_at','valid_at','expires_at','event_time','data_cutoff'):
        if c in frame:frame[c]=dt(frame[c]).map(caption_time)
    st.dataframe(frame,hide_index=True,use_container_width=True)


def unavailable(group):
    reason=data['errors'].get(group)
    if reason:st.warning(f'{group}: {reason}. Check the corresponding pipeline in Hopsworks or GitHub Actions.')


def choose_metric(label,key):
    return st.selectbox(label,list(METRICS),format_func=lambda m:METRICS[m][0],key=key)


def chart(fig):
    fig.update_layout(margin=dict(l=12,r=12,t=38,b=12),height=360,legend_title_text='')
    st.plotly_chart(fig,use_container_width=True)


def forecast_status():
    unavailable('forecast_ledger');unavailable('agent_decision_log')
    result=select_forecast(table('forecast_ledger'),table('agent_decision_log'),decision_read_ok='agent_decision_log' in data['tables'])
    if result['frame'].empty:
        st.warning('No complete verified 24-hour forecast is available. Complete Steps 14–18 and resolve any failed cloud writes.')
    elif not result['fresh']:
        st.warning(result['reason'])
    else:
        st.success(result['reason'])
    if result['issued_at'] is not None:
        st.caption(f"Issued: {caption_time(result['issued_at'])} · Model context cutoff: {caption_time(result['origin'])}")
    st.caption('Experimental model output from modeled weather and air-quality context, not official forecasts or NED station measurements. Historical/live source shift may affect accuracy.')
    return result


def forecast_display(frame,metric):
    f=frame.loc[frame.metric.eq(metric)].copy()
    f['Forecast time']=f.valid_at.dt.tz_convert(tz).dt.strftime('%d %b %H:%M')
    f['Value']=f.prediction*(100 if metric=='rain_probability' else 1)
    return f


def forecast_plot(result,metric):
    if result['frame'].empty:return
    f=forecast_display(result['frame'],metric)
    label,unit=METRICS[metric]
    # Direction markers rather than misleading linear 359°→1° connections.
    if metric=='wind_direction_deg':
        fig=px.scatter(f,x='Forecast time',y='Value',title=label,labels={'Value':unit},color_discrete_sequence=[COLOR])
        fig.update_yaxes(range=[0,360])
    elif metric=='precipitation_mm':
        fig=px.bar(f,x='Forecast time',y='Value',title=label,labels={'Value':unit},color_discrete_sequence=[COLOR])
    else:
        fig=px.line(f,x='Forecast time',y='Value',title=label,labels={'Value':unit},markers=True,color_discrete_sequence=[COLOR])
    if metric in ('rain_probability','humidity_pct'):fig.update_yaxes(range=[0,100])
    chart(fig)
    ref=f.iloc[0];st.caption(f"Model: {ref.model_name} · Version: {ref.model_version} · Status: {ref.status}")


def show_alerts(result):
    st.subheader('Forecast-linked hazard alerts')
    unavailable('weather_alerts')
    if result['frame'].empty or not result['fresh']:
        st.info('No current alert view: a fresh, verified forecast is required. Consult official weather warnings.');return
    f=table('weather_alerts'); d=table('agent_decision_log')
    verified=not d.empty and {'run_id','decision'}.issubset(d) and bool((d.run_id.eq(result['run_id'])&d.decision.eq('alerts_checked')).any())
    if not verified:
        st.info('Alert Agent completion has not been verified for this forecast.');return
    if 'weather_alerts' not in data['tables']:
        st.info('Alert table is unavailable; absence of a record is not proof that conditions are safe.');return
    f=f.loc[f.run_id.eq(result['run_id'])].copy() if 'run_id' in f else pd.DataFrame()
    if 'expires_at' in f:f=f.loc[dt(f.expires_at)>pd.Timestamp.now(tz='UTC')]
    if f.empty:
        st.info('No unexpired alerts recorded by the configured demonstration rules for this forecast.');return
    for row in f.to_dict('records'):
        metric=row['metric']; label,unit=METRICS.get(metric,(metric,''));factor=100 if metric=='rain_probability' else 1
        st.warning(f"{str(row['severity']).upper()} — {label}: {float(row['prediction'])*factor:.1f} {unit} (threshold {float(row['threshold'])*factor:.1f})")
        st.caption(f"Peak: {caption_time(as_timestamp(row['valid_at']))} · Expires: {caption_time(as_timestamp(row['expires_at']))}")
        st.text('General public: '+str(row.get('general_public','')))
        st.text('Sensitive groups: '+str(row.get('sensitive_groups','')))
        st.text('Outdoor workers: '+str(row.get('outdoor_workers','')))
    st.caption('Demonstration rules, not official emergency warnings.')


def as_timestamp(value):return pd.to_datetime(value,utc=True,errors='coerce')


try:city,_,_,tz=location()
except ConfigError:
    st.error('City configuration missing or invalid. Set CITY, LATITUDE, LONGITUDE and CITY_TIMEZONE.');st.stop()

with st.sidebar:
    st.title('🌤️ AgentWeather')
    st.caption('AI-powered weather intelligence')
    st.markdown('---')
    page=st.radio('Explore',list(GROUPS),label_visibility='collapsed')
    st.markdown('---')
    st.caption(f'{city} · {tz}')
    st.caption('Read-only dashboard · 5-minute data cache')
    st.caption('Pipeline execution and credentials remain server-side.')

st.title(f'{page} · {city}')
with st.spinner('Reading Hopsworks…'):
    data=snapshot(page,city,os.getenv("AGENTWEATHER_STORAGE_VERSION","1"))
st.caption('Cloud snapshot fetched: '+caption_time(as_timestamp(data['fetched_at'])))
if 'connection' in data['errors']:
    st.error('Hopsworks connection unavailable ('+data['errors']['connection']+'). Check private app configuration and cloud access. No synthetic data will be shown.')

if page=='Overview':
    result=forecast_status()
    if not result['frame'].empty:
        frame=result['frame']; first=frame.valid_at.min()
        st.subheader(('First forecast hour' if result['fresh'] else 'Last verified issue — first hour')+' · '+caption_time(first))
        for block in (list(METRICS)[:4],list(METRICS)[4:]):
            for col,metric in zip(st.columns(4),block):
                label,unit=METRICS[metric];r=frame.loc[frame.metric.eq(metric)&frame.valid_at.eq(first)].iloc[0]
                value=r.prediction*(100 if metric=='rain_probability' else 1)
                col.metric(label,f'{value:.1f} {unit}')
        forecast_plot(result,'temperature_c')
    st.subheader('Weather report')
    unavailable('weather_reports');reports=table('weather_reports')
    if reports.empty:st.info('Weather Report Agent has not published a report yet.')
    else:
        r=reports.assign(_time=dt(reports.logged_at)).sort_values('_time').iloc[-1]
        match=bool(result['fresh'] and str(r.forecast_run_id)==str(result['run_id']))
        if not match:st.warning('This is the last saved report, not a report for the current verified forecast.')
        st.caption(f"Published {caption_time(r['_time'])} · Method: {r.method}")
        # Render as literal text: no untrusted HTML, images or external links.
        st.text(str(r.report_text))
    show_alerts(result)

elif page=='24-hour forecasts':
    result=forecast_status()
    if not result['frame'].empty:
        metric=choose_metric('Select forecast metric','forecast')
        forecast_plot(result,metric)
        f=forecast_display(result['frame'],metric)
        display_table(f[['valid_at','horizon_hours','Value','model_name','model_version','status']])
        st.caption('All horizons are relative to the displayed issue context. Past valid hours remain historical predictions.')

elif page=='Agent activity':
    result=forecast_status();show_alerts(result)
    st.subheader('Agent decisions')
    d=table('agent_decision_log')
    if not d.empty:
        names=['All',*sorted(d.agent_name.dropna().unique())];name=st.selectbox('Agent',names)
        if name!='All':d=d.loc[d.agent_name.eq(name)]
    display_table(d.head(200))
    st.subheader('LLM calls');unavailable('agent_call_log');calls=table('agent_call_log')
    if not calls.empty:
        a,b,c=st.columns(3);a.metric('Recorded calls',len(calls));b.metric('Successful calls',int(calls.status.eq('ok').sum()));lat=pd.to_numeric(calls.latency_ms,errors='coerce');c.metric('Average latency',f'{lat.mean():.0f} ms' if lat.notna().any() else 'N/A')
    display_table(calls.head(100));st.caption('Prompts and responses are retained privately in Hopsworks, not published.')

elif page=='Historical EDA':
    unavailable('weather_features'); f=historical_frame(table('weather_features'))
    if f.empty:st.info('No historical feature records. Complete Steps 8–11.')
    else:
        st.caption('ERA5 weather / CAMS Global air-quality model estimates via Open-Meteo. Not station observations. Rain occurrence is derived using ≥0.1 mm/hour; it is not observed probability.')
        a,b,c=st.columns(3);a.metric('Hourly records',f'{len(f):,}');b.metric('Rain-event hours',f"{f.rain_event.sum():.0f}" if f.rain_event.notna().any() else 'N/A');c.metric('Period',f"{(f.timestamp.max()-f.timestamp.min()).days+1} days")
        metric=st.selectbox('Analyze metric',[m for m in METRICS if m!='rain_probability']+['rain_event'],format_func=lambda m:'Rain occurrence (probability training label)' if m=='rain_event' else METRICS[m][0]);v=f[metric]
        st.caption('Period: '+caption_time(f.timestamp.min())+' – '+caption_time(f.timestamp.max()))
        agg=circular_mean if metric=='wind_direction_deg' else 'mean'
        f['Date']=f.timestamp.dt.tz_convert(tz).dt.strftime('%Y-%m-%d');f['Hour']=f.timestamp.dt.tz_convert(tz).dt.hour
        f['Month']=f.timestamp.dt.tz_convert(tz).dt.strftime('%Y-%m')
        daily=f.groupby('Date')[metric].agg(agg).reset_index();hour=f.groupby('Hour')[metric].agg(agg).reset_index();month=f.groupby('Month')[metric].agg(agg).reset_index()
        st.write('Daily mean (circular mean for direction)')
        fn=px.scatter if metric=='wind_direction_deg' else px.line
        chart(fn(daily,x='Date',y=metric,color_discrete_sequence=[COLOR]))
        l,r=st.columns(2)
        with l:chart(px.histogram(f,x=metric,nbins=36,title='Distribution',color_discrete_sequence=[COLOR]))
        with r:chart(px.bar(hour,x='Hour',y=metric,title='Local hourly pattern',color_discrete_sequence=[COLOR]))
        chart(px.bar(month,x='Month',y=metric,title='Monthly pattern',color_discrete_sequence=[COLOR]))
        stats=f.drop(columns=['timestamp','Date','Hour','Month']).select_dtypes(include='number');quality=pd.DataFrame({'valid':stats.count(),'missing':stats.isna().sum(),'missing_pct':stats.isna().mean()*100})
        st.subheader('Missingness and summary');display_table(quality.reset_index(names='metric'))
        # Do not compute linear correlation on circular angles.
        corr=stats.drop(columns=['wind_direction_deg']);corr=corr.assign(wind_sin=np.sin(np.deg2rad(stats.wind_direction_deg)),wind_cos=np.cos(np.deg2rad(stats.wind_direction_deg))).corr()
        st.subheader('Correlation matrix');chart(px.imshow(corr,zmin=-1,zmax=1,color_continuous_scale='RdBu_r',aspect='auto'))
        st.caption('Correlations are descriptive; missing or constant series may have undefined values.')

elif page=='Model performance':
    unavailable('registry');unavailable('model_evaluation');active=data['active'];f,run=latest_eval(table('model_evaluation'),active)
    if active:
        st.subheader(f"Active champion manifest · v{active['version']}")
        display_table(pd.DataFrame([{'metric':m,**v} for m,v in active['champions'].items()]))
    else:st.info('No registered champion manifest available. Evaluation rows alone do not prove activation.')
    if not f.empty:
        metric=choose_metric('Metric','evaluation');split=st.radio('Dataset',['validation','test'],horizontal=True)
        horizon=st.selectbox('Forecast horizon',['All 24 horizons',*range(1,25)])
        h=0 if horizon=='All 24 horizons' else horizon
        q=f.loc[f.metric.eq(metric)&f.split.eq(split)&pd.to_numeric(f.horizon_hours,errors='coerce').eq(h)]
        score='brier' if metric=='rain_probability' else 'angular_mae' if metric=='wind_direction_deg' else 'rmse'
        if not q.empty:
            chart(px.bar(q,x='model_name',y=score,title=f'{score.upper()} · lower is better',color='model_name'))
            display_table(q[[c for c in ('model_name','model_version','rmse','mae','r2','brier','angular_mae','sample_count','selected') if c in q]])
        else:st.info('No comparable evaluation rows found.')
        st.caption('Baseline is previous-day persistence. Wind direction RMSE/MAE/R² use circular components. Model selection is validation-only; test results are held out.')
        st.caption('Evaluation cycle: '+str(run))
    else:st.info('Complete Step 14 to populate evaluation results.')

elif page=='Explainability':
    unavailable('registry');active=data['active'];exp=data['explanations'];evals,run=latest_eval(table('model_evaluation'),active)
    if exp.empty:st.info('No registered explanation bundle yet. Complete Step 14.')
    else:
        st.caption('Explanations for candidates in the current registered evaluation cycle, not necessarily retained older champions. Random Forest TreeSHAP, LSTM temporal permutation sensitivity and SARIMAX coefficients are distinct methods.')
        family=st.selectbox('Model family',sorted(exp.model_name.dropna().unique()));x=exp.loc[exp.model_name.eq(family)];metric=st.selectbox('Explained output',sorted(x.metric.dropna().unique()));x=x.loc[x.metric.eq(metric)].copy();x['importance']=pd.to_numeric(x.importance,errors='coerce');x=x.dropna(subset=['importance']).nlargest(12,'importance').sort_values('importance')
        versions=evals.loc[evals.model_name.eq(family),'model_version'].dropna().astype(str).unique() if not evals.empty else []
        st.caption(f"Candidate version: {', '.join(versions) if len(versions) else 'Unavailable'} · Evaluation cycle: {run or 'unknown'}")
        if not x.empty:
            st.caption(str(x.method.iloc[0]));chart(px.bar(x,x='importance',y='feature',orientation='h',title='Top feature contributions',color_discrete_sequence=[COLOR]));display_table(x[['feature','importance','horizon_hours']])
        if active and metric in active['champions']:
            ref=active['champions'][metric];st.caption(f"Active champion: {ref['model_name']} v{ref['model_version']}")

elif page=='Drift monitoring':
    unavailable('drift_log');f=table('drift_log')
    if f.empty:st.info('No drift checks recorded yet. Run the four-agent graph.')
    else:
        a,b,c=st.columns(3);a.metric('Logged checks / actions',len(f));b.metric('Threshold breaches',int(f.status.eq('breach').sum()));c.metric('Insufficient-data records',int(f.status.eq('insufficient_data').sum()))
        kind=st.selectbox('Drift type',sorted(f.drift_type.dropna().unique()));x=f.loc[f.drift_type.eq(kind)];names=sorted(x.metric.dropna().unique());m=st.selectbox('Metric / feature',names) if names else None
        if m is not None:x=x.loc[x.metric.eq(m)]
        v=x.assign(score=pd.to_numeric(x.score,errors='coerce'),threshold=pd.to_numeric(x.threshold,errors='coerce')).dropna(subset=['score']).sort_values('logged_at')
        if not v.empty:
            v['Time']=v.logged_at.map(caption_time);chart(px.line(v,x='Time',y=['score','threshold'],title='Observed drift score vs threshold',markers=True))
        display_table(x.head(200));st.subheader('Retraining actions');display_table(f.loc[f.drift_type.eq('training_request')].head(100))
    st.caption('PSI measures data shift; model-error comparisons use matured +24-hour forecasts. Cross-source proxy errors and insufficient labels are limitations, not evidence of no drift.')

elif page=='Failures':
    for name,label in [('agent_failure_log','Agent failures'),('ingestion_failure_log','Ingestion failures'),('agent_call_log','LLM call failures')]:
        st.subheader(label);unavailable(name);f=table(name)
        if name=='agent_call_log' and not f.empty:f=f.loc[~f.status.eq('ok')]
        display_table(f.head(200))
    st.caption('Only recorded failures are shown. A cloud outage can prevent writes; inspect GitHub Actions run logs separately. Raw error strings, prompt text and responses remain private.')

st.divider()
st.caption('AgentWeather · Educational prototype · Sources: OpenWeather, AQICN/WAQI (NED Main Campus), Open-Meteo, ERA5 (ECMWF/Copernicus) and CAMS. Forecasts use modeled context; public display excludes raw station archives. Follow official advisories for decisions.')
