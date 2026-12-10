"""AgentWeather — Streamlit read-only public dashboard.
Run from repository root: python -m streamlit run dashboard/app.py
"""
from pathlib import Path
import os
import sys
from html import escape

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from dashboard.data_access import METRICS,GROUPS,historical_frame,circular_mean,latest_eval,dt
from dashboard.snapshot import load_snapshot,forecast_from_snapshot,MAX_AGE
from dashboard.themes import THEMES, DEFAULT_THEME

st.set_page_config(page_title='AgentWeather | Weather intelligence',page_icon='🌤️',layout='wide',initial_sidebar_state='expanded')
# Environment variables from st.secrets are available in Community Cloud;
# explicitly load only these keys before the shared config reads local .env.
try:
    for key in ('CITY','LATITUDE','LONGITUDE','CITY_TIMEZONE','AGENTWEATHER_STORAGE_VERSION'):
        if key in st.secrets and str(st.secrets[key]).strip():
            os.environ[key]=str(st.secrets[key])
except FileNotFoundError:
    pass
from agentweather.config import location,ConfigError

# Theme is per browser session; never mutate shared Plotly defaults.
if st.session_state.get('aw_theme') not in THEMES:
    st.session_state['aw_theme'] = DEFAULT_THEME
THEME = THEMES[st.session_state['aw_theme']]
COLOR = THEME.accent
PALETTE = list(THEME.palette)
st.markdown('<style>'+THEME.css()+Path(__file__).with_name('theme.css').read_text(encoding='utf-8')+'</style>',unsafe_allow_html=True)

PAGE_DETAILS={
    'Overview':('Weather intelligence','Your next 24 hours, in focus. Explore verified model predictions, AI-generated outlooks and forecast-linked advisories.'),
    '24-hour forecasts':('Forecast explorer','Explore hourly predictions for all six weather and air-quality groups, with model versions and issue times.'),
    'Agent activity':('Agent activity','Follow the four-agent workflow, forecast-linked alerts and recorded language-model calls.'),
    'Historical EDA':('Historical analytics','Explore modeled historical weather, distributions, local hourly patterns and data quality.'),
    'Model performance':('Model performance','Compare candidate models and the naive baseline using held-out evaluation and active champions.'),
    'Explainability':('Model explainability','Explore the inputs and model-specific methods behind the registered candidate predictions.'),
    'Drift monitoring':('Drift monitoring','Track data shift, mature forecast errors, threshold breaches and retraining decisions.'),
    'Failures':('System reliability','Inspect recorded agent, ingestion and language-model failures without exposing private diagnostic data.'),
}
NAV_ICONS={'Overview':'◈','24-hour forecasts':'◷','Agent activity':'✧','Historical EDA':'▥','Model performance':'◉','Explainability':'◇','Drift monitoring':'≋','Failures':'⊘'}
ICON_PATHS={
    'temperature_c':'<path d="M9 14.8V5a3 3 0 0 1 6 0v9.8a5 5 0 1 1-6 0Z"/><path d="M12 8v9"/><circle cx="12" cy="18" r="1.5"/>',
    'aqi':'<path d="M3 8h12a2.5 2.5 0 1 0-2.5-2.5M3 12h16a2.5 2.5 0 1 1-2.5 2.5M5 16h7a2.5 2.5 0 1 1-2.5 2.5"/>',
    'precipitation_mm':'<path d="M6 16h12a4 4 0 0 0 0-8 6 6 0 0 0-11-1 4.5 4.5 0 0 0-1 9ZM8 19l-1 2m6-2-1 2m6-2-1 2"/>',
    'rain_probability':'<path d="M3 12a9 9 0 0 1 18 0H3Zm9 0v7a2 2 0 0 0 4 0M12 3V2"/>',
    'humidity_pct':'<path d="M12 3C9 7 5 11 5 15a7 7 0 0 0 14 0c0-4-4-8-7-12Z"/><path d="M8 15a4 4 0 0 0 3 4"/>',
    'uv_index':'<circle cx="12" cy="12" r="4"/><path d="M12 2v3m0 14v3M2 12h3m14 0h3M5 5l2 2m10 10 2 2M5 19l2-2M17 7l2-2"/>',
    'wind_speed_ms':'<path d="M3 8h12a2.5 2.5 0 1 0-2.5-2.5M3 12h16a2.5 2.5 0 1 1-2.5 2.5M5 16h7a2.5 2.5 0 1 1-2.5 2.5"/>',
    'wind_direction_deg':'<circle cx="12" cy="12" r="9"/><path d="m16 8-2 6-6 2 2-6 6-2Z"/>',
    'brand':'<circle cx="14" cy="8" r="4"/><path d="M14 1v2m7 5h2m-4-5 1.5-1.5M7 20h11a4 4 0 1 0-.3-8A6 6 0 0 0 7 11a4.5 4.5 0 0 0 0 9Z"/>',
}
METRIC_ACCENTS=dict(zip(METRICS,[PALETTE[i] for i in (2,1,5,0,0,6,3,5)]))
SHORT_LABELS={'temperature_c':'Temperature','aqi':'Air quality · US AQI estimate','precipitation_mm':'Hourly precipitation','rain_probability':'Rain probability','humidity_pct':'Relative humidity','uv_index':'UV index','wind_speed_ms':'Wind speed','wind_direction_deg':'Wind direction'}


def html_block(markup):
    # Only static UI markup and HTML-escaped presentation values enter this helper.
    st.markdown(markup,unsafe_allow_html=True)


def svg_icon(key):
    return '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'+ICON_PATHS[key]+'</svg>'


def page_heading(page,city):
    heading,description=PAGE_DETAILS[page]
    html_block(f"""<div class="aw-page-heading"><div><div class="aw-eyebrow">AGENTWEATHER / {escape(page.upper())}</div><h1>{escape(heading)}</h1><p>{escape(description)}</p></div><div class="aw-chip"><span class="aw-dot"></span>{escape(city)} · {escape(tz)}</div></div>""")


def metric_card(metric,value=None):
    unit=METRICS[metric][1]
    number='—' if value is None else f'{float(value):.1f}'
    note='No verified value' if value is None else 'First forecast hour'
    # Color and icon come exclusively from constant dictionaries.
    html_block(f"""<div class="aw-kpi" style="--metric-accent:{METRIC_ACCENTS[metric]}"><div class="aw-kpi-top"><span class="aw-kpi-icon">{svg_icon(metric)}</span></div><div class="aw-kpi-label">{escape(SHORT_LABELS[metric])}</div><div class="aw-kpi-value">{escape(number)} <span class="aw-kpi-unit">{escape(unit)}</span></div><div class="aw-kpi-note">{escape(note)}</div></div>""")


def overview_hero(result):
    frame=result['frame']
    available=not frame.empty
    temps=frame.loc[frame.metric.eq('temperature_c'),'prediction'] if available else pd.Series(dtype=float)
    temp_range=f'{temps.min():.0f}° – {temps.max():.0f}°' if not temps.empty else '—'
    status='VERIFIED EXPERIMENTAL FORECAST' if result['fresh'] else 'LAST VERIFIED ISSUE · NOT CURRENT' if available else 'AWAITING VERIFIED FORECAST'
    text=(f"Model context: {caption_time(result['origin'])}. 24 hourly horizons across eight predicted outputs."
          if available else 'No complete verified forecast is available. The dashboard will display predictions once the cloud pipeline publishes a complete batch.')
    html_block(f"""<div class="aw-hero"><div class="aw-hero-copy"><div class="aw-eyebrow"><span class="aw-dot"></span>{escape(status)}</div><h2>{escape(city)} weather outlook</h2><p>{escape(text)}</p></div><div class="aw-hero-data"><div class="aw-hero-label">24-hour temperature range</div><div class="aw-hero-value">{escape(temp_range)}</div><div class="aw-hero-note">{escape('Model estimate · °C' if available else 'Awaiting model output')}</div></div></div>""")
    if available:
        first=frame.valid_at.min()
        st.caption(('First forecast hour' if result['fresh'] else 'Last verified issue — first hour')+' · '+caption_time(first))
    else:
        first=None
        st.caption('First forecast hour · awaiting verified data')
    for block in (list(METRICS)[:4],list(METRICS)[4:]):
        for col,metric in zip(st.columns(4),block):
            value=None
            if available:
                row=frame.loc[frame.metric.eq(metric)&frame.valid_at.eq(first)].iloc[0]
                value=row.prediction*(100 if metric=='rain_probability' else 1)
            with col:metric_card(metric,value)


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
    if reason:
        stamp=data.get('group_times',{}).get(group)
        old=f' Last available data: {caption_time(as_timestamp(stamp))}.' if stamp else ''
        st.warning(f'{group}: {reason}.{old} Check the snapshot publisher or corresponding pipeline in GitHub Actions.')


def choose_metric(label,key):
    return st.selectbox(label,list(METRICS),format_func=lambda m:METRICS[m][0],key=key)


def chart(fig):
    fig.update_layout(template=THEME.plot_template,paper_bgcolor=THEME.panel,plot_bgcolor=THEME.panel,
        font=dict(color=THEME.muted,size=12),title_font=dict(color=THEME.text,size=17),
        margin=dict(l=24,r=22,t=55,b=40),height=365,legend_title_text='',
        legend=dict(orientation='h',y=-0.22),hoverlabel=dict(bgcolor=THEME.panel2,font_color=THEME.text),
        colorway=PALETTE)
    fig.update_xaxes(gridcolor=THEME.line,linecolor=THEME.line,zerolinecolor=THEME.line,automargin=True)
    fig.update_yaxes(gridcolor=THEME.line,linecolor=THEME.line,zerolinecolor=THEME.line,automargin=True)
    fig.update_traces(selector=dict(type='scatter'),marker=dict(size=6),line=dict(width=2.6))
    fig.update_traces(selector=dict(type='bar'),marker_line_width=0,opacity=.88)
    st.plotly_chart(fig,use_container_width=True,theme=None,config={'displaylogo':False,'responsive':True})


def forecast_status():
    unavailable('forecast_ledger');unavailable('agent_decision_log')
    result=forecast_from_snapshot(data)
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
    if 'weather_alerts' not in data['tables'] or 'weather_alerts' in data['errors']:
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
    html_block(f'<div class="aw-brand"><div class="aw-logo">{svg_icon("brand")}</div><div><div class="aw-brand-name">AgentWeather</div><div class="aw-brand-sub">Weather intelligence</div></div></div>')
    if st.session_state.get('aw_page') not in GROUPS:
        st.session_state['aw_page']='Overview'
    page=st.session_state['aw_page']
    for section,pages in (('Workspace',list(GROUPS)[:3]),('Analytics',list(GROUPS)[3:6]),('Operations',list(GROUPS)[6:])):
        html_block(f'<div class="aw-side-label">{escape(section)}</div>')
        for target in pages:
            st.button(f'{NAV_ICONS[target]}   {target}',key='aw_nav_'+target,
                      type='primary' if target==page else 'secondary',use_container_width=True,
                      on_click=lambda target=target:st.session_state.update(aw_page=target))
    html_block('<div class="aw-side-label">Appearance</div>')
    st.selectbox('Color theme', list(THEMES), key='aw_theme', label_visibility='collapsed')
    swatches=''.join(f'<i style="background:{c}" aria-hidden="true"></i>' for c in (THEME.bg,THEME.panel2,THEME.accent,THEME.accent2))
    html_block(f'<div class="aw-theme-preview"><span>{escape(st.session_state["aw_theme"])}</span><div class="aw-theme-swatches">{swatches}</div></div>')
    html_block('<div class="aw-side-label">Data connection</div>')
    html_block(f'<div class="aw-sidebar-status"><div class="aw-location"><span class="aw-dot"></span>{escape(city)}</div><small>{escape(tz)}<br>Published cloud snapshot<br>Hourly pipeline updates<br>Shared snapshot cache: 1 min</small></div>')
    html_block('<div class="aw-side-footer">Educational prototype · Credentials and pipeline execution remain server-side.</div>')

page_heading(page,city)
# Navigation and theme changes never call the cloud SDK.
data=load_snapshot(city)
cache_label='Shared snapshot cache' if data['cache_hit'] else 'Published snapshot'
html_block(f'<div class="aw-snapshot"><span class="aw-dot"></span> Published: {escape(caption_time(as_timestamp(data["fetched_at"])))} · {cache_label} · Storage V{escape(os.getenv("AGENTWEATHER_STORAGE_VERSION","2"))}</div>')
if not data['snapshot_available']:
    st.warning(data['snapshot_note'])
elif not data['transport_ok']:
    st.warning(data['snapshot_note'])
elif pd.Timestamp.now(tz='UTC')-as_timestamp(data['fetched_at'])>MAX_AGE:
    st.warning('The published snapshot is older than expected. Forecasts are shown as historical, not current.')
if 'connection' in data['errors']:
    st.warning('Cloud was unavailable at publication. Prior data is labelled with its original snapshot time.')

if page=='Overview':
    result=forecast_status()
    overview_hero(result)
    html_block('<div class="aw-section-label">Forecast explorer</div>')
    st.subheader('The next 24 hours')
    if not result['frame'].empty:
        metric=choose_metric('Explore a weather metric','overview_forecast')
        forecast_plot(result,metric)
    else:
        st.info('Hourly charts will appear after a complete verified forecast is published.')
    html_block('<div class="aw-section-label">Agent intelligence</div>')
    report_col,alert_col=st.columns([1.15,1])
    with report_col:
        with st.container(border=True):
            st.subheader('Weather report')
            unavailable('weather_reports');reports=table('weather_reports')
            if reports.empty:st.info('Weather Report Agent has not published a report yet.')
            else:
                r=reports.assign(_time=dt(reports.logged_at)).sort_values('_time').iloc[-1]
                match=bool(result['fresh'] and 'weather_reports' not in data['errors'] and str(r.forecast_run_id)==str(result['run_id']))
                if not match:st.warning('This is the last saved report, not a report for the current verified forecast.')
                st.caption(f"Published {caption_time(r['_time'])} · Method: {r.method}")
                # Render as literal text: no untrusted HTML, images or external links.
                st.text(str(r.report_text))
    with alert_col:
        with st.container(border=True):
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
    display_table(calls.head(100));st.caption('Recent published calls only. Full history, prompts and responses are retained privately in Hopsworks.')

elif page=='Historical EDA':
    unavailable('weather_features'); f=historical_frame(table('weather_features'))
    if f.empty:st.info('No historical feature records. Complete Steps 8–11.')
    else:
        st.caption('Up to 180 days of ERA5 weather / CAMS Global air-quality model estimates via Open-Meteo. Not station observations. Rain occurrence is derived using ≥0.1 mm/hour; it is not observed probability.')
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
            chart(px.bar(q,x='model_name',y=score,title=f'{score.upper()} · lower is better',color='model_name',color_discrete_sequence=PALETTE))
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
            v['Time']=v.logged_at.map(caption_time);chart(px.line(v,x='Time',y=['score','threshold'],title='Observed drift score vs threshold',markers=True,color_discrete_sequence=PALETTE))
        display_table(x.head(200));st.subheader('Retraining actions');display_table(f.loc[f.drift_type.eq('training_request')].head(100))
    st.caption('PSI measures data shift; model-error comparisons use matured +24-hour forecasts. Cross-source proxy errors and insufficient labels are limitations, not evidence of no drift.')

elif page=='Failures':
    for name,label in [('agent_failure_log','Agent failures'),('ingestion_failure_log','Ingestion failures'),('agent_call_log','LLM call failures')]:
        st.subheader(label);unavailable(name);f=table(name)
        if name=='agent_call_log' and not f.empty:f=f.loc[~f.status.eq('ok')]
        display_table(f.head(200))
    st.caption('Only recent published failures are shown. A cloud outage can prevent writes; inspect GitHub Actions run logs separately. Raw error strings, prompt text and responses remain private.')

st.divider()
html_block('<div class="aw-footer"><div><strong>AgentWeather</strong> · Educational prototype<br>Sources: OpenWeather, AQICN/WAQI (NED Main Campus), <a href="https://open-meteo.com/" target="_blank" rel="noopener noreferrer">Open-Meteo</a>, ERA5 (ECMWF/Copernicus) and CAMS. Modeled source data cleaned and projected under <a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noopener noreferrer">CC BY 4.0</a>. Forecasts use modeled context; public display excludes raw station archives. Follow official advisories for decisions.</div><div>WEATHER INTELLIGENCE · 24H</div></div>')
