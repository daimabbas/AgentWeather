"""Daily/new-alert news report. LLM selects verified headline and fact ordering.
No uncontrolled free text can introduce new weather facts or advice.
"""
import json
import time
from zoneinfo import ZoneInfo
import requests
from agentweather.agents.alert import forecast_table
from agentweather.agents.logging import AgentLog, now_utc
from agentweather.data.store import StoreError, stable_id, safe_error
from agentweather.config import setting


def report_facts(state, timezone_name):
    t=forecast_table(state)
    local=t.index.tz_convert(ZoneInfo(timezone_name)); start=local[0].strftime('%d %b %Y %H:%M');end=local[-1].strftime('%d %b %Y %H:%M')
    city=state['city']; a=state['alerts']
    facts=[f'The experimental 24-hour outlook for {city} covers {start} to {end} local time.',
           f'Temperatures are forecast to range from {t.temperature_c.min():.1f} to {t.temperature_c.max():.1f} °C, with humidity from {t.humidity_pct.min():.0f}% to {t.humidity_pct.max():.0f}%.',
           f'Total predicted precipitation is {t.precipitation_mm.sum():.1f} mm; the highest hourly rain probability is {100*t.rain_probability.max():.0f}%.',
           f'Modeled US AQI is forecast between {t.aqi.min():.0f} and {t.aqi.max():.0f}, while the maximum UV Index is {t.uv_index.max():.1f}.',
           f'Wind speeds are forecast between {t.wind_speed_ms.min():.1f} and {t.wind_speed_ms.max():.1f} m/s; direction at peak wind is {t.loc[t.wind_speed_ms.idxmax(),"wind_direction_deg"]:.0f}°.',
           f'The project rules identify {len(a)} active hazard advisories. '+('Affected conditions: '+', '.join(x['rule_id'].replace('_',' ') for x in a)+'.' if a else 'No configured hazard threshold is crossed.'),
           'These are experimental model estimates with unverified source-shift accuracy, not official weather warnings. Check official local updates.']
    headlines=[f'{city}: 24-hour weather and air-quality outlook',f'{city} weather outlook: forecasts and hazard checks']
    if a:headlines.append(f'{city} outlook flags potential weather or air-quality hazards')
    return facts,headlines


def groq_request(model, prompt):
    key=setting('GROQ_API_KEY')
    if not key:raise StoreError('GROQ_API_KEY missing.')
    response=requests.post('https://api.groq.com/openai/v1/chat/completions',headers={'Authorization':'Bearer '+key},json={'model':model,'messages':[{'role':'system','content':'You are a weather news editor. Return JSON only. Never invent facts.'},{'role':'user','content':prompt}],'response_format':{'type':'json_object'},'max_completion_tokens':500},timeout=(10,35),allow_redirects=False)
    response.raise_for_status()
    return response.json()['choices'][0]['message']['content']


def select_report(content,facts,headlines):
    obj=json.loads(content)
    if not isinstance(obj,dict) or set(obj)!={'headline_index','paragraph_order'}:raise StoreError('Invalid LLM report layout.')
    i=obj['headline_index']; order=obj['paragraph_order']
    if type(i) is not int or not 0<=i<len(headlines) or not isinstance(order,list) or any(type(x) is not int for x in order) or sorted(order)!=list(range(1,len(facts)-1)):
        raise StoreError('LLM layout did not preserve all verified facts.')
    return headlines[i]+'\n\n'+'\n\n'.join([facts[0],*[facts[j] for j in order],facts[-1]])


def report_node(state, *, store, timezone_name, clock=now_utc, request=groq_request):
    log=AgentLog(store,state,'Weather Report Agent',clock)
    today=clock().tz_convert(ZoneInfo(timezone_name)).date().isoformat()
    pending=set(state.get('pending_report_alerts',state.get('new_alert_fingerprints',[])));needs_report=bool(pending) or today!=state.get('last_report_date') or not state.get('report_id')
    if not needs_report:
        log.decision('report_skipped','Daily report already written; no new hazard.',status='skipped',output=state.get('report_id',''))
        return {'report_status':'skipped'}
    facts,headlines=report_facts(state,timezone_name)
    prompt=json.dumps({'task':'Select the best headline_index (zero-based) and reorder ALL middle paragraph indices (1 through 5) for a news report. Return JSON with ONLY headline_index and paragraph_order. Do not add text or facts.','headlines':headlines,'verified_paragraphs':facts},ensure_ascii=False)
    model=setting('GROQ_MODEL'); content=''; method='template'; status='fallback'; error=''; call_id=stable_id('llm',state['run_id'],'weather_report');started=clock();timer=time.perf_counter();failed=None
    fallback=select_report(json.dumps({'headline_index':0,'paragraph_order':list(range(1,len(facts)-1))}),facts,headlines)
    if model and setting('GROQ_API_KEY'):
        try:
            content=request(model,prompt);text=select_report(content,facts,headlines);method='groq_layout';status='ok'
        except Exception as exc:
            failed=exc;error=safe_error(exc);text=fallback
        log.call(call_id=call_id,model=model,prompt=prompt,response=content,started=started,latency=(time.perf_counter()-timer)*1000,status='ok' if failed is None else 'failed',error=error,fallback='template' if failed else 'none')
        if failed:log.failure(failed,call_id=call_id,fallback='template',outcome='fallback_available')
    else:
        text=fallback;log.failure(StoreError('Groq settings missing; no API call attempted.'),fallback='template',outcome='fallback_available')
    report_id=stable_id('report',state['city'],state['run_id'])
    store.write_agent_logs('weather_reports',[dict(record_id=report_id,run_id=state['run_id'],city=state['city'],status=status,logged_at=clock().isoformat(),report_date=today,report_text=text,method=method,forecast_run_id=state['forecast_run_id'])])
    log.decision('report_saved','News-style report saved; verified facts retained.',status=status,output=report_id)
    return {'report_id':report_id,'last_report_date':today,'report_text':text,'report_method':method,'report_status':status,'report_forecast_run_id':state['forecast_run_id'],'pending_report_alerts':[]}
