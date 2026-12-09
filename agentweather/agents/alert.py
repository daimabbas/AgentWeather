"""Deterministic alerts; evaluate every rule, not LLM-generated hazards."""
from pathlib import Path
import math
import pandas as pd
import yaml
from agentweather.data.store import StoreError, stable_id
from agentweather.agents.logging import AgentLog, now_utc
from agentweather.models.baseline import OUTPUTS

ADVICE={
'air_quality':('Reduce prolonged strenuous outdoor activity when air is poor.','Check local air-quality advice; reduce outdoor exertion if sensitive.','Plan lower-exposure work and breaks; follow workplace controls.'),
 'temperature_heat':('Seek shade and drink water regularly.','Avoid prolonged heat exposure and check local heat guidance.','Use shade, rest and hydration breaks under the workplace heat plan.'),
 'temperature_cold':('Wear suitable warm layers.','Keep warm and avoid prolonged exposure.','Use appropriate clothing and warm breaks.'),
 'precipitation':('Check official rain updates; avoid flooded roads.','Consider postponing unnecessary travel during heavy rain.','Review site drainage and suspend unsafe outdoor work.'),
 'rain_probability':('Carry rain protection and check updates.','Plan travel around possible rain.','Prepare wet-weather equipment and contingency plans.'),
 'humidity_high':('Limit strenuous activity in hot, humid conditions.','Seek a cooler environment if heat-sensitive.','Monitor heat stress and apply the workplace heat plan.'),
 'humidity_low':('Stay hydrated and monitor dry-air discomfort.','Limit exposure if dry air aggravates symptoms.','Ensure hydration and appropriate dust controls.'),
 'uv':('Use shade, protective clothing and sunscreen.','Limit midday sun exposure.','Use shade breaks, protective clothing and sunscreen.'),
 'wind':('Secure loose objects and check official wind updates.','Avoid exposed areas in strong winds.','Follow site wind limits for lifting and work at height.')}
SEVERITY={'advisory':1,'warning':2,'high':3}


def load_rules(path):
    obj=yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    rules=obj.get('rules',[]) if isinstance(obj,dict) else []
    ids=set()
    for r in rules:
        if r['id'] in ids or r['metric'] not in OUTPUTS or r['op'] not in ('ge','le') or r['severity'] not in SEVERITY or r['group'] not in ADVICE or not math.isfinite(float(r['threshold'])):
            raise StoreError('Invalid or duplicate alert rule.')
        ids.add(r['id'])
    if not rules or set(OUTPUTS)-{'wind_direction_deg'}-set(r['metric'] for r in rules):
        raise StoreError('Alert configuration must cover all hazard metrics.')
    return rules


def forecast_table(state):
    frame=pd.DataFrame(state.get('forecast_records',[]))
    required={'city','run_id','valid_at','metric','prediction'}
    if not required.issubset(frame.columns) or len(frame)!=192:
        raise StoreError('Alert/report requires a complete 192-value forecast.')
    if not (frame.city.eq(state['city']) & frame.run_id.eq(state['forecast_run_id'])).all():
        raise StoreError('Forecast city/run reference mismatch.')
    frame['valid_at']=pd.to_datetime(frame.valid_at,utc=True,errors='raise')
    frame['prediction']=pd.to_numeric(frame.prediction,errors='raise')
    table=frame.pivot(index='valid_at',columns='metric',values='prediction').sort_index()
    if len(table)!=24 or set(table.columns)!=set(OUTPUTS) or not all(math.isfinite(x) for x in table.to_numpy().ravel()):
        raise StoreError('Incomplete or invalid forecast values.')
    expected=pd.date_range(start=pd.Timestamp(state['forecast_origin'])+pd.Timedelta(hours=1),periods=24,freq='h')
    if not table.index.equals(expected): raise StoreError('Forecast horizons are not consecutive.')
    return table


def alert_node(state, *, store, rules, clock=now_utc):
    log=AgentLog(store,state,'Alert Agent',clock)
    try:
        t=forecast_table(state); candidates={}; decisions=[]
        for r in rules:
            metric=r['metric']; threshold=float(r['threshold']); values=t[metric]
            hit=values.ge(threshold) if r['op']=='ge' else values.le(threshold)
            if 'min_temperature_c' in r: hit=hit & t.temperature_c.ge(float(r['min_temperature_c']))
            matching=values[hit]; triggered=not matching.empty
            decisions.append((r['id'],f'{int(hit.sum())} of 24 hours meet rule; threshold={threshold}.',triggered))
            if not triggered: continue
            worst=matching.idxmax() if r['op']=='ge' else matching.idxmin()
            # Only the most severe rule per hazard group becomes an alert.
            rank=(SEVERITY[r['severity']], threshold if r['op']=='ge' else -threshold)
            if r['group'] in candidates and rank<=candidates[r['group']][0]: continue
            fingerprint=stable_id('alert_rule',state['city'],r['id'],r['severity'])
            messages=ADVICE[r['group']]; aid=stable_id('alert',state['run_id'],fingerprint)
            source='Experimental model forecast; not an official warning. Demonstration thresholds.'
            if metric=='wind_speed_ms':source+=f' Wind direction at peak: {t.loc[worst,"wind_direction_deg"]:.0f} degrees.'
            row=dict(record_id=aid,alert_id=aid,run_id=state['run_id'],city=state['city'],status='active',
                     logged_at=clock().isoformat(),valid_at=worst.isoformat(),expires_at=(matching.index.max()+pd.Timedelta(hours=1)).isoformat(),
                     metric=metric,severity=r['severity'],rule_id=r['id'],fingerprint=fingerprint,
                     general_public=messages[0],sensitive_groups=messages[1],outdoor_workers=messages[2],source=source,
                     prediction=float(matching.loc[worst]),threshold=threshold)
            candidates[r['group']]=(rank,row)
        alerts=[entry[1] for entry in candidates.values()]
        previous=set(state.get('active_alert_fingerprints',[])); current={a['fingerprint'] for a in alerts}
        new=current-previous
        # Preserve hourly hazard history, but do not send duplicate new-alert notices.
        for a in alerts:a['status']='new' if a['fingerprint'] in new else 'continuing'
        if alerts:store.write_agent_logs('weather_alerts',alerts)
        # Batch rule decisions in a single write to avoid 14 cloud jobs.
        logs=[]
        for rule,reason,triggered in decisions:
            row=log.base('decision','ok');row.update(decision='rule_triggered' if triggered else 'rule_not_triggered',reason=rule+': '+reason,input_reference=state['forecast_run_id'],output_reference='');logs.append(row)
        row=log.base('decision','ok');row.update(decision='alerts_checked',reason=f'{len(alerts)} active; {len(new)} new; {len(previous-current)} resolved.',input_reference=state['forecast_run_id'],output_reference=state['run_id']);logs.append(row)
        store.write_agent_logs('agent_decision_log',logs)
        return {'alerts':alerts,'active_alert_fingerprints':sorted(current),'new_alert_fingerprints':sorted(new),'alert_count':len(alerts),'new_alert_count':len(new),'pending_report_alerts':sorted(new|set(state.get('pending_report_alerts',[]))),'alert_status':'ok'}
    except Exception as exc:
        log.failure(exc);log.decision('alerts_failed','Rule evaluation failed.',status='failed');raise
