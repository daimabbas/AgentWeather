"""Step 16: schema-compatible operational logs. Never log API keys."""
from uuid import uuid4
import pandas as pd
from agentweather.data.store import stable_id, safe_error, redact


def now_utc():
    return pd.Timestamp.now(tz='UTC').floor('ms')


class AgentLog:
    def __init__(self, store, state, agent, clock=now_utc):
        self.store, self.state, self.agent, self.clock = store, state, agent, clock

    def base(self, kind, status):
        return dict(record_id=stable_id(kind,self.state['run_id'],uuid4().hex),
                    run_id=self.state['run_id'],city=self.state['city'],
                    logged_at=self.clock().isoformat(),status=status,agent_name=self.agent)

    def decision(self, decision, reason, status='ok', output=''):
        row=self.base('decision',status)
        row.update(decision=decision,reason=redact(reason),input_reference=self.state.get('forecast_run_id',''),output_reference=output)
        self.store.write_agent_logs('agent_decision_log',[row])

    def failure(self, exc, call_id='', fallback='none', outcome='failed'):
        row=self.base('failure','failed')
        row.update(call_id=call_id,error_type=type(exc).__name__,error=safe_error(exc),fallback=fallback,outcome=outcome)
        self.store.write_agent_logs('agent_failure_log',[row])

    def call(self, *, call_id, model, prompt, response, started, latency, status, error='', fallback='none'):
        row=self.base('call',status)
        row.update(record_id=call_id,model=model,prompt=redact(prompt),response=redact(response),
                   started_at=started.isoformat(),latency_ms=float(latency),attempt_number=1,error=error,fallback_used=fallback)
        self.store.write_agent_logs('agent_call_log',[row])
