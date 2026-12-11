"""Four nodes in one LangGraph, including operational drift monitoring."""
import os
from typing import TypedDict
from agentweather.agents.logging import AgentLog,now_utc
from agentweather.agents.ledger import checkpoint
from agentweather.agents.forecast import forecast_node
from agentweather.agents.alert import alert_node
from agentweather.agents.report import report_node


class GraphState(TypedDict):
    payload: dict


def pending_drift(state, *, store, clock=now_utc):
    AgentLog(store,state,'Drift Agent',clock).decision('drift_deferred','Step 17 will implement data and model drift; no drift assessment performed.',status='pending')
    return {'drift_status':'pending_step17'}


def build_graph(*, store, registry, city, lat, lon, timezone_name, rules, clock=now_utc,
                forecast=forecast_node, report=report_node, drift=None):
    if drift is None:
        from agentweather.agents.drift import drift_node
        drift=lambda s, *, store, clock: drift_node(s,store=store,registry=registry,clock=clock)
    from langgraph.graph import StateGraph, START, END
    def wrap(name, function):
        def node(graph_state):
            state=dict(graph_state['payload'])
            try:
                print(f'[AGENT] {name}: starting...',flush=True)
                update=function(state)
                state.update(update)
                state['graph_status']=('degraded' if state.get('drift_status')=='failed' else 'complete') if name=='drift' else 'running'
                print(f'[CHECKPOINT] {name}: staging state...' if getattr(store,'buffered_checkpoints',False) else f'[CHECKPOINT] {name}: saving verified state...',flush=True)
                checkpoint(store,state,name,clock)
                print(f'[AGENT] {name}: checkpoint staged; cloud verification pending.' if getattr(store,'buffered_checkpoints',False) else f'[AGENT] {name}: checkpoint verified.',flush=True)
                return {'payload':state}
            except Exception:
                # A failed run cannot mark earlier predictions as fresh.
                state['graph_status']='failed';state['failed_node']=name
                if os.getenv('AGENTWEATHER_BOUNDED_WRITES') != '1':
                    try:checkpoint(store,state,name+'_failed',clock)
                    except Exception:pass
                raise
        return node
    graph=StateGraph(GraphState)
    graph.add_node('forecast',wrap('forecast',lambda s:forecast(s,store=store,registry=registry,city=city,lat=lat,lon=lon,timezone_name=timezone_name,clock=clock)))
    graph.add_node('alert',wrap('alert',lambda s:alert_node(s,store=store,rules=rules,clock=clock)))
    graph.add_node('report',wrap('report',lambda s:report(s,store=store,timezone_name=timezone_name,clock=clock)))
    graph.add_node('drift',wrap('drift',lambda s:drift(s,store=store,clock=clock)))
    graph.add_edge(START,'forecast');graph.add_edge('forecast','alert');graph.add_edge('alert','report');graph.add_edge('report','drift');graph.add_edge('drift',END)
    return graph.compile()
