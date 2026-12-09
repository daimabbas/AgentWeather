"""Persist compact graph checkpoints to the existing Hopsworks ledger."""
from agentweather.agents.logging import now_utc


def restore_state(store,city):
    return store.load_latest_state(city) or {}


def checkpoint(store,state,node,clock=now_utc):
    # Forecasts and alerts already live in separate groups; don't duplicate them.
    compact={k:v for k,v in state.items() if k not in ('forecast_records','alerts')}
    compact['last_node']=node
    store.save_state(city=state['city'],run_id=state['run_id'],saved_at=clock().isoformat(),state=compact,checkpoint_id=node)
    return compact
