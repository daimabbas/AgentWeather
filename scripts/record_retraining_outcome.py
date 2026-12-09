"""Called by Step 18 training workflow with its actual job outcome."""
import argparse
from agentweather.config import location
from agentweather.agents.logging import now_utc
from agentweather.data.store import FeatureStore, stable_id, safe_error


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--request-id',required=True);parser.add_argument('--status',choices=['succeeded','failed','cancelled','skipped'],required=True);parser.add_argument('--run-id',required=True);a=parser.parse_args()
    try:
        city,*_=location();store=FeatureStore.connect();action='training_'+a.status
        store.write_agent_logs('drift_log',[dict(record_id=stable_id('training_outcome',a.request_id,a.run_id,a.status),run_id=a.run_id,city=city,logged_at=now_utc().isoformat(),status=a.status,metric='all',drift_type='training_request',action=action,training_request_id=a.request_id)])
        print('[PASS] Retraining outcome recorded: '+a.status);return 0
    except Exception as exc:
        print('[FAIL] '+safe_error(exc));return 1

if __name__=='__main__':raise SystemExit(main())
