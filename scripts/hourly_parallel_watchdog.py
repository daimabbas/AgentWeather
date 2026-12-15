"""Bound the fast Linux worker and its isolated SDK writer children together."""
import os
import signal
import subprocess
import sys
from scripts.cloud_watchdog import mark_status
from agentweather.config import PROJECT_ROOT
from pathlib import Path
import json


def run_bounded_parallel(module, *, seconds=1200):
    if os.name != 'posix':
        print('[FAIL] Parallel Delta writer requires the Linux runner; use GitHub Actions.',flush=True)
        return 1
    env=dict(os.environ,AGENTWEATHER_BOUNDED_WRITES='1',PYTHONUNBUFFERED='1')
    mark_status('running')
    print(f'[INFO] Cloud run capped at {seconds}s; 120s is a performance target, not a success condition.',flush=True)
    with subprocess.Popen([sys.executable,'-u','-m',module,'--cloud-worker'],cwd=PROJECT_ROOT,env=env,start_new_session=True) as p:
        try:
            code=p.wait(timeout=seconds)
        except (subprocess.TimeoutExpired,KeyboardInterrupt) as exc:
            # Do not leave worker processes submitting data after the watchdog.
            try: os.killpg(p.pid,signal.SIGTERM)
            except ProcessLookupError: pass
            try: p.wait(timeout=5)
            except subprocess.TimeoutExpired: pass
            try: os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError: pass
            p.wait()
            mark_status('failed','Parallel cloud run interrupted or deadline exceeded; remote commits may still finish.')
            print('[FAIL] Local worker group stopped. Inspect cloud commits before retrying.',flush=True)
            return 130 if isinstance(exc,KeyboardInterrupt) else 1
        if code:
            try: status=json.loads((Path(PROJECT_ROOT)/'data/processed/forecast_status.json').read_text())
            except (OSError,ValueError): status={}
            if not isinstance(status,dict) or status.get('forecast_status')!='failed' or not status.get('error'):
                mark_status('failed',f'Worker exit code {code}; review last printed cloud stage.')
        return code
