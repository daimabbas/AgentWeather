"""Run hourly pipeline and retain ingestion failure logs, even on partial failure."""
import subprocess
import sys
from agentweather.config import PROJECT_ROOT


def run(module):
    print(f'\n=== {module} ===',flush=True)
    return subprocess.run([sys.executable,'-m',module],cwd=PROJECT_ROOT).returncode


def main(execute=run):
    ingestion=execute('scripts.ingest')
    # Ingest may have saved a useful reading or a failure event before exiting 1.
    sync=execute('scripts.sync_observations')
    if sync:
        print('[FAIL] Observation upload failed; no new forecast is marked successful.',flush=True)
        return 1
    if ingestion:
        print('[FAIL] Ingestion incomplete; data/failure logs uploaded. Forecast skipped.',flush=True)
        return 1
    if execute('scripts.run_agents'):
        print('[FAIL] Agent graph incomplete.',flush=True)
        return 1
    print('[PASS] Hourly collection and four-agent graph completed.',flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
