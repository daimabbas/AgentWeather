"""Bound CLI cloud runs; never interpret a killed process as a successful forecast."""
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone
from agentweather.config import PROJECT_ROOT
from agentweather.data.cleaning import atomic_write


def mark_status(status, error=""):
    path=Path(PROJECT_ROOT)/"data"/"processed"/"forecast_status.json"
    atomic_write(path,lambda f:json.dump({"forecast_status":status,"error":error,"attempted_at":datetime.now(timezone.utc).isoformat()},f,indent=2))


def run_bounded(module, *, seconds=480):
    env=dict(os.environ,AGENTWEATHER_BOUNDED_WRITES="1",PYTHONUNBUFFERED="1")
    mark_status("running")
    print(f"[INFO] Cloud run capped at {seconds}s. Unverified cloud writes are not success.",flush=True)
    try:
        result=subprocess.run([sys.executable,"-u","-m",module,"--cloud-worker"],cwd=PROJECT_ROOT,env=env,timeout=seconds)
        if result.returncode:
            mark_status("failed","Worker failed; review the last printed cloud stage.")
        return result.returncode
    except subprocess.TimeoutExpired:
        mark_status("failed","Cloud run deadline exceeded; remote job may still be running.")
        print("[FAIL] Deadline exceeded. Inspect the Hopsworks job for the last printed table; do not immediately resubmit.",flush=True)
        return 1
    except KeyboardInterrupt:
        mark_status("failed","Cloud run interrupted; remote job may still be running.")
        print("[FAIL] Interrupted. Inspect Hopsworks Jobs before retrying.",flush=True)
        return 130
