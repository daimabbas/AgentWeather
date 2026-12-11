"""Versioned model bundles and active champion manifest in Hopsworks."""
import os
import json
from pathlib import Path
from agentweather.data.store import FeatureStore,StoreError,quiet_sdk

PREFIX='agentweather_'
ACTIVE=PREFIX+'champions'

def connect_registry():
    # All Trino clients use the same private SDK CA setup, including training
    # and snapshot publication, rather than only the fast hourly runner.
    store=FeatureStore.connect()
    with quiet_sdk():
        return store,store._project.get_model_registry()

def versions(registry,name):
    with quiet_sdk():
        try:return list(registry.get_models(name))
        except Exception as e:
            if getattr(getattr(e,'response',None),'status_code',None)==404:return []
            raise

def download_model(registry,name,version):
    with quiet_sdk():
        model=registry.get_model(name,version=int(version))
        if model is None:raise StoreError(f'Registered model unavailable: {name} v{version}.')
        path=Path(model.download())
    if not path.is_dir():raise StoreError('Registry returned an invalid model directory.')
    return path

def latest_champions(registry):
    candidates=versions(registry,ACTIVE)
    if not candidates:return None
    current=max(candidates,key=lambda m:int(m.version))
    with quiet_sdk():p=Path(current.download())
    obj=json.loads((p/'champion_manifest.json').read_text(encoding='utf-8'))
    return obj

def register(registry,name,path,run_id,metrics=None):
    """Reuse an already published run on retry; never overwrite an existing version."""
    desc=f'AgentWeather run {run_id}'
    existing=[m for m in versions(registry,name) if getattr(m,'description',None)==desc]
    if existing:return int(max(existing,key=lambda m:int(m.version)).version)
    with quiet_sdk():
        model=registry.python.create_model(name=name,description=desc,metrics=metrics or {})
        model.save(str(path))
        return int(model.version)
