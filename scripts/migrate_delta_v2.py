"""One-time migration of committed V1 rows into Delta V2, without deleting V1.
No model registration, forecast generation, or automatic production cutover.
"""
import os
import argparse
from agentweather.data.store import FeatureStore, SPECS, normalize, quiet_sdk, StoreError, safe_error

# Core history and training evidence must never be silently skipped.
REQUIRED = ('weather_raw','air_quality_raw','weather_features','weather_targets','model_evaluation')
ORDER = REQUIRED + tuple(n for n in SPECS if n not in REQUIRED)


def migrate(source, target, *, allow_unreadable_optional=False):
    with quiet_sdk():
        inventory = {(g.name,int(g.version)) for g in source.fs.get_feature_groups()}
    missing = [n for n in REQUIRED if (n,1) not in inventory]
    if missing:
        raise StoreError('Missing required V1 groups: '+', '.join(missing))
    result={}; skipped=[]
    for name in ORDER:
        if (name,1) not in inventory:
            print(f'[DEFER] {name}: no V1 group; create V2 on first real write.',flush=True)
            continue
        print(f'[COPY] {name}: reading V1...',flush=True)
        try:
            old=source.read(name)
        except Exception as exc:
            if name not in REQUIRED and allow_unreadable_optional and (name,2) not in inventory:
                skipped.append(name)
                print(f'[WARN] {name}: V1 unreadable; preserved, not copied ({safe_error(exc)}).',flush=True)
                continue
            raise StoreError(f'{name} V1 read failed: {safe_error(exc)}; no production cutover.') from None
        if old.empty:
            if name in REQUIRED:
                raise StoreError(f'{name}: required V1 has no rows.')
            if (name,2) in inventory and not target.read(name).empty:
                raise StoreError(f'{name}: nonempty V2 with empty V1; refusing migration.')
            print(f'[DEFER] {name}: V1 empty; create V2 on first real write.',flush=True)
            continue
        frame=normalize(name,old[list(SPECS[name].schema)],from_cloud=True)
        # V2 may contain the previous two-row probe or a partially completed
        # migration. Do not overwrite records from a newer, active pipeline.
        if (name,2) in inventory:
            target.group(name)  # check format, keys and schema
            existing=target.read(name)
            if not existing.empty and not existing.record_id.isin(frame.record_id).all():
                raise StoreError(f'{name}: V2 contains IDs absent from V1; refusing migration.')
        verified=target.write(name,frame,normalized=True)
        if verified['uploaded_rows_verified']!=len(frame) or verified['cloud_rows']!=len(frame):
            raise StoreError(f'{name}: V2 row count mismatch.')
        result[name]=len(frame)
        print(f'[VERIFIED] {name}: {len(frame):,} V1 rows matched in V2.',flush=True)
    print('Verified groups:',len(result),'| Rows:',sum(result.values()),flush=True)
    if skipped:
        print('[WARN] Unreadable optional V1 groups retained without copying: '+', '.join(skipped),flush=True)
    print('PASS: Delta V2 migration verified. V1 and Model Registry unchanged.',flush=True)
    return result,skipped


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--allow-unreadable-optional',action='store_true')
    args=p.parse_args()
    try:
        if os.getenv('AGENTWEATHER_AUTOMATION_ENABLED','0')=='1':
            raise StoreError('Disable automation before migration.')
        if os.getenv('AGENTWEATHER_STORAGE_VERSION','1')!='1':
            raise StoreError('V2 already selected; refusing to copy older V1 over active V2.')
        import deltalake
        source=FeatureStore.connect(version=1)
        target=FeatureStore(source.fs,feature_factory=source.feature_factory,version=2)
        migrate(source,target,allow_unreadable_optional=args.allow_unreadable_optional)
        return 0
    except Exception as exc:
        print('[FAIL] '+safe_error(exc),flush=True)
        return 1

if __name__=='__main__':raise SystemExit(main())
