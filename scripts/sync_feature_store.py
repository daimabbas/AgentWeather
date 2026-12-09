"""Upload Steps 7--10 data to Hopsworks, or independently verify cloud rows."""
import argparse
import json
from pathlib import Path
from datetime import datetime, timezone

from agentweather.config import PROJECT_ROOT, ConfigError, location
from agentweather.data.cleaning import atomic_write
from agentweather.data.store import (CORE_GROUPS, FUTURE_GROUPS, SPECS, HISTORICAL,
    LIVE, FeatureStore, StoreError, prepare_local, safe_error)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--dry-run',action='store_true',help='Validate files and schemas locally; no cloud connection.')
    action.add_argument('--verify-only',action='store_true',help='Read cloud groups and compare with local data; no writes.')
    action.add_argument('--initialize-future',action='store_true',help='Register empty target and agent/log schemas, without fake records.')
    parser.add_argument('--group',choices=(*CORE_GROUPS,'ingestion_failure_log'),help='Limit upload or verification to one data group.')
    args = parser.parse_args(argv)
    if args.initialize_future and args.group:
        parser.error('--group cannot be combined with --initialize-future')
    try:
        city,_,_,_ = location()
        print(f'AgentWeather - Hopsworks Feature Store for {city}',flush=True)
        if args.initialize_future:
            store = FeatureStore.connect()
            failures = 0
            for name in FUTURE_GROUPS:
                print(f'Registering schema: {name}...',flush=True)
                try:
                    store.initialize_future(name)
                    print(f'[PASS] {name}: metadata registered; no dummy records.',flush=True)
                except Exception as exc:
                    failures+=1
                    print(f'[FAIL] {name}: {safe_error(exc)}',flush=True)
            print(f'Future groups registered: {len(FUTURE_GROUPS)-failures}/{len(FUTURE_GROUPS)}')
            if failures:
                print('The existing data groups are unaffected. Future groups can be created on their first real insert; check project limits/permissions.')
            return int(bool(failures))
        tables = prepare_local(PROJECT_ROOT,city=city)
        if args.group:
            if args.group not in tables:
                raise StoreError('No local records for that group.')
            tables = {args.group:tables[args.group]}
        print('\nPrepared local records (no fabricated rows):',flush=True)
        for name,frame in tables.items():
            print(f'  {name}: {len(frame)} rows, {len(frame.columns)} columns',flush=True)
            field = 'dataset' if name=='weather_features' else 'source'
            if field in frame:
                for label,count in frame[field].value_counts().items():
                    print(f'    {label}: {count}',flush=True)
        if args.dry_run:
            print('\n[PASS] Local schema validation. No cloud calls or writes made.')
            return 0
        print('\nConnecting to Hopsworks using private configuration...',flush=True)
        store=FeatureStore.connect()
        report={'city':city,'version':1,'created_at':datetime.now(timezone.utc).isoformat(),
                'mode':'verify_only' if args.verify_only else 'upload_and_verify', 'groups':{},'status':'incomplete'}
        for name,frame in tables.items():
            print(f'\n{"Reading" if args.verify_only else "Uploading and reading back"} {name}...',flush=True)
            try:
                result=store.verify(name,frame) if args.verify_only else store.write(name,frame,normalized=True)
                report['groups'][name]={'status':'verified',**result}
                print(f'[PASS] {name}: {result["uploaded_rows_verified"]} local rows verified; cloud total={result["cloud_rows"]}.',flush=True)
            except Exception as exc:
                report['groups'][name]={'status':'failed','error':safe_error(exc)}
                print(f'[FAIL] {name}: {safe_error(exc)}',flush=True)
        passed=sum(x['status']=='verified' for x in report['groups'].values())
        report['status']='complete' if passed==len(tables) else 'incomplete'
        if 'weather_features' in tables:
            data=tables['weather_features']
            report['historical_feature_rows']=int(data.dataset.eq(HISTORICAL).sum())
            report['live_feature_rows']=int(data.dataset.eq(LIVE).sum())
            report['complete_historical_features']=int((data.dataset.eq(HISTORICAL)&data.complete_feature_vector).sum())
            report['complete_live_features']=int((data.dataset.eq(LIVE)&data.complete_feature_vector).sum())
        report['future_groups']=list(FUTURE_GROUPS)
        report['note']='Future targets/agent records are not generated in Step 11. Incomplete live vectors do not imply forecast readiness.'
        path=Path(PROJECT_ROOT)/'data'/'processed'/'feature_store_sync_report.json'
        atomic_write(path,lambda f:json.dump(report,f,indent=2,allow_nan=False))
        print(f'\nGroups verified: {passed}/{len(tables)}')
        print('Saved: data/processed/feature_store_sync_report.json')
        if report['status']=='complete':
            print('Feature Store data upload/readback verified.' if not args.verify_only else 'Independent cloud readback verified.')
            print('Targets and forecasts will be generated in later steps.')
            return 0
        print('Some groups are not verified. Fix the reported issue and retry; upsert preserves stable IDs.')
        return 1
    except ConfigError:
        print('[FAIL] Missing or invalid configuration. Check .env; never share keys.')
        return 1
    except Exception as exc:
        print(f'[FAIL] {safe_error(exc)}')
        return 1

if __name__=='__main__':
    raise SystemExit(main())
