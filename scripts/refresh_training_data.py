"""Download a fresh archive on an ephemeral CI runner; update private cloud features."""
from pathlib import Path
from types import SimpleNamespace
from agentweather.config import PROJECT_ROOT,location,required
from agentweather.collectors.aqicn import station_feed
from agentweather.data.cleaning import run_cleaning
from agentweather.data.features import run_features
from agentweather.data.store import FeatureStore,prepare_local,prepare_failures,safe_error,StoreError
from scripts.backfill import resolve_dates,run_backfill


def main():
    try:
        root=Path(PROJECT_ROOT);raw=root/'data'/'raw';processed=root/'data'/'processed'
        city,lat,lon,tz=location();_,station=station_feed(required('AQICN_STATION_ID'))
        start,end=resolve_dates(SimpleNamespace(start=None,end=None,days=180))
        if run_backfill(start,end,raw):
            failures=prepare_failures(raw,city)
            if not failures.empty:FeatureStore.connect().write('ingestion_failure_log',failures,normalized=True)
            raise StoreError('Historical backfill incomplete; training stopped.')
        report=run_cleaning(raw,processed,city=city,lat=lat,lon=lon,aqicn_station=station)
        if report['historical']['hourly_rows']!=4320 or report['historical']['partial_hours']:
            raise StoreError('Expected a complete 180-day historical archive.')
        features=run_features(processed,city=city,timezone_name=tz)
        if features['historical']['fully_populated_feature_rows']<4200:
            raise StoreError('Insufficient complete historical features.')
        # Training refresh is run on fresh GitHub runner, not the user's local
        # directory. Never require a live observation in a training-only job.
        tables=prepare_local(root,city=city);store=FeatureStore.connect()
        for name,frame in tables.items():
            print(f'Uploading {name}: {len(frame)} records...',flush=True)
            store.write(name,frame,normalized=True)
        print('[PASS] Historical archive refreshed and verified.',flush=True)
        return 0
    except Exception as exc:
        print('[FAIL] '+safe_error(exc),flush=True);return 1


if __name__=='__main__':raise SystemExit(main())
