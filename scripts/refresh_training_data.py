"""Recover the rolling training archive from Hopsworks, fetching only gaps.

The private, scoped working directory avoids shrinking the user's existing raw
archives or mixing old local observations into the 180-day training refresh.
"""
from pathlib import Path
from types import SimpleNamespace
import os
from tempfile import TemporaryDirectory
import pandas as pd
from agentweather.config import PROJECT_ROOT, location, required
from agentweather.collectors.aqicn import station_feed
from agentweather.data.cleaning import run_cleaning, atomic_write
from agentweather.data.features import run_features
from agentweather.data.store import FeatureStore, prepare_raw, prepare_features, prepare_failures, read_csv, safe_error, StoreError
from agentweather.data.archive_refresh import ARCHIVES, read_window, seed_records, persist_changes
from scripts.backfill import resolve_dates, run_backfill, upsert_csv, read_rows, record_key
import json


def refresh(store, root, city, lat, lon, tz, station, start, end, *, revision_days=3):
    """Persist even successful partial archive batches; never train incomplete data."""
    station_id = f'location:{lat:.6f},{lon:.6f}'
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='training-refresh-', dir=root) as folder:
        stage = Path(folder)
        raw, processed = stage/'raw', stage/'processed'
        raw.mkdir()
        existing = {}
        for name, (filename, *_) in ARCHIVES.items():
            existing[name] = read_window(store, name, city, station_id, start, end)
            records = seed_records(name, existing[name])
            if records:
                upsert_csv(raw/filename, records)
            print(f'[CACHE] {name}: {len(records):,} verified historical records recovered.', flush=True)
        incomplete = run_backfill(start, end, raw, incremental=True, revision_days=revision_days)
        # Upsert only new or actually revised archive rows, even when another
        # historical API batch failed. These are real source-labelled estimates.
        # Reusing stable keys also makes the next refresh safe after interruption.
        for name, (filename, *_) in ARCHIVES.items():
            desired = prepare_raw(name, [pd.DataFrame(), read_csv(raw/filename, optional=True)], city=city)
            persist_changes(store, name, desired, existing[name], ignore_ingested=True)
        failures = prepare_failures(raw, city)
        if not failures.empty:
            result = store.write('ingestion_failure_log', failures, normalized=True)
            if result.get('uploaded_rows_verified') != len(failures):
                raise StoreError('Historical failure log not fully verified.')
        # Keep existing local diagnostics without leaking raw history to GitHub artifacts.
        for name in ('backfill_coverage.json', 'backfill_failures.jsonl'):
            path = raw/name
            if path.exists():
                destination = root/'raw'/name
                content = path.read_text(encoding='utf-8')
                if name.endswith('.jsonl') and destination.exists():
                    content = destination.read_text(encoding='utf-8').rstrip('\n') + '\n' + content
                atomic_write(destination, lambda f, value=content: f.write(value))
        if incomplete:
            raise StoreError('Historical backfill incomplete; successful source rows retained for next refresh; training stopped.')
        report = run_cleaning(raw, processed, city=city, lat=lat, lon=lon, aqicn_station=station)
        expected = ((end-start).days+1)*24
        if report['historical']['hourly_rows'] != expected or report['historical']['partial_hours']:
            raise StoreError('Expected a complete 180-day historical archive.')
        features = run_features(processed, city=city, timezone_name=tz)
        if features['historical']['fully_populated_feature_rows'] < expected-120:
            raise StoreError('Insufficient complete historical features.')
        manifest = json.loads((processed/'feature_manifest.json').read_text(encoding='utf-8'))
        desired = prepare_features([read_csv(processed/'historical_features.csv'), pd.DataFrame()], manifest, city=city)
        previous = read_window(store, 'weather_features', city, station_id, start, end)
        persist_changes(store, 'weather_features', desired, previous)
        # Retain the prior local processed outputs contract. Raw historical CSVs
        # are merged rather than replaced, so existing local date ranges survive.
        for name, (filename, *_) in ARCHIVES.items():
            destination = root/'raw'/filename
            old = {record_key(row): row for row in read_rows(destination)}
            # A manual local archive may be newer than the cloud snapshot.
            # Preserve those rows and all dates outside the training window.
            rows = [row for row in read_rows(raw/filename)
                    if record_key(row) not in old or pd.Timestamp(row['ingested_at']) >= pd.Timestamp(old[record_key(row)]['ingested_at'])]
            upsert_csv(destination, rows)
        for path in processed.iterdir():
            destination = root/'processed'/path.name
            if path.is_file() and not (path.name.startswith('live_') and destination.exists()):
                atomic_write(destination, lambda f, p=path: f.write(p.read_text(encoding='utf-8')))
        print('[PASS] Historical archive refreshed and verified.', flush=True)


def main():
    try:
        city,lat,lon,tz=location();_,station=station_feed(required('AQICN_STATION_ID'))
        start,end=resolve_dates(SimpleNamespace(start=None,end=None,days=180))
        revision_days=int(os.getenv('AGENTWEATHER_ARCHIVE_REVISION_DAYS','3'))
        if not 0 <= revision_days <= 14:
            raise StoreError('AGENTWEATHER_ARCHIVE_REVISION_DAYS must be 0 to 14.')
        store=FeatureStore.connect()
        refresh(store, Path(PROJECT_ROOT)/'data', city,lat,lon,tz,station,start,end, revision_days=revision_days)
        return 0
    except Exception as exc:
        print('[FAIL] '+safe_error(exc),flush=True);return 1


if __name__=='__main__':raise SystemExit(main())
