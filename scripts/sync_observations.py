"""Publish live provider readings for drift monitoring without reuploading the archive."""
from pathlib import Path
from agentweather.config import PROJECT_ROOT,location
from agentweather.data.store import FeatureStore,prepare_raw,prepare_failures,read_csv,safe_error


def main():
    try:
        city,*_=location();raw=Path(PROJECT_ROOT)/'data'/'raw';store=FeatureStore.connect()
        for name,file in [('weather_raw','weather_raw.csv'),('air_quality_raw','air_quality_raw.csv')]:
            frame=prepare_raw(name,[read_csv(raw/file,optional=True)],city=city)
            if frame.empty:print(f'[WARN] {name}: no local readings');continue
            # Step 11 already created core groups. Preserve first capture even
            # across fresh runners; never overwrite an earlier live observation.
            existing=store.read(name)
            frame=frame.loc[~frame.record_id.isin(existing.record_id)]
            if not frame.empty:store.write(name,frame,normalized=True)
            print(f'[PASS] {name}: {len(frame)} new records verified',flush=True)
        failures=prepare_failures(raw,city)
        if not failures.empty:store.write('ingestion_failure_log',failures,normalized=True)
        return 0
    except Exception as exc:
        print('[FAIL] '+safe_error(exc));return 1

if __name__=='__main__':raise SystemExit(main())
