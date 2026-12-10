"""Publish live provider readings for drift monitoring without reuploading the archive."""
from pathlib import Path
from agentweather.config import PROJECT_ROOT,location
from agentweather.data.store import FeatureStore,StoreError,prepare_raw,prepare_failures,read_csv,safe_error


def main():
    stage='Hopsworks connection'
    try:
        city,*_=location();raw=Path(PROJECT_ROOT)/'data'/'raw'
        print('[CONNECT] Observation sync: opening Feature Store...',flush=True)
        store=FeatureStore.connect()
        for name,file in [('weather_raw','weather_raw.csv'),('air_quality_raw','air_quality_raw.csv')]:
            stage=f'{name} local preparation'
            frame=prepare_raw(name,[read_csv(raw/file,optional=True)],city=city)
            if frame.empty:print(f'[WARN] {name}: no local readings');continue
            # Step 11 already created core groups. Preserve first capture even
            # across fresh runners; never overwrite an earlier live observation.
            print(f'[READ] {name} V{store.version}: checking {len(frame)} incoming record IDs...',flush=True)
            stage=f'{name} existing-ID lookup'
            existing=store.existing_record_ids(name,frame.record_id)
            frame=frame.loc[~frame.record_id.isin(existing)]
            if not frame.empty:
                stage=f'{name} write/readback'
                result=store.write(name,frame,normalized=True)
                if result.get('uploaded_rows_verified') != len(frame):
                    raise StoreError(f'{name}: submitted rows not fully verified.')
            print(f'[PASS] {name}: {len(frame)} new records verified',flush=True)
        stage='ingestion_failure_log'
        failures=prepare_failures(raw,city)
        if not failures.empty:store.write('ingestion_failure_log',failures,normalized=True)
        return 0
    except Exception as exc:
        print(f'[FAIL] Observation sync / {stage}: {safe_error(exc)}',flush=True);return 1

if __name__=='__main__':raise SystemExit(main())
