"""Manual Linux-only test; never changes V1 or switches pipeline versions."""
from agentweather.data.store import (
    FeatureStore, SPECS, normalize, check_readback, quiet_sdk, safe_error, redact,
)
import importlib.metadata as metadata
import re


def main():
    stage = 'dependency check'
    try:
        import deltalake
        print('Delta package:', metadata.version('hops-deltalake'), flush=True)
        stage = 'read existing V1'
        print('[1/4] Reading V1 (read-only)...', flush=True)
        store = FeatureStore.connect(version=1)
        name = 'weather_raw'
        old = store.read(name)
        if len(old) < 2:
            raise RuntimeError('V1 must have at least two existing rows')
        rows = normalize(name, old[list(SPECS[name].schema)].head(2), from_cloud=True)
        stage = 'configure V2'
        print('[2/4] Configuring Delta V2...', flush=True)
        with quiet_sdk():
            fg = store.fs.get_or_create_feature_group(
                name=name, version=2, primary_key=['record_id'],
                event_time=SPECS[name].event_time, time_travel_format='DELTA',
                online_enabled=False, stream=False, statistics_config=False,
                features=store._definitions(name),
            )
        if fg.version != 2 or fg.time_travel_format != 'DELTA' or fg.stream:
            raise RuntimeError('V2 configuration differs; refusing to insert')
        if fg.id is not None:
            if set(f.name for f in fg.features) != set(SPECS[name].schema):
                raise RuntimeError('Existing V2 schema differs; refusing to insert')
            if list(fg.primary_key) != ['record_id']:
                raise RuntimeError('Existing V2 primary key differs; refusing to insert')
        for i in (1, 2):
            stage = f'V2 upsert and readback {i}'
            print(f'[{i+2}/4] Delta V2 upsert and readback {i}/2...', flush=True)
            with quiet_sdk():
                fg.insert(rows, overwrite=False, operation='upsert', wait=True)
                actual = fg.read(dataframe_type='pandas')
            result = check_readback(name, rows, actual)
            print('Verified rows:', result['uploaded_rows_verified'], flush=True)
        print('PASS: Delta V2 initial write and repeated upsert verified. V1 unchanged.', flush=True)
        return 0
    except Exception as exc:
        print('FAIL at', stage, ':', safe_error(exc), flush=True)
        message = redact(str(exc)).lower()
        for pattern, reason in (
            ('delta library is not installed', 'Delta library missing'),
            ('not supported', 'Operation not supported'),
            ('permission denied', 'Permission denied'),
            ('not authorized', 'Authorization denied'),
            ('403', 'Possible HTTP 403'),
            ('401', 'Possible HTTP 401'),
            ('no module named', 'Module missing'),
            ('schema', 'Schema-related error'),
            ('timed out', 'Operation timed out'),
        ):
            if pattern in message:
                print('Diagnostic category:', reason, flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
