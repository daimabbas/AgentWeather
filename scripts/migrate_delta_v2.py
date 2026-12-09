"""Resume a verified V1 -> Delta V2 migration. Never delete V1 or overwrite conflicting V2 rows."""
import os
import argparse
from agentweather.data.store import (FeatureStore, SPECS, normalize, quiet_sdk,
                                     StoreError, safe_error, check_readback)

REQUIRED = ('weather_raw', 'air_quality_raw', 'weather_features', 'weather_targets', 'model_evaluation')
ORDER = REQUIRED + tuple(n for n in SPECS if n not in REQUIRED)


def diagnostic(exc):
    """Public workflow safe diagnostics: only predefined categories and code locations."""
    import traceback
    categories = {
        'schema': 'schema/type mismatch', 'not found': 'resource not found',
        'does not exist': 'resource not found', 'permission': 'permission problem',
        'unauthorized': 'authentication/authorization', 'forbidden': 'authorization',
        'timed out': 'timeout', 'timeout': 'timeout', 'column_stats': 'Hudi column statistics',
        'out of bounds': 'index error', 'duplicate': 'duplicate IDs',
        'null': 'null handling', 'arrow': 'Arrow conversion',
        'parquet': 'Parquet/storage', 'conflict': 'write conflict',
        'delta library': 'Delta dependency', 'memory': 'memory/resource problem',
        'connection': 'connection problem', 'not supported': 'unsupported operation',
    }
    found = set(); frames = []; seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc)); message = str(exc).lower()
        found.update(label for key, label in categories.items() if key in message)
        frames.extend(f'{os.path.basename(f.filename)}:{f.lineno}:{f.name}'
                      for f in traceback.extract_tb(exc.__traceback__)[-3:])
        exc = exc.__cause__ or exc.__context__
    return ('; category=' + ', '.join(sorted(found)) if found else '') + ('; trace=' + ' > '.join(frames[-6:]) if frames else '')


def cloud_frame(name, data):
    if data.empty:
        return normalize(name, data.iloc[:0, :0])
    absent = set(SPECS[name].schema) - set(data.columns)
    if absent:
        raise StoreError(f'{name}: missing columns: ' + ', '.join(sorted(absent)))
    return normalize(name, data[list(SPECS[name].schema)], from_cloud=True)


def copy_one(name, source, target, inventory, batch_size):
    old = cloud_frame(name, source.read(name))
    print(f'[SOURCE] {name}: {len(old):,} V1 rows', flush=True)
    if old.empty and name in REQUIRED:
        raise StoreError(f'{name}: required V1 has no rows.')
    existing = None
    if (name, 2) in inventory:
        target.group(name)  # strict version/format/key/schema validation
        existing = cloud_frame(name, target.read(name))
        print(f'[DESTINATION] {name}: {len(existing):,} existing V2 rows', flush=True)
        if not existing.empty:
            if not existing.record_id.isin(old.record_id).all():
                raise StoreError(f'{name}: V2 contains IDs absent from V1; refusing migration.')
            # Check prior probe/partial copy. Never overwrite differing V2 values.
            overlap = old.loc[old.record_id.isin(existing.record_id)]
            check_readback(name, overlap, existing)
    if old.empty:
        print(f'[DEFER] {name}: V1 empty; create/populate V2 on first real write.', flush=True)
        return None
    remaining = old if existing is None or existing.empty else old.loc[~old.record_id.isin(existing.record_id)]
    print(f'[RESUME] {name}: {len(old)-len(remaining):,} verified already; {len(remaining):,} to copy', flush=True)
    if not remaining.empty:
        fg = target.group(name)
        for start in range(0, len(remaining), batch_size):
            batch = remaining.iloc[start:start+batch_size].copy().reset_index(drop=True)
            print(f'[BATCH] {name}: {start+1:,}-{start+len(batch):,}/{len(remaining):,}', flush=True)
            try:
                with quiet_sdk():
                    fg.insert(batch, overwrite=False, operation='upsert', wait=True)
            except Exception as exc:
                raise StoreError(f'{name} V2 batch write failed: {safe_error(exc)}{diagnostic(exc)}') from None
    actual = target.read(name)
    verified = check_readback(name, old, actual)
    if verified['uploaded_rows_verified'] != len(old) or verified['cloud_rows'] != len(old):
        raise StoreError(f'{name}: V2 row count mismatch.')
    print(f'[VERIFIED] {name}: {len(old):,} V1 rows matched in V2.', flush=True)
    return len(old)


def migrate(source, target, *, allow_unreadable_optional=False, batch_size=10000):
    if not 1 <= batch_size <= 50000:
        raise StoreError('Batch size must be 1–50000.')
    with quiet_sdk():
        inventory = {(g.name, int(g.version)) for g in source.fs.get_feature_groups()}
    missing = [n for n in REQUIRED if (n, 1) not in inventory]
    if missing:
        raise StoreError('Missing required V1 groups: ' + ', '.join(missing))
    result = {}; skipped = []
    for name in ORDER:
        if (name,1) not in inventory:
            print(f'[DEFER] {name}: no V1 group; create V2 on first real write.', flush=True)
            continue
        print(f'[COPY] {name}: reading V1...', flush=True)
        # Only a source read error on an optional legacy group may be deferred,
        # and only by explicit opt-in. Never skip destination conflicts or write failures.
        try:
            old = source.read(name)
        except Exception as exc:
            if name not in REQUIRED and allow_unreadable_optional and (name,2) not in inventory:
                skipped.append(name)
                print(f'[WARN] {name}: V1 unreadable; preserved without copying ({safe_error(exc)}{diagnostic(exc)}).', flush=True)
                continue
            raise StoreError(f'{name} V1 read failed: {safe_error(exc)}{diagnostic(exc)}; no production cutover.') from None
        # Avoid reading the source twice. Copy from this read-only snapshot.
        class Snapshot:
            def read(self, _): return old
        try:
            count = copy_one(name, Snapshot(), target, inventory, batch_size)
        except Exception as exc:
            raise StoreError(f'{name} migration failed: {safe_error(exc)}{diagnostic(exc)}; no production cutover.') from None
        if count is not None: result[name] = count
    print('Verified groups:', len(result), '| Rows:', sum(result.values()), flush=True)
    if skipped:
        print('[WARN] Legacy V1 optional logs retained without copying: ' + ', '.join(skipped), flush=True)
    print('PASS: Delta V2 migration verified. V1 and Model Registry unchanged.', flush=True)
    return result, skipped


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--allow-unreadable-optional', action='store_true')
    p.add_argument('--batch-size', type=int, default=10000)
    args = p.parse_args()
    try:
        if os.getenv('AGENTWEATHER_AUTOMATION_ENABLED','0') == '1':
            raise StoreError('Disable automation before migration.')
        if os.getenv('AGENTWEATHER_STORAGE_VERSION','1') != '1':
            raise StoreError('V2 already selected; refusing to copy older V1 over active V2.')
        import deltalake
        source = FeatureStore.connect(version=1)
        target = FeatureStore(source.fs, feature_factory=source.feature_factory, version=2)
        migrate(source, target, allow_unreadable_optional=args.allow_unreadable_optional,
                batch_size=args.batch_size)
        return 0
    except Exception as exc:
        print('[FAIL] ' + safe_error(exc) + diagnostic(exc), flush=True)
        return 1

if __name__ == '__main__':
    raise SystemExit(main())
