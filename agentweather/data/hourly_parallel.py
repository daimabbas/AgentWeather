"""Stage the entire hourly graph, then commit independent V2 groups concurrently.

One process owns each SDK connection (the SDK/quiet_sdk have process globals).
No successful forecast checkpoint is persisted before other staged groups verify.
No new table/version or alternate storage system is required.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import json
import os
import time
import pandas as pd
from agentweather.data.hourly_batch import HourlyBatchStore
from agentweather.data.store import (FeatureStore, SPECS, StoreError, normalize,
                                    stable_id, check_readback, safe_error)

MODELED_KIND = 'recent_model_estimate_not_observation'
RAW_GROUPS = ('weather_raw', 'air_quality_raw')
# Observed Dec 22/23 commit timings (rounded seconds). Long groups first to
# shorten the independent-write critical path. Ledger remains strictly last.
# Size alone is not a reliable estimate: one-row reports can cost minutes.
COMMIT_COST_HINT = {
    'weather_raw': 425, 'air_quality_raw': 405, 'agent_decision_log': 355,
    'weather_features': 351, 'drift_log': 291, 'weather_alerts': 232,
    'agent_call_log': 137, 'weather_reports': 134,
}


def commit_order(frames):
    return sorted(frames, key=lambda name: (-COMMIT_COST_HINT.get(name, 180), name))



def raw_content_ids(name, frame):
    """Reuse unchanged model estimates; preserve revisions as separate rows.

    IDs include all normalized data/source fields other than ingestion time.
    The forecast checkpoint retains an ordered list of these IDs and the
    capture timestamp in its per-run feature snapshots. No legacy row is edited.
    """
    if name not in RAW_GROUPS:
        raise StoreError('Invalid raw context group.')
    frame = normalize(name, frame)
    if not frame.data_kind.eq(MODELED_KIND).all():
        raise StoreError('Only operational model estimates can be content-addressed.')
    columns = [c for c in SPECS[name].schema if c not in ('record_id', 'ingested_at')]
    # Typed normalized scalar representation: timestamps and floats preserve
    # their actual values, rather than hashing an arbitrarily rounded CSV.
    def scalar(value):
        if pd.isna(value): return None
        if isinstance(value, pd.Timestamp): return value.isoformat()
        if hasattr(value, 'item'): return value.item()
        return value
    frame['record_id'] = [stable_id('aw-context-content-v1', name,
        json.dumps([scalar(x) for x in row], separators=(',', ':'), ensure_ascii=False, allow_nan=False))
        for row in frame[columns].itertuples(index=False, name=None)]
    if frame.record_id.duplicated().any():
        raise StoreError('Duplicate content IDs in context.')
    return frame


def write_missing(store, name, expected):
    """Check known keys, skip exact existing rows, then verified SDK upsert.

    For a reused modeled input only, retain the original ingested_at. Every
    actual field and key is still checked. Never interpret read failure as empty.
    """
    expected = normalize(name, expected, from_cloud=True)
    total = len(expected)
    if not total: return {'verified':0,'written':0,'reused':0}
    fg = store.group(name)
    if getattr(fg, 'id', None) is None:
        actual = expected.iloc[:0]
    else:
        ids = expected.record_id.tolist()
        # Bounded ID reads; large drift batches are also verified in chunks.
        actual = pd.concat([store.read_trino(name, ids=ids[i:i+500])
                            for i in range(0, len(ids), 500)], ignore_index=True)
    if not actual.empty:
        actual = normalize(name, actual, from_cloud=True)
        lookup = actual.set_index('record_id')
        found = expected.record_id.isin(actual.record_id)
        matched = expected.loc[found].copy()
        if name in RAW_GROUPS and not matched.empty:
            reused = matched.data_kind.eq(MODELED_KIND)
            if reused.any():
                matched.loc[reused,'ingested_at'] = matched.loc[reused,'record_id'].map(lookup.ingested_at)
        if not matched.empty:
            check_readback(name, matched, actual)
        missing = expected.loc[~found].copy()
    else:
        missing = expected
    # Keep the SDK's proven upsert path (not unverified append semantics).
    # A transport error is handled by its existing verified-readback recovery.
    if len(missing):
        result = store.write(name, missing, normalized=True)
        if result.get('uploaded_rows_verified') != len(missing):
            raise StoreError(f'{name}: incomplete cloud verification.')
    return {'verified':total,'written':len(missing),'reused':total-len(missing)}


_worker_store = None

def commit_worker(name, frame):
    """A spawned worker owns its own Hopsworks SDK and verified Trino session."""
    global _worker_store
    start = time.monotonic()
    try:
        if _worker_store is None:
            _worker_store = FeatureStore.connect(version=2)
        result = write_missing(_worker_store, name, frame)
        result['seconds'] = time.monotonic()-start
        print(f"[COMMIT PASS] {name}: {result['written']} written, {result['reused']} reused, "
              f"{result['verified']} verified in {result['seconds']:.1f}s", flush=True)
        return result
    except Exception as exc:
        # Exception messages from cloud libraries may contain credentials.
        raise StoreError(f'{name}: {safe_error(exc)}') from None


class ConcurrentHourlyStore(HourlyBatchStore):
    deferred_writes = True
    def __init__(self, store, city, clock, *, workers=None, executor_factory=None):
        super().__init__(store, city, clock)
        workers = int(workers if workers is not None else os.getenv('AGENTWEATHER_PARALLEL_WRITES','4'))
        if not 1 <= workers <= 4:
            raise StoreError('AGENTWEATHER_PARALLEL_WRITES must be 1 to 4.')
        self.workers = workers
        self.executor_factory = executor_factory or (lambda: ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')))
        self.executor = None
        self.context_raw_ids = {}
        self.total_reused = 0
        self.total_written = 0

    def write(self, name, frame, *, normalized=False, verify=True):
        f = frame.copy() if normalized else normalize(name, frame)
        if not f.empty: self.pending[name].append(f)
        return {'staged_rows':len(f),'status':'staged_not_verified'}

    def stage_context(self, features, raw):
        if set(raw) != set(RAW_GROUPS):
            raise StoreError('Incomplete recent context raw groups.')
        for name, rows in raw.items():
            f = raw_content_ids(name, rows)
            self.context_raw_ids[name] = f.sort_values('observed_at').record_id.tolist()
            self.write(name, f, normalized=True)
        self.write('weather_features', features, normalized=True)
        return dict(self.context_raw_ids)

    def read(self, name):
        """Drift sees the staged current observations and input snapshot too."""
        existing = super().read(name)
        frames = ([self.live[name]] if name in self.live else []) + self.pending.get(name, [])
        if not frames: return existing
        current = pd.concat(frames, ignore_index=True)
        if existing.empty: return current
        # Reuse of a modeled raw input retains its first-ingestion timestamp.
        # Operational model estimates are excluded from realized-error labels.
        return pd.concat([existing,current.loc[~current.record_id.isin(existing.record_id)]],ignore_index=True)

    def _combined(self, name):
        frames = ([self.live[name]] if name in self.live else []) + self.pending.get(name, [])
        if not frames: return None
        frame = pd.concat(frames, ignore_index=True)
        if frame.record_id.duplicated().any():
            raise StoreError(f'{name}: duplicate staged IDs.')
        return frame

    def _accept(self, name, frame, result):
        if result.get('verified') != len(frame):
            raise StoreError(f'{name}: worker did not verify all rows.')
        self.total_written += result['written']; self.total_reused += result['reused']
        self.write_count += int(result['written'] > 0)
        self.pending.pop(name, None); self.live.pop(name, None)

    def flush(self):
        if self.flush_failed:
            raise StoreError('Previous batch flush failed; no automatic replay.')
        try:
            names = sorted(set(self.pending) | set(self.live))
            frames = {name:self._combined(name) for name in names}
            frames = {name:f for name,f in frames.items() if f is not None and not f.empty}
            if not frames: return
            ledger = frames.pop('forecast_ledger', None)
            # Validate all frames before submitting any work. Independent
            # tables only; one writer per group in this flush.
            if self.executor is None: self.executor = self.executor_factory()
            print(f'[FLUSH] {len(frames)} independent groups, up to {self.workers} concurrent writes; ledger commits last.',flush=True)
            started = time.monotonic()
            order = commit_order(frames)
            print('[FLUSH ORDER] ' + ', '.join(order), flush=True)
            futures = {self.executor.submit(commit_worker, name, frames[name]):(name,frames[name]) for name in order}
            failures = []
            for future in as_completed(futures):
                name,frame = futures[future]
                try: self._accept(name, frame, future.result())
                except Exception as exc: failures.append(name+': '+safe_error(exc))
            if failures:
                raise StoreError('Batch incomplete; ledger not published. '+'; '.join(failures))
            if ledger is not None:
                print(f'[LEDGER] All prerequisite groups verified after {time.monotonic()-started:.1f}s; committing {len(ledger)} rows.', flush=True)
                self._accept('forecast_ledger',ledger,self.executor.submit(commit_worker,'forecast_ledger',ledger).result())
            print(f'[FLUSH PASS] {time.monotonic()-started:.1f}s; {self.total_written} new / {self.total_reused} reused rows verified.',flush=True)
        except Exception:
            self.flush_failed=True
            raise

    def close(self):
        if self.executor is not None:
            self.executor.shutdown(wait=True,cancel_futures=True)
            self.executor=None
