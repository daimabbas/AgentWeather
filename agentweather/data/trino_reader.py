"""Read-only Delta V2 queries using the public Hopsworks Trino DBAPI.

The data stays in the Hopsworks Feature Store; writes still use its SDK.
No SQL mutation, raw result logging, credential export or TLS bypass.
"""
import re
import time

import pandas as pd


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', value):
        raise ValueError('Invalid SQL identifier.')
    return '"' + value + '"'


class TrinoReader:
    def __init__(self, project, schema):
        self.project = project
        identifier(schema)
        self.schema = schema

    def query(self, name, columns, *, ids=None, latest_context_city=None):
        from agentweather.data.store import SPECS, StoreError, quiet_sdk, safe_error
        if name not in SPECS or not columns or len(set(columns)) != len(columns):
            raise StoreError('Invalid Trino table/projection.')
        if not set(columns).issubset(SPECS[name].schema):
            raise StoreError('Invalid Trino projection.')
        table = '"delta".' + identifier(self.schema) + '.' + identifier(name + '_2')
        projection = ', '.join(map(identifier, columns))
        sql = f'SELECT {projection} FROM {table}'
        params = []
        if ids is not None:
            if latest_context_city is not None:
                raise StoreError('Conflicting Trino filters.')
            ids = sorted(set(map(str, ids)))
            if not ids:
                return pd.DataFrame(columns=columns)
            if len(ids) > 500:
                raise StoreError('Trino ID query exceeds 500 keys.')
            sql += ' WHERE "record_id" IN (' + ', '.join(['?'] * len(ids)) + ')'
            params = ids
        elif latest_context_city is not None:
            if name != 'air_quality_raw':
                raise StoreError('Unexpected context probe group.')
            sql += (' WHERE "city" = ? AND "source" = ? AND "ingested_at" = '
                    f'(SELECT MAX("ingested_at") FROM (SELECT "ingested_at" FROM {table} '
                    'WHERE "city" = ? AND "source" = ? GROUP BY "ingested_at" HAVING COUNT(*) = 49) AS complete_batches)')
            params = [latest_context_city, 'open_meteo_cams_global_recent'] * 2
        started = time.monotonic()
        connection = cursor = None
        try:
            with quiet_sdk():
                api = self.project.get_trino_api()
                # One bounded query, not six attempts against Arrow Flight.
                connection = api.connect(catalog='delta', schema=self.schema,
                    source='AgentWeather', verify=True, request_timeout=(10, 45),
                    max_attempts=1, timezone='UTC',
                    session_properties={'query_max_run_time': '90s'})
                cursor = connection.cursor()
                cursor.execute(sql, params) if params else cursor.execute(sql)
                rows = cursor.fetchall()
                names = [c[0] for c in cursor.description]
            if names != list(columns):
                raise StoreError('Trino returned unexpected column names/order.')
            result = pd.DataFrame.from_records(rows, columns=names)
            if 'record_id' in result:
                if result.record_id.isna().any() or result.record_id.duplicated().any():
                    raise StoreError('Trino returned null or duplicate record IDs.')
                if ids is not None and not set(result.record_id.astype(str)).issubset(ids):
                    raise StoreError('Trino returned keys outside requested IDs.')
            print(f'[TRINO] {name} V2: {len(result):,} rows in {time.monotonic()-started:.1f}s.', flush=True)
            return result
        except Exception as exc:
            # Trino responses may contain SQL, endpoints or generated credentials.
            # Report exception names and recognized symbolic error code only.
            detail = safe_error(exc)
            code = getattr(exc, 'error_name', '')
            if isinstance(code, str) and re.fullmatch(r'[A-Z][A-Z0-9_]{0,100}', code):
                detail += ' | ' + code
            raise StoreError(f'{name} V2 Trino read: {detail}') from None
        finally:
            with quiet_sdk():
                for resource in (cursor, connection):
                    if resource is not None:
                        try:
                            resource.close()
                        except Exception:
                            pass
