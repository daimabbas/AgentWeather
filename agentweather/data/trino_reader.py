"""Read-only Delta V2 queries using the public Hopsworks Trino DBAPI.

The data stays in the Hopsworks Feature Store; writes still use its SDK.
No SQL mutation, raw result logging, credential export or TLS bypass.
"""
import re
import time
import os
import ssl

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
        self._connection = None
        self.reuse = os.getenv("AGENTWEATHER_FAST_HOURLY") == "1"

    def close(self):
        if self._connection is not None:
            from agentweather.data.store import quiet_sdk
            try:
                with quiet_sdk(): self._connection.close()
            finally:
                self._connection = None

    def query(self, name, columns, *, ids=None, latest_context_city=None, scope=None, city=None, now=None):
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
        if scope is not None:
            if ids is not None or latest_context_city is not None or not isinstance(city,str) or not city:
                raise StoreError('Invalid scoped Trino query.')
            sql += ' WHERE "city" = ?'
            params = [city]
            if scope == 'latest_state' and name == 'forecast_ledger':
                sql += ' AND "record_type" = ? ORDER BY "event_time" DESC, "record_id" DESC LIMIT 1'
                params.append('state')
            elif scope == 'drift':
                stamp = pd.Timestamp(now).tz_convert('UTC')
                def cut(days): return (stamp-pd.Timedelta(days=days)).strftime('%Y-%m-%d %H:%M:%S')
                if name == 'weather_features':
                    sql += ' AND "dataset" = ? AND "timestamp_utc" >= CAST(? AS TIMESTAMP)'
                    params += ['operational_model_context', cut(7)]
                elif name == 'forecast_ledger':
                    sql += ' AND "record_type" = ? AND "horizon_hours" = 24 AND "valid_at" >= CAST(? AS TIMESTAMP)'
                    params += ['forecast', cut(30)]
                elif name == 'model_evaluation':
                    sql += ' AND "split" = ? AND "horizon_hours" = 24'
                    params += ['validation']
                elif name in ('weather_raw','air_quality_raw'):
                    sql += ' AND "source" IN (?, ?) AND "observed_at" >= CAST(? AS TIMESTAMP)'
                    params += (['openweather','open_meteo_era5'] if name=='weather_raw' else ['aqicn','open_meteo_cams_global']) + [cut(31)]
                else: raise StoreError('Invalid drift read group.')
            else: raise StoreError('Invalid Trino query scope.')
        started = time.monotonic()
        connection = cursor = None
        try:
            with quiet_sdk():
                connection = self._connection
                if connection is None:
                    api = self.project.get_trino_api()
                    verify = os.getenv('AGENTWEATHER_TRINO_CA_FILE') or True
                    connection = api.connect(catalog='delta', schema=self.schema,
                        source='AgentWeather', verify=verify, request_timeout=(10, 30) if self.reuse else (10,45),
                        max_attempts=1, timezone='UTC',
                        session_properties={'query_max_run_time': '60s' if self.reuse else '90s'})
                    if self.reuse: self._connection = connection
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
            from agentweather.data.store import exception_chain
            for cause in exception_chain(exc):
                if isinstance(cause, ssl.SSLCertVerificationError):
                    detail += f' | TLS verify_code={getattr(cause, "verify_code", "unknown")} (trusted CA/hostname must be verified)'
                    break
            if self.reuse:
                try: self.close()
                except Exception: pass
            code = getattr(exc, 'error_name', '')
            if isinstance(code, str) and re.fullmatch(r'[A-Z][A-Z0-9_]{0,100}', code):
                detail += ' | ' + code
            raise StoreError(f'{name} V2 Trino read: {detail}') from None
        finally:
            with quiet_sdk():
                for resource in (cursor, None if self.reuse else connection):
                    if resource is not None:
                        try:
                            resource.close()
                        except Exception:
                            pass
