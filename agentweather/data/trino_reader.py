"""Read-only Delta V2 queries using the public Hopsworks Trino DBAPI.

The data stays in the Hopsworks Feature Store; writes still use its SDK.
No SQL mutation, raw result logging, credential export or TLS bypass.
"""
import re
import time
import os
import ssl

from agentweather.data.hourly_tls import resolve_verified_route, TrinoTLSConfigurationError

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
        self._session = None
        self._route = None
        self.reuse = os.getenv("AGENTWEATHER_FAST_HOURLY") == "1"

    def close(self):
        from agentweather.data.store import quiet_sdk
        try:
            if self._connection is not None:
                with quiet_sdk(): self._connection.close()
        finally:
            self._connection = None
            if self._session is not None:
                self._session.close()
                self._session = None

    def _open(self):
        api = self.project.get_trino_api()
        if self._route is None:
            self._route = resolve_verified_route(api)
        session = self._route.session()
        try:
            connection = api.connect(catalog='delta', schema=self.schema,
                source='AgentWeather', verify=self._route.cafile, http_session=session,
                request_timeout=(10,30) if self.reuse else (10,45),
                max_attempts=1, timezone='UTC',
                session_properties={'query_max_run_time':'60s' if self.reuse else '90s'})
        except Exception:
            session.close()
            raise
        return connection,session

    def _execute(self,sql,params):
        from agentweather.data.store import quiet_sdk, delta_transport_error, safe_error, exception_chain
        if self._route is None:
            with quiet_sdk(): api=self.project.get_trino_api()
            self._route=resolve_verified_route(api)
        for attempt in range(2):
            connection=cursor=session=None
            try:
                with quiet_sdk():
                    connection=self._connection
                    if connection is None:
                        connection,session=self._open()
                        if self.reuse: self._connection,self._session=connection,session
                    cursor=connection.cursor()
                    cursor.execute(sql,params) if params else cursor.execute(sql)
                    return cursor.fetchall(),[c[0] for c in cursor.description]
            except Exception as exc:
                # Only a read-only transport failure may be retried once. No
                # retry of TLS, auth, schema errors or any data mutation.
                blocked=any(isinstance(e,(TrinoTLSConfigurationError,ssl.SSLError)) for e in exception_chain(exc))
                retry=attempt==0 and not blocked and delta_transport_error(exc)
                if self.reuse:
                    try:self.close()
                    except Exception:pass
                if not retry:raise
                print('[RETRY] Trino read-only transport interruption: '+safe_error(exc)+'; one reconnect.',flush=True)
            finally:
                with quiet_sdk():
                    for resource in (cursor,None if self.reuse else connection,None if self.reuse else session):
                        if resource is not None:
                            try:resource.close()
                            except Exception:pass
            time.sleep(1)

    def query(self, name, columns, *, ids=None, latest_context_city=None, scope=None, city=None, now=None, station_id=None, start=None, end=None):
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
            elif scope == 'training_window':
                from datetime import date, timedelta
                if type(start) is not date or type(end) is not date or not 0 <= (end-start).days < 366:
                    raise StoreError('Invalid training archive UTC date range.')
                lower = start.isoformat() + ' 00:00:00'
                upper = (end + timedelta(days=1)).isoformat() + ' 00:00:00'
                if name in ('weather_raw', 'air_quality_raw'):
                    if not isinstance(station_id, str) or not station_id.startswith('location:'):
                        raise StoreError('Invalid historical station ID.')
                    source = 'open_meteo_era5' if name == 'weather_raw' else 'open_meteo_cams_global'
                    sql += ' AND "source" = ? AND "station_id" = ? AND "observed_at" >= CAST(? AS TIMESTAMP) AND "observed_at" < CAST(? AS TIMESTAMP)'
                    params += [source, station_id, lower, upper]
                elif name == 'weather_features':
                    sql += ' AND "dataset" = ? AND "timestamp_utc" >= CAST(? AS TIMESTAMP) AND "timestamp_utc" < CAST(? AS TIMESTAMP)'
                    params += ['historical_model_estimates', lower, upper]
                else:
                    raise StoreError('Invalid training archive group.')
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
        try:
            rows,names=self._execute(sql,params)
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
            detail = str(exc) if isinstance(exc,TrinoTLSConfigurationError) else safe_error(exc)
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
