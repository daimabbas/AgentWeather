"""Offline archive reuse, partial recovery and exact feature regeneration."""
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
import pandas as pd
from agentweather.data import store as s
from agentweather.data.archive_refresh import read_window, seed_records, persist_changes, changed_rows
from agentweather.data.trino_reader import TrinoReader
from agentweather.collectors.common import CollectorError
from scripts import backfill as b
from scripts.refresh_training_data import refresh
from test_historical_backfill import weather, air, LOC
from test_delta_migration import FS

CITY, LAT, LON, TZ = LOC
STATION = f'location:{LAT:.6f},{LON:.6f}'
START = date(2025,6,1)
END = START + timedelta(days=179)


def raw_frame(name, rows):
    return s.prepare_raw(name,[pd.DataFrame(),pd.DataFrame(rows)],city=CITY)


class ArchiveTests(TestCase):
    def setUp(self):
        self.store=s.FeatureStore(FS(),version=2,feature_factory=SimpleNamespace)
        loc=patch.object(b,'location',return_value=LOC)
        loc.start();self.addCleanup(loc.stop)

    def test_cloud_seed_round_trip_and_revision_detection(self):
        source=raw_frame('weather_raw',weather(START,START))
        rows=seed_records('weather_raw',source)
        rebuilt=raw_frame('weather_raw',rows)
        self.assertEqual(s.check_readback('weather_raw',source,rebuilt)['uploaded_rows_verified'],24)
        fetched=rebuilt.copy();fetched['ingested_at']+=pd.Timedelta(days=1)
        self.assertTrue(changed_rows('weather_raw',fetched,source,ignore_ingested=True).empty)
        fetched.loc[0,'temperature_c']+=1.
        delta=changed_rows('weather_raw',fetched,source,ignore_ingested=True)
        self.assertEqual(delta.record_id.tolist(),fetched.record_id.tolist()[:1])
        self.assertEqual(delta.temperature_c.iloc[0],30.)

    def test_scoped_read_keeps_other_dates_and_sources_out(self):
        source=raw_frame('weather_raw',weather(START,START+timedelta(days=1)))
        self.store.write('weather_raw',source,normalized=True)
        got=read_window(self.store,'weather_raw',CITY,STATION,START,START)
        self.assertEqual(len(got),24)
        self.assertEqual(len(self.store.read('weather_raw')),48)

    def test_failed_cloud_read_does_not_become_empty(self):
        self.store.write('weather_raw',raw_frame('weather_raw',weather(START,START)),normalized=True)
        with patch.object(self.store,'read',side_effect=s.StoreError('cloud down')):
            with self.assertRaisesRegex(s.StoreError,'cloud down'):
                read_window(self.store,'weather_raw',CITY,STATION,START,START)

    def test_unverified_changed_rows_rejected(self):
        desired=raw_frame('weather_raw',weather(START,START))
        store=Mock();store.write.return_value={'uploaded_rows_verified':23}
        with self.assertRaisesRegex(s.StoreError,'not fully verified'):
            persist_changes(store,'weather_raw',desired,desired.iloc[:0])

    def test_only_missing_day_fetched_on_180_day_window(self):
        for name,fetch in [('weather_raw',weather),('air_quality_raw',air)]:
            self.store.write(name,raw_frame(name,fetch(START,END-timedelta(days=1))),normalized=True)
        with TemporaryDirectory() as tmp,patch.object(b,'fetch_historical_weather',side_effect=weather) as w,patch.object(b,'fetch_historical_air',side_effect=air) as a,patch.object(self.store,'write',wraps=self.store.write) as write:
            refresh(self.store,Path(tmp),CITY,LAT,LON,TZ,'A545332',START,END,revision_days=3)
            w.assert_called_once_with(END-timedelta(days=2),END);a.assert_called_once_with(END-timedelta(days=2),END)
            sizes={call.args[0]:len(call.args[1]) for call in write.call_args_list}
            self.assertEqual(sizes['weather_raw'],24);self.assertEqual(sizes['air_quality_raw'],24)
            self.assertEqual(sizes['weather_features'],4320)
            self.assertTrue((Path(tmp)/'processed/historical_features.csv').is_file())
            (Path(tmp)/'processed/live_features.csv').write_text('existing local live data')
            w.reset_mock();a.reset_mock();write.reset_mock()
            refresh(self.store,Path(tmp),CITY,LAT,LON,TZ,'A545332',START,END,revision_days=0)
            w.assert_not_called();a.assert_not_called();write.assert_not_called()
            self.assertEqual((Path(tmp)/'processed/live_features.csv').read_text(),'existing local live data')
            # Advance a real rolling window; only 24 new raw hours, left-boundary
            # lag features repaired, earlier archive/feature records retained.
            w.reset_mock();a.reset_mock();write.reset_mock()
            shifted_start, shifted_end = START+timedelta(days=1), END+timedelta(days=1)
            refresh(self.store,Path(tmp),CITY,LAT,LON,TZ,'A545332',shifted_start,shifted_end,revision_days=3)
            w.assert_called_once_with(shifted_end-timedelta(days=2),shifted_end)
            a.assert_called_once_with(shifted_end-timedelta(days=2),shifted_end)
            sizes={call.args[0]:len(call.args[1]) for call in write.call_args_list}
            self.assertEqual(sizes['weather_raw'],24);self.assertEqual(sizes['air_quality_raw'],24)
            self.assertGreaterEqual(sizes['weather_features'],24)
            self.assertLess(sizes['weather_features'],200)
            with patch.dict('os.environ',{'AGENTWEATHER_TRAINING_DAYS':'180'}):
                history=self.store.read_training_data(CITY)
                self.assertEqual(len(history),4320)
                self.assertEqual(history.timestamp_utc.min(),pd.Timestamp(shifted_start,tz='UTC'))
        self.assertEqual(len(self.store.read('weather_features')),4344)
        self.assertEqual(len(self.store.read('weather_raw')),4344)

    def test_partial_failure_saves_success_then_next_run_reuses_it(self):
        end=START+timedelta(days=6)
        with TemporaryDirectory() as tmp,patch.object(b,'fetch_historical_weather',side_effect=weather),patch.object(b,'fetch_historical_air',side_effect=CollectorError('HTTP 400. Provider request failed.')):
            with self.assertRaisesRegex(s.StoreError,'training stopped'):
                refresh(self.store,Path(tmp),CITY,LAT,LON,TZ,'A545332',START,end,revision_days=0)
            self.assertEqual(len(self.store.read('weather_raw')),168)
            self.assertEqual(len(self.store.read('ingestion_failure_log')),1)
            self.assertNotIn(('weather_features',2),self.store.fs.groups)
            with patch.object(b,'fetch_historical_weather',side_effect=AssertionError('cached weather fetched again')),patch.object(b,'fetch_historical_air',side_effect=air) as fetch:
                refresh(self.store,Path(tmp),CITY,LAT,LON,TZ,'A545332',START,end,revision_days=0)
                fetch.assert_called_once_with(START,end)
            self.assertEqual(len(self.store.read('weather_features')),168)

    def test_timeout_splits_failed_range_only(self):
        end=START+timedelta(days=6)
        def retry(a,z):
            if (a,z)==(START,end):raise CollectorError('Network connection or request timeout.')
            return weather(a,z)
        with TemporaryDirectory() as tmp,patch.object(b,'fetch_historical_weather',side_effect=retry) as w,patch.object(b,'fetch_historical_air',side_effect=air) as a:
            self.assertEqual(b.run_backfill(START,end,Path(tmp),incremental=True),0)
            self.assertEqual(w.call_count,3);a.assert_called_once_with(START,end)

    def test_partial_response_repairs_only_missing_day(self):
        end=START+timedelta(days=6)
        def fetch(a,z):
            if (a,z)==(START,end):return weather(a,z-timedelta(days=1))
            return weather(a,z)
        with TemporaryDirectory() as tmp,patch.object(b,'fetch_historical_weather',side_effect=fetch) as w,patch.object(b,'fetch_historical_air',side_effect=air):
            self.assertEqual(b.run_backfill(START,end,Path(tmp),incremental=True),0)
            self.assertEqual(w.call_args_list[-1].args,(end,end))

    def test_optional_revision_failure_retains_complete_archive(self):
        with TemporaryDirectory() as tmp:
            raw=Path(tmp);b.upsert_csv(raw/'weather_history.csv',weather(START,START));b.upsert_csv(raw/'air_quality_history.csv',air(START,START))
            with patch.object(b,'fetch_historical_weather',side_effect=CollectorError('HTTP 503. Provider request failed.')),patch.object(b,'fetch_historical_air',side_effect=air):
                self.assertEqual(b.run_backfill(START,START,raw,incremental=True,revision_days=1),0)
            self.assertTrue((raw/'backfill_failures.jsonl').exists())

    def test_trino_window_is_parameterized_and_bounded(self):
        reader=TrinoReader(Mock(),'example_featurestore')
        with patch.object(reader,'_execute',return_value=([],['record_id'])) as execute:
            reader.query('weather_raw',['record_id'],scope='training_window',city=CITY,station_id=STATION,start=START,end=END)
            sql,params=execute.call_args.args
            self.assertIn('"source" = ?',sql);self.assertIn('"station_id" = ?',sql);self.assertIn('"observed_at" < CAST(? AS TIMESTAMP)',sql)
            self.assertEqual(params,[CITY,'open_meteo_era5',STATION,'2025-06-01 00:00:00','2025-11-28 00:00:00'])
        with self.assertRaises(s.StoreError):reader.query('weather_raw',['record_id'],scope='training_window',city=CITY,station_id=STATION,start=END,end=START)
