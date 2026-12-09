"""Offline Step 9 tests using the actual Step 7/8 CSV column contracts."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd
from agentweather.data import cleaning as c

CITY, LAT, LON = 'Karachi', 24.8607, 67.0011
LOC = 'location:24.860700,67.001100'
NOW = '2026-12-09T03:30:00+00:00'
BASE = pd.Timestamp('2026-12-01T00:00:00Z')


def weather_row(stamp, *, live=False, ingested=None, **overrides):
    row = dict(city=CITY, source='openweather' if live else 'open_meteo_era5', station_id=LOC,
               data_kind='provider_current_weather_estimate' if live else 'historical_reanalysis_estimate',
               observed_at=str(stamp), ingested_at=str(ingested or (pd.Timestamp(stamp) + pd.Timedelta(minutes=10) if live else pd.Timestamp('2026-12-08T00:00:00Z'))),
               temperature_c=25, humidity_pct=65, precipitation_mm=1, rain_last_1h_mm=1,
               wind_speed_ms=3, wind_direction_deg=359, pressure_hpa=1010, cloudiness_pct=20,
               attribution='Synthetic weather test data')
    row.update(overrides)
    return row


def air_row(stamp, *, live=False, ingested=None, **overrides):
    row = dict(city=CITY, source='aqicn' if live else 'open_meteo_cams_global',
               station_id='-545332' if live else LOC,
               data_kind='provider_reported_station_aqi' if live else 'historical_archived_model_estimate',
               observed_at=str(stamp), ingested_at=str(ingested or (pd.Timestamp(stamp) + pd.Timedelta(minutes=10) if live else pd.Timestamp('2026-12-08T00:00:00Z'))),
               aqi=110 if live else 70, aqi_scale='WAQI US EPA-based AQI' if live else 'Open-Meteo US EPA-based AQI',
               attribution='Synthetic air test data')
    if live:
        row['pm25_aqi'] = 100
    else:
        row.update(uv_index=5, pm25_ug_m3=20)
    row.update(overrides)
    return row


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


class CleaningTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.raw = Path(temp.name) / 'raw'
        self.raw.mkdir()
        self.out = Path(temp.name) / 'processed'
        self.stamps = [BASE + pd.Timedelta(hours=i) for i in range(6)]
        self.hw = [weather_row(t) for t in self.stamps]
        self.ha = [air_row(t) for t in self.stamps]
        self.lw = [weather_row('2026-12-09T02:05:00Z', live=True)]
        self.la = [air_row('2026-12-09T02:00:00Z', live=True)]

    def run_clean(self, write_live=True):
        write_csv(self.raw / 'weather_history.csv', self.hw)
        write_csv(self.raw / 'air_quality_history.csv', self.ha)
        if write_live:
            write_csv(self.raw / 'weather_raw.csv', self.lw)
            write_csv(self.raw / 'air_quality_raw.csv', self.la)
        report = c.run_cleaning(self.raw, self.out, city=CITY, lat=LAT, lon=LON, aqicn_station=-545332, now=NOW)
        h = pd.read_csv(self.out / 'historical_clean.csv')
        l = pd.read_csv(self.out / 'live_clean.csv')
        return report, h, l

    def test_hourly_index_and_separate_sources(self):
        r,h,l = self.run_clean()
        self.assertEqual(len(h), 6)
        self.assertEqual(len(l), 2)
        self.assertTrue(h.timestamp_utc.is_unique)
        self.assertTrue(l.timestamp_utc.is_unique)
        self.assertEqual(h.loc[0,'aqi'], 70)
        self.assertEqual(l.loc[0,'aqi'], 110)
        self.assertEqual(h.loc[0,'air_source'], 'open_meteo_cams_global')
        self.assertEqual(l.loc[0,'air_source'], 'aqicn')
        self.assertTrue((self.out / 'cleaning_report.json').exists())

    def test_missing_hour_and_limited_past_only_fill(self):
        self.hw = [self.hw[0], self.hw[4], self.hw[5]]
        self.hw[1]['temperature_c'] = 35
        r,h,l = self.run_clean()
        self.assertEqual(len(h), 6)
        self.assertTrue(pd.isna(h.loc[1,'temperature_c']))
        self.assertEqual(h.loc[1,'input_temperature_c'], 25)
        self.assertTrue(h.loc[2,'temperature_c_imputed'])
        self.assertTrue(pd.isna(h.loc[3,'input_temperature_c']))
        self.assertEqual(h.loc[4,'temperature_c'], 35)
        self.assertEqual(r['historical']['metrics']['temperature_c']['input_imputed_hours'], 2)

    def test_rain_uv_and_probability_remain_unknown(self):
        self.hw[1]['precipitation_mm'] = None
        self.ha[1]['uv_index'] = None
        r,h,l = self.run_clean()
        self.assertTrue(pd.isna(h.loc[1,'input_precipitation_mm']))
        self.assertTrue(pd.isna(h.loc[1,'input_uv_index']))
        self.assertTrue(h.rain_probability.isna().all())
        self.assertTrue(l.uv_index.isna().all())
        self.assertTrue(l.input_rain_probability.isna().all())

    def test_invalid_numbers_and_direction(self):
        self.hw[0]['humidity_pct'] = 101
        self.hw[1]['wind_speed_ms'] = -1
        self.hw[2]['wind_direction_deg'] = 360
        self.hw[3]['temperature_c'] = 'inf'
        r,h,l = self.run_clean()
        self.assertTrue(pd.isna(h.loc[0,'humidity_pct']))
        self.assertTrue(pd.isna(h.loc[1,'wind_speed_ms']))
        self.assertEqual(h.loc[2,'wind_direction_deg'], 0)
        self.assertTrue(pd.isna(h.loc[3,'temperature_c']))
        self.assertEqual(r['sources']['history_weather']['invalid_values']['temperature_c'], 1)

    def test_bad_timestamp_and_wrong_station(self):
        self.ha[0]['observed_at'] = '2026-12-01T00:00:00'  # no timezone
        self.ha[1]['station_id'] = 'wrong'
        r,h,l = self.run_clean()
        self.assertEqual(r['sources']['history_air']['bad_timestamp_rows'], 1)
        self.assertEqual(r['sources']['history_air']['other_location_or_source'], 1)
        self.assertTrue(pd.isna(h.loc[0,'input_aqi']))
        self.assertTrue(pd.isna(h.loc[1,'input_aqi']))

    def test_duplicate_archive_uses_latest_revision(self):
        row = self.hw[0].copy()
        row.update(temperature_c=29, ingested_at='2026-12-08T03:00:00Z')
        self.hw.append(row)
        r,h,l = self.run_clean()
        self.assertEqual(h.loc[0,'temperature_c'], 29)
        self.assertEqual(r['sources']['history_weather']['duplicates_removed'], 1)

    def test_live_duplicate_uses_first_capture(self):
        row = self.lw[0].copy()
        row.update(temperature_c=35, ingested_at='2026-12-09T03:10:00Z')
        self.lw.append(row)
        r,h,l = self.run_clean()
        self.assertEqual(l.loc[0,'temperature_c'], 25)
        self.assertEqual(r['sources']['live_weather']['duplicates_removed'], 1)

    def test_live_never_backdates_late_capture(self):
        self.la[0]['ingested_at'] = '2026-12-09T03:15:00Z'
        r,h,l = self.run_clean()
        self.assertTrue(pd.isna(l.loc[0,'aqi']))
        self.assertEqual(l.loc[1,'aqi'], 110)
        self.assertFalse(l.loc[1,'is_complete_hour'])
        self.assertEqual(pd.Timestamp(l.loc[1,'as_of_utc']), pd.Timestamp(NOW))

    def test_stale_source_retained_but_not_used(self):
        self.la[0]['observed_at'] = '2026-12-08T21:00:00Z'
        r,h,l = self.run_clean()
        self.assertTrue(l.loc[0,'air_stale'])
        self.assertEqual(l.loc[0,'aqi_reported'], 110)
        self.assertTrue(l.input_aqi.isna().all())

    def test_live_fill_respects_observation_age(self):
        self.lw = [weather_row('2026-12-08T23:05:00Z', live=True)]
        r,h,l = self.run_clean()
        self.assertEqual(l.loc[1,'input_temperature_c'], 25)
        self.assertTrue(pd.isna(l.loc[3,'input_temperature_c']))
        self.assertTrue(pd.isna(l.loc[2,'precipitation_mm']))

    def test_latest_same_hour_rain_not_summed(self):
        self.lw.append(weather_row('2026-12-09T02:30:00Z', live=True, ingested='2026-12-09T02:45:00Z', precipitation_mm=2))
        r,h,l = self.run_clean()
        self.assertEqual(l.loc[0,'precipitation_mm'], 2)

    def test_missing_live_files_warn_without_fake_data(self):
        r,h,l = self.run_clean(write_live=False)
        self.assertEqual(len(l), 0)
        self.assertEqual(len(h), 6)
        self.assertTrue(any('live CSVs' in x for x in r['warnings']))

    def test_no_cross_source_pollutant_merge(self):
        r,h,l = self.run_clean()
        self.assertEqual(h.loc[0,'pm25_ug_m3'], 20)
        self.assertTrue(pd.isna(h.loc[0,'pm25_aqi']))
        self.assertEqual(l.loc[0,'pm25_aqi'], 100)
        self.assertTrue(pd.isna(l.loc[0,'pm25_ug_m3']))

    def test_missing_history_fails_clearly(self):
        with self.assertRaisesRegex(c.CleaningError, 'Complete Step 8'):
            c.run_cleaning(self.raw, self.out, city=CITY, lat=LAT, lon=LON, aqicn_station=-545332, now=NOW)


if __name__ == '__main__':
    unittest.main()
