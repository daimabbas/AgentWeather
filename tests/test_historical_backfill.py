"""Offline tests: no live network requests or keys."""
import argparse
from datetime import date, timedelta
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agentweather.collectors.common import CollectorError
from agentweather.collectors import historical as h
from scripts import backfill as b

START = date(2025, 6, 1)
END = START + timedelta(days=6)
LOC = ("Karachi", 24.8607, 67.0011, "Asia/Karachi")
WEATHER_UNITS = {"temperature_2m": "°C", "relative_humidity_2m": "%",
                 "precipitation": "mm", "rain": "mm", "wind_speed_10m": "m/s",
                 "wind_direction_10m": "°", "pressure_msl": "hPa", "cloud_cover": "%"}
AIR_UNITS = {name: "µg/m³" for name in h.AIR_FIELDS}
AIR_UNITS.update({"us_aqi": "USAQI", "uv_index": ""})


def fixture(fields, units, start=START, end=END):
    times = [x[:16] for x in h.hourly_times(start, end)]
    values = {"temperature_2m": 29, "relative_humidity_2m": 65, "precipitation": 0,
              "rain": 0, "wind_speed_10m": 3, "wind_direction_10m": 360,
              "pressure_msl": 1010, "cloud_cover": 20, "us_aqi": 120, "uv_index": 5}
    return {"latitude": 24.9, "longitude": 67.1, "utc_offset_seconds": 0,
            "hourly_units": units.copy(),
            "hourly": {"time": times, **{name: [values.get(name, 10)] * len(times) for name in fields}}}


def weather(a=START, z=END):
    return h.parse_hourly(fixture(h.WEATHER_FIELDS, WEATHER_UNITS, a, z), h.WEATHER_FIELDS,
                          a, z, city=LOC[0], lat=LOC[1], lon=LOC[2],
                          kind="historical_reanalysis_estimate", source="open_meteo_era5")


def air(a=START, z=END):
    return h.parse_hourly(fixture(h.AIR_FIELDS, AIR_UNITS, a, z), h.AIR_FIELDS,
                          a, z, city=LOC[0], lat=LOC[1], lon=LOC[2],
                          kind="historical_archived_model_estimate", source="open_meteo_cams_global")


class TestHistorical(unittest.TestCase):
    @patch.object(h, "location", return_value=LOC)
    @patch.object(h, "request_json")
    def test_weather_request_and_units(self, request, _):
        request.return_value = fixture(h.WEATHER_FIELDS, WEATHER_UNITS)
        rows = h.fetch_historical_weather(START, END)
        self.assertEqual(len(rows), 168)
        self.assertEqual(rows[0]["wind_direction_deg"], 0)
        self.assertEqual(rows[0]["precipitation_mm"], 0)
        self.assertEqual(rows[0]["wind_speed_ms"], 3)
        self.assertEqual(request.call_args.args[1]["models"], "era5")
        self.assertEqual(request.call_args.args[1]["wind_speed_unit"], "ms")
        self.assertTrue(rows[0]["observed_at"].endswith("+00:00"))

    @patch.object(h, "location", return_value=LOC)
    @patch.object(h, "request_json")
    def test_air_context_and_source_labels(self, request, _):
        request.return_value = fixture(h.AIR_FIELDS, AIR_UNITS, START-timedelta(days=1), END)
        rows = h.fetch_historical_air(START, END)
        self.assertEqual(len(rows), 168)
        self.assertEqual(rows[0]["aqi"], 120)
        self.assertEqual(rows[0]["uv_index"], 5)
        self.assertEqual(rows[0]["pm25_ug_m3"], 10)
        self.assertEqual(rows[0]["data_kind"], "historical_archived_model_estimate")
        self.assertEqual(request.call_args.args[1]["start_date"], "2025-05-31")
        self.assertEqual(request.call_args.args[1]["domains"], "cams_global")

    @patch.object(h, "location", return_value=LOC)
    @patch.object(h, "request_json")
    def test_null_not_zero(self, request, _):
        request.return_value = fixture(h.AIR_FIELDS, AIR_UNITS)
        request.return_value["hourly"]["uv_index"][0] = None
        self.assertIsNone(h.fetch_historical_air(START, END)[0]["uv_index"])

    @patch.object(h, "location", return_value=LOC)
    @patch.object(h, "request_json")
    def test_invalid_unit(self, request, _):
        request.return_value = fixture(h.WEATHER_FIELDS, WEATHER_UNITS)
        request.return_value["hourly_units"]["wind_speed_10m"] = "km/h"
        with self.assertRaises(CollectorError):
            h.fetch_historical_weather(START, END)

    @patch.object(h, "location", return_value=LOC)
    @patch.object(h, "request_json")
    def test_duplicate_time_rejected(self, request, _):
        request.return_value = fixture(h.WEATHER_FIELDS, WEATHER_UNITS)
        request.return_value["hourly"]["time"][1] = request.return_value["hourly"]["time"][0]
        with self.assertRaises(CollectorError):
            h.fetch_historical_weather(START, END)

    @patch.object(h, "location", return_value=LOC)
    @patch.object(h, "request_json")
    def test_missing_column_fails(self, request, _):
        request.return_value = fixture(h.AIR_FIELDS, AIR_UNITS)
        del request.return_value["hourly"]["us_aqi"]
        with self.assertRaises(CollectorError):
            h.fetch_historical_air(START, END)

    def test_upsert_no_duplicates_and_preserves_other_dates(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "weather.csv"
            records = weather()
            self.assertEqual(b.upsert_csv(path, records), 168)
            self.assertEqual(b.upsert_csv(path, records), 0)
            self.assertEqual(b.upsert_csv(path, weather(END, END + timedelta(days=1))), 24)
            self.assertEqual(len(b.read_rows(path)), 192)

    def test_incomplete_revision_does_not_overwrite_valid_value(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "air.csv"
            records = air()
            b.upsert_csv(path, records)
            records[0]["uv_index"] = None
            b.upsert_csv(path, records)
            self.assertEqual(float(b.read_rows(path)[0]["uv_index"]), 5)

    def test_date_range_and_batches(self):
        args = argparse.Namespace(start=None, end=None, days=180)
        a, z = b.resolve_dates(args, date(2026, 12, 9))
        self.assertEqual(z, date(2026, 12, 2))
        self.assertEqual((z-a).days+1, 180)
        parts = list(b.batches(a, z))
        self.assertEqual(len(parts), 6)
        self.assertEqual(sum((y-x).days+1 for x,y in parts), 180)
        with self.assertRaises(ValueError):
            b.resolve_dates(argparse.Namespace(start=z, end=z+timedelta(days=1), days=None), date(2026, 12, 9))

    @patch.object(b, "location", return_value=LOC)
    @patch.object(b, "fetch_historical_weather", side_effect=weather)
    @patch.object(b, "fetch_historical_air", side_effect=air)
    def test_complete_backfill(self, _air, _weather, _loc):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(b.run_backfill(START, END, d), 0)
            self.assertEqual(b.run_backfill(START, END, d), 0)
            report = json.loads((Path(d)/"backfill_coverage.json").read_text())
            self.assertEqual(report["status"], "complete")
            self.assertEqual(report["sources"]["air"]["saved_hours"], 168)
            self.assertEqual(len(b.read_rows(Path(d)/"weather_history.csv")), 168)

    @patch.object(b, "location", return_value=LOC)
    @patch.object(b, "fetch_historical_weather", side_effect=weather)
    @patch.object(b, "fetch_historical_air", side_effect=CollectorError("HTTP 400. Provider request failed."))
    def test_partial_failure_logged_and_weather_saved(self, _air, _weather, _loc):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(b.run_backfill(START, END, d), 1)
            self.assertTrue((Path(d)/"weather_history.csv").exists())
            self.assertTrue((Path(d)/"backfill_failures.jsonl").exists())
            report = json.loads((Path(d)/"backfill_coverage.json").read_text())
            self.assertEqual(report["status"], "incomplete")

    def test_coverage_counts_missing_hours_and_fields(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"air.csv"
            records = air()[1:]
            records[0]["uv_index"] = None
            b.upsert_csv(path, records)
            report = b.coverage(path, START, END, LOC[0], "location:24.860700,67.001100",
                                "open_meteo_cams_global", b.REQUIRED["air"])
            self.assertEqual(report["missing_hours"], 1)
            self.assertEqual(report["non_null_hours"]["uv_index"], 166)


if __name__ == "__main__":
    unittest.main()
