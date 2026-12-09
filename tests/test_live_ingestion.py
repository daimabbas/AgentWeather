"""Offline tests; no real API calls or credentials needed."""

import csv
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agentweather.collectors import common, openweather, aqicn
from scripts import ingest

NOW = datetime(2026, 12, 9, 0, 0, tzinfo=timezone.utc)
LOCATION = ("Karachi", 24.8607, 67.0011, "Asia/Karachi")


def weather_payload():
    return {"dt": int(NOW.timestamp()), "main": {"temp": 24.5, "humidity": 61},
            "wind": {"speed": 3.0, "deg": 360}, "name": "Karachi"}


def aqi_payload():
    return {"status": "ok", "data": {"idx": -545332, "aqi": 130,
            "city": {"name": "NED Main Campus", "geo": [24.93, 67.11]},
            "time": {"s": "2026-12-09 05:00:00", "tz": "+05:00"},
            "iaqi": {"pm25": {"v": 126}},
            "attributions": [{"name": "Synthetic test agency", "url": "https://example.invalid"}]}}


class LiveIngestionTests(unittest.TestCase):
    def fetch_weather(self, payload):
        with patch.object(openweather, "location", return_value=LOCATION), \
             patch.object(openweather, "required", return_value="test-key"), \
             patch.object(openweather, "request_json", return_value=payload), \
             patch.object(openweather, "utc_now", return_value=NOW):
            return openweather.fetch_openweather()

    def fetch_aqi(self, payload):
        with patch.object(aqicn, "location", return_value=LOCATION), \
             patch.object(aqicn, "required", side_effect=lambda name: "A545332" if name == "AQICN_STATION_ID" else "test-token"), \
             patch.object(aqicn, "request_json", return_value=payload), \
             patch.object(aqicn, "utc_now", return_value=NOW):
            return aqicn.fetch_aqicn()

    def test_weather_fields_and_missing_uv_probability(self):
        result = self.fetch_weather(weather_payload())
        self.assertEqual(result["temperature_c"], 24.5)
        self.assertEqual(result["wind_direction_deg"], 0)
        self.assertEqual(result["precipitation_mm"], 0)
        self.assertIsNone(result["uv_index"])
        self.assertIsNone(result["rain_probability"])
        self.assertFalse(result["rain_field_present"])

    def test_partial_rain_window_not_invented(self):
        payload = weather_payload()
        payload["rain"] = {"3h": 6}
        self.assertIsNone(self.fetch_weather(payload)["precipitation_mm"])
        payload["rain"] = {"1h": 2.4}
        self.assertEqual(self.fetch_weather(payload)["precipitation_mm"], 2.4)

    def test_invalid_required_weather_field(self):
        payload = weather_payload()
        payload["main"]["humidity"] = 110
        with self.assertRaises(common.CollectorError):
            self.fetch_weather(payload)

    def test_station_and_utc_timestamp(self):
        record = self.fetch_aqi(aqi_payload())
        self.assertEqual(record["station_id"], "-545332")
        self.assertEqual(record["observed_at"], NOW.isoformat())
        self.assertEqual(record["pm25_aqi"], 126)
        self.assertIsNone(record["pm10_aqi"])
        self.assertIn("Synthetic test agency", record["originating_agencies_json"])

    def test_wrong_station_rejected(self):
        payload = aqi_payload()
        payload["data"]["idx"] = 13747
        with self.assertRaises(common.CollectorError):
            self.fetch_aqi(payload)

    def test_station_offset_and_labeled_fallback(self):
        value, _, basis = aqicn.parse_station_time({"iso": "2026-12-09T05:00:00+05:00"}, "Asia/Karachi")
        self.assertEqual(value, NOW)
        self.assertEqual(basis, "iso_with_offset")
        value, _, basis = aqicn.parse_station_time({"s": "2026-12-09 05:00:00"}, "Asia/Karachi")
        self.assertEqual(value, NOW)
        self.assertEqual(basis, "configured_station_timezone_assumed")

    def test_stale_flag(self):
        payload = weather_payload()
        payload["dt"] -= 4 * 3600
        self.assertTrue(self.fetch_weather(payload)["is_stale"])

    def test_duplicate_prevention(self):
        record = self.fetch_weather(weather_payload())
        with TemporaryDirectory() as directory:
            path = Path(directory) / "weather.csv"
            self.assertTrue(ingest.write_csv_record(path, record, ingest.KEY_FIELDS))
            self.assertFalse(ingest.write_csv_record(path, record, ingest.KEY_FIELDS))
            with path.open(encoding="utf-8", newline="") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 1)

    def test_partial_failure_keeps_other_source_and_logs_failure(self):
        record = self.fetch_aqi(aqi_payload())
        with TemporaryDirectory() as directory, \
             patch.object(ingest, "fetch_openweather", side_effect=common.CollectorError("Test outage")), \
             patch.object(ingest, "fetch_aqicn", return_value=record):
            self.assertEqual(ingest.run_ingestion(directory), 1)
            self.assertTrue((Path(directory) / "ingestion_failures.csv").exists())
            self.assertTrue((Path(directory) / "air_quality_raw.csv").exists())
            self.assertFalse((Path(directory) / "weather_raw.csv").exists())

    def test_network_retry_and_secret_not_in_exception(self):
        with patch.object(common.requests, "get", side_effect=common.requests.Timeout("secret-test-token")) as get, \
             patch.object(common.time, "sleep"):
            with self.assertRaises(common.CollectorError) as failure:
                common.request_json("https://example.invalid", {"token": "secret-test-token"})
            self.assertEqual(get.call_count, 3)
            self.assertNotIn("secret-test-token", str(failure.exception))


if __name__ == "__main__":
    unittest.main()
