"""Run the two live collectors and save timestamped private CSV records."""

import csv
from pathlib import Path
import sys
from uuid import uuid4

from agentweather.config import ConfigError, PROJECT_ROOT, setting
from agentweather.collectors.common import CollectorError, utc_iso, utc_now
from agentweather.collectors.openweather import fetch_openweather
from agentweather.collectors.aqicn import fetch_aqicn


RAW_DIR = PROJECT_ROOT / "data" / "raw"
KEY_FIELDS = ("city", "source", "station_id", "observed_at")


def write_csv_record(path, record, key_fields=()):
    """Append to a single-writer CSV; keep first capture of each observation."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(record)
    exists = path.exists() and path.stat().st_size > 0
    if exists:
        with path.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != fieldnames:
                raise CollectorError("CSV schema differs. Back up the CSV before changing its columns.")
            if key_fields:
                key = tuple(str(record.get(field, "")) for field in key_fields)
                if any(tuple(row.get(field, "") for field in key_fields) == key for row in reader):
                    return False
    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(record)
    return True


def display_value(value, unit=""):
    return "unavailable" if value is None else f"{value:g}{unit}"


def run_ingestion(raw_dir=RAW_DIR):
    raw_dir = Path(raw_dir)
    run_id = uuid4().hex
    # Independent calls: one API failure never prevents the other collector.
    collectors = (
        ("OpenWeather", "weather_raw.csv", fetch_openweather),
        ("AQICN", "air_quality_raw.csv", fetch_aqicn),
    )
    successful = 0
    stale = 0
    print("AgentWeather - live data collection")
    for name, filename, fetch in collectors:
        try:
            record = fetch()
            inserted = write_csv_record(raw_dir / filename, record, KEY_FIELDS)
            successful += 1
            stale += int(record["is_stale"])
            outcome = "SAVED" if inserted else "DUPLICATE SKIPPED"
            print(f"\n[PASS] {name}: {outcome}")
            print(f"  Source time (UTC): {record['observed_at']}")
            if name == "OpenWeather":
                print(f"  Temperature: {display_value(record['temperature_c'], ' C')}")
                print(f"  Humidity: {display_value(record['humidity_pct'], ' %')}")
                print(f"  Precipitation: {display_value(record['precipitation_mm'], ' mm / 1h')}")
                print(f"  Wind speed: {display_value(record['wind_speed_ms'], ' m/s')}")
                print(f"  Wind direction: {display_value(record['wind_direction_deg'], ' degrees')}")
                print("  UV index / rain probability: not supplied by this endpoint")
            else:
                print(f"  Station feed: {record['station_feed_id']}")
                print(f"  AQI: {display_value(record['aqi'])} ({record['aqi_scale']})")
            if record["is_stale"]:
                print("  [WARN] Reading is more than 3 hours old; do not treat as fresh.")
            if record.get("timestamp_basis") == "configured_station_timezone_assumed":
                print("  [WARN] Station time had no offset; configured city timezone assumed.")
        except Exception as exc:
            # Do not print arbitrary SDK/network errors that may contain credentials.
            message = str(exc) if isinstance(exc, (CollectorError, ConfigError)) else type(exc).__name__
            print(f"\n[FAIL] {name}: {message}")
            try:
                write_csv_record(raw_dir / "ingestion_failures.csv", {
                    "run_id": run_id,
                    "source": name,
                    "city": setting("CITY"),
                    "logged_at": utc_iso(utc_now()),
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "message": message,
                })
            except Exception as log_exc:
                print(f"  [WARN] Could not save failure log: {type(log_exc).__name__}")
    print(f"\nSources collected: {successful}/2; stale sources: {stale}")
    print(f"Private output directory: {raw_dir}")
    if successful == 2 and stale == 0:
        print("Live ingestion completed successfully.")
        return 0
    print("Ingestion incomplete or degraded. Review the messages above.")
    return 1


if __name__ == "__main__":
    sys.exit(run_ingestion())
