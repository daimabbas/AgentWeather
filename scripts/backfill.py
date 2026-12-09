"""Download historical estimates in batches; no API keys or ML required."""
import argparse
import csv
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import sys
import tempfile
from uuid import uuid4

from agentweather.config import ConfigError, PROJECT_ROOT, location
from agentweather.collectors.common import CollectorError, utc_iso, utc_now
from agentweather.collectors.historical import (
    fetch_historical_weather, fetch_historical_air, hourly_times,
)

RAW_DIR = PROJECT_ROOT / "data" / "raw"
KEYS = ("city", "source", "station_id", "observed_at")
# This intentionally leaves the probability target to modelling. Rain occurrence
# will be derived from rain_last_1h_mm in the later target-generation pipeline.
REQUIRED = {"weather": ("temperature_c", "humidity_pct", "precipitation_mm",
                        "rain_last_1h_mm", "wind_speed_ms", "wind_direction_deg"),
            "air": ("aqi", "uv_index")}


def date_arg(text):
    try:
        return date.fromisoformat(text)
    except ValueError:
        raise argparse.ArgumentTypeError("Use YYYY-MM-DD dates.") from None


def resolve_dates(args, today=None):
    today = today or datetime.now(timezone.utc).date()
    # ERA5 generally arrives 5 days late. Give it two additional days.
    latest = today - timedelta(days=7)
    if (args.start is None) != (args.end is None):
        raise ValueError("Provide both --start and --end, or use --days.")
    if args.start is not None and args.days is not None:
        raise ValueError("Use either --days or explicit dates, not both.")
    if args.start is None:
        days = 7 if args.days is None else args.days
        if not 1 <= days <= 366:
            raise ValueError("--days must be between 1 and 366.")
        return latest - timedelta(days=days - 1), latest
    if args.end < args.start or args.end > latest:
        raise ValueError(f"End must be on/after start and no later than {latest} (ERA5 delay).")
    if (args.end - args.start).days >= 366:
        raise ValueError("Limit each backfill to 366 days.")
    # Air API documents CAMS global availability from August 2022.
    if args.start < date(2022, 8, 2):
        raise ValueError("Use dates from August 2, 2022 onward for CAMS Global context.")
    return args.start, args.end


def batches(start, end, size=31):
    while start <= end:
        stop = min(end, start + timedelta(days=size - 1))
        yield start, stop
        start = stop + timedelta(days=1)


def read_rows(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def record_key(row):
    return tuple(str(row[key]) for key in KEYS)


def upsert_csv(path, records):
    """Atomic replacement, retaining other periods. One local writer only."""
    if not records:
        return 0
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(records[0])
    old = read_rows(path)
    if old and set(old[0]) != set(columns):
        raise CollectorError("Historical CSV schema differs; back it up before changing columns.")
    if any(list(row) != columns for row in records):
        raise CollectorError("Historical records have inconsistent columns.")
    merged = {record_key(row): row for row in old}
    new = 0
    for row in records:
        key = record_key(row)
        if key not in merged:
            new += 1
        # Archive products can be revised. Replace with the newly downloaded row,
        # but never replace a complete row with a partially missing revision.
        previous = merged.get(key)
        metrics = REQUIRED["weather"] if row["source"] == "open_meteo_era5" else REQUIRED["air"]
        if previous and any(previous.get(m) not in (None, "") and row.get(m) is None for m in metrics):
            continue
        merged[key] = row
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                         dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(merged[k] for k in sorted(merged))
        temporary.replace(path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return new


def coverage(path, start, end, city, station_id, source, metrics):
    expected = set(hourly_times(start, end))
    rows = {r["observed_at"]: r for r in read_rows(path)
            if r.get("city") == city and r.get("source") == source
            and r.get("station_id") == station_id and r.get("observed_at") in expected}
    counts = {metric: sum(r.get(metric) not in (None, "") for r in rows.values())
              for metric in metrics}
    return {"expected_hours": len(expected), "saved_hours": len(rows),
            "missing_hours": len(expected - rows.keys()), "non_null_hours": counts,
            "coverage_pct": {metric: round(100 * count / len(expected), 2)
                             for metric, count in counts.items()}}


def run_backfill(start, end, raw_dir=RAW_DIR):
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    city, lat, lon, _ = location()
    station_id = f"location:{lat:.6f},{lon:.6f}"
    run_id = uuid4().hex
    sources = (("weather", "weather_history.csv", "open_meteo_era5", fetch_historical_weather),
               ("air", "air_quality_history.csv", "open_meteo_cams_global", fetch_historical_air))
    failures = []
    print(f"AgentWeather - historical backfill for {city}")
    print(f"Requested UTC dates: {start} through {end} (inclusive)")
    print(f"Expected hours per source: {((end-start).days+1)*24}")
    for a, b in batches(start, end):
        for kind, filename, source, fetch in sources:
            try:
                rows = fetch(a, b)
                inserted = upsert_csv(raw_dir / filename, rows)
                print(f"[PASS] {source} {a} to {b}: {len(rows)} returned; {inserted} new rows.", flush=True)
            except Exception as exc:
                # Existing common helper returns safe errors; never print raw URLs or keys.
                message = str(exc) if isinstance(exc, (CollectorError, ConfigError)) else type(exc).__name__
                event = {"run_id": run_id, "city": city, "source": source,
                         "start_date": str(a), "end_date": str(b), "logged_at": utc_iso(utc_now()),
                         "error_type": type(exc).__name__, "message": message}
                failures.append(event)
                print(f"[FAIL] {source} {a} to {b}: {message}", flush=True)
                with (raw_dir / "backfill_failures.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(event) + "\n")
    report = {"run_id": run_id, "city": city, "start_date": str(start), "end_date": str(end),
              "created_at": utc_iso(utc_now()), "failed_batches": failures,
              "rain_probability": "not an observed value; train from rain occurrence later",
              "sources": {}}
    complete = not failures
    for kind, filename, source, _ in sources:
        result = coverage(raw_dir / filename, start, end, city, station_id, source, REQUIRED[kind])
        report["sources"][kind] = {"file": filename, "source": source, **result}
        print(f"\n{source}: {result['saved_hours']}/{result['expected_hours']} hourly rows")
        for metric, percent in result["coverage_pct"].items():
            print(f"  {metric}: {percent:.2f}% available")
        if result["missing_hours"] or any(n < result["expected_hours"] for n in result["non_null_hours"].values()):
            complete = False
    report["status"] = "complete" if complete else "incomplete"
    with (raw_dir / "backfill_coverage.json").open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(f"\nPrivate output directory: {raw_dir}")
    if complete:
        print("Historical backfill completed; all required historical series have values.")
        return 0
    print("Historical backfill incomplete. Review coverage and failure logs; no missing values were invented.")
    return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, help="Number of days ending 7 days before today (default: 7).")
    parser.add_argument("--start", type=date_arg)
    parser.add_argument("--end", type=date_arg)
    args = parser.parse_args()
    try:
        start, end = resolve_dates(args)
        return run_backfill(start, end)
    except (ValueError, ConfigError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
