"""Open-Meteo historical inputs for the initial, model-based training dataset.

Uses the existing Step 7 request, number and UTC helpers. Never uses a live
AQICN feed to invent past station readings.
"""
from datetime import datetime, timedelta, timezone

from agentweather.config import location
from agentweather.collectors.common import CollectorError, number, request_json, utc_iso, utc_now

WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

# API name: (local column, min, max)
WEATHER_FIELDS = {
    "temperature_2m": ("temperature_c", -100, 70),
    "relative_humidity_2m": ("humidity_pct", 0, 100),
    "precipitation": ("precipitation_mm", 0, None),
    "rain": ("rain_last_1h_mm", 0, None),
    "wind_speed_10m": ("wind_speed_ms", 0, None),
    "wind_direction_10m": ("wind_direction_deg", 0, 360),
    "pressure_msl": ("pressure_hpa", 0, None),
    "cloud_cover": ("cloudiness_pct", 0, 100),
}
AIR_FIELDS = {
    "us_aqi": ("aqi", 0, None),
    "uv_index": ("uv_index", 0, None),
    "pm2_5": ("pm25_ug_m3", 0, None),
    "pm10": ("pm10_ug_m3", 0, None),
    "carbon_monoxide": ("co_ug_m3", 0, None),
    "nitrogen_dioxide": ("no2_ug_m3", 0, None),
    "sulphur_dioxide": ("so2_ug_m3", 0, None),
    "ozone": ("o3_ug_m3", 0, None),
}


def hourly_times(start, end):
    """Inclusive UTC calendar dates, each containing 24 hourly timestamps."""
    stamp = datetime.combine(start, datetime.min.time(), tzinfo=timezone.utc)
    for offset in range(((end - start).days + 1) * 24):
        yield utc_iso(stamp + timedelta(hours=offset))


def parse_hour(value):
    if not isinstance(value, str):
        raise CollectorError("Historical provider returned a non-text timestamp.")
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise CollectorError("Historical provider returned an invalid timestamp.") from None
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    stamp = stamp.astimezone(timezone.utc)
    if stamp.minute or stamp.second or stamp.microsecond:
        raise CollectorError("Historical provider did not return exact hourly timestamps.")
    return utc_iso(stamp)


def parse_hourly(payload, fields, start, end, *, city, lat, lon, kind, source):
    """Validate response structure, times and units; preserve real null values."""
    if payload.get("error"):
        raise CollectorError("Historical provider reported an API error.")
    if payload.get("utc_offset_seconds") != 0:
        raise CollectorError("Historical response timezone is not UTC.")
    hourly = payload.get("hourly")
    units = payload.get("hourly_units")
    if not isinstance(hourly, dict) or not isinstance(units, dict):
        raise CollectorError("Historical response is missing hourly data or units.")
    times = hourly.get("time")
    if not isinstance(times, list) or not times:
        raise CollectorError("Historical response contains no timestamps.")
    for name in fields:
        if not isinstance(hourly.get(name), list) or len(hourly[name]) != len(times):
            raise CollectorError(f"Historical field {name} missing or length mismatch.")
        if name not in units:
            raise CollectorError(f"Historical field {name} missing unit metadata.")
    # We request Celsius, mm and m/s explicitly; reject inconsistent response units.
    expected_units = {"temperature_2m": "°C", "relative_humidity_2m": "%",
                      "precipitation": "mm", "rain": "mm", "wind_speed_10m": "m/s",
                      "wind_direction_10m": "°", "pressure_msl": "hPa", "cloud_cover": "%"}
    for name, expected in expected_units.items():
        if name in fields and units[name] != expected:
            raise CollectorError(f"Unexpected unit for historical field {name}.")
    for name in ("pm2_5", "pm10", "carbon_monoxide", "nitrogen_dioxide", "sulphur_dioxide", "ozone"):
        if name in fields and str(units[name]).replace("μ", "µ") not in ("µg/m³", "µg/m3"):
            raise CollectorError(f"Unexpected concentration unit for {name}.")

    wanted = set(hourly_times(start, end))
    seen = set()
    records = []
    downloaded_at = utc_iso(utc_now())
    for i, raw_time in enumerate(times):
        stamp = parse_hour(raw_time)
        if stamp not in wanted:
            # Air quality requests include one preceding day for AQI context.
            continue
        if stamp in seen:
            raise CollectorError("Provider returned duplicate historical timestamps.")
        seen.add(stamp)
        row = {
            "city": city, "source": source,
            "station_id": f"location:{lat:.6f},{lon:.6f}",
            "data_kind": kind,
            "latitude": lat, "longitude": lon,
            "provider_latitude": number(payload.get("latitude"), -90, 90),
            "provider_longitude": number(payload.get("longitude"), -180, 180),
            "observed_at": stamp,  # Valid time of a model estimate, not a sensor time.
            "ingested_at": downloaded_at,
        }
        for remote, (local, low, high) in fields.items():
            value = number(hourly[remote][i], low, high)
            if local == "wind_direction_deg" and value is not None:
                value %= 360
            row[local] = value
        if source == "open_meteo_era5":
            row["precipitation_period"] = "preceding_1h_ending_at_observed_at"
            row["attribution"] = "Open-Meteo; Copernicus Climate Change Service ERA5 (ECMWF)"
        else:
            row["aqi_scale"] = "Open-Meteo US EPA-based AQI"
            row["attribution"] = "Open-Meteo; Copernicus Atmosphere Monitoring Service (CAMS Global)"
        records.append(row)
    if not records:
        raise CollectorError("No historical records fell inside the requested date range.")
    return sorted(records, key=lambda row: row["observed_at"])


def fetch_historical_weather(start, end):
    city, lat, lon, _ = location()
    params = {"latitude": lat, "longitude": lon,
              "start_date": start.isoformat(), "end_date": end.isoformat(),
              "hourly": ",".join(WEATHER_FIELDS), "models": "era5",
              "timezone": "GMT", "temperature_unit": "celsius",
              "wind_speed_unit": "ms", "precipitation_unit": "mm"}
    data = request_json(WEATHER_URL, params)
    return parse_hourly(data, WEATHER_FIELDS, start, end, city=city, lat=lat, lon=lon,
                        kind="historical_reanalysis_estimate", source="open_meteo_era5")


def fetch_historical_air(start, end):
    city, lat, lon, _ = location()
    params = {"latitude": lat, "longitude": lon,
              "start_date": (start - timedelta(days=1)).isoformat(),
              "end_date": end.isoformat(), "hourly": ",".join(AIR_FIELDS),
              "domains": "cams_global", "timezone": "GMT"}
    data = request_json(AIR_URL, params)
    return parse_hourly(data, AIR_FIELDS, start, end, city=city, lat=lat, lon=lon,
                        kind="historical_archived_model_estimate", source="open_meteo_cams_global")
