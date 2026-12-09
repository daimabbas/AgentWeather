"""AQICN/WAQI station collector. Pollutant values are AQI subindices."""

from datetime import datetime, timezone
import json
import re
from zoneinfo import ZoneInfo

from agentweather.config import location, required
from agentweather.collectors.common import (
    CollectorError, freshness, number, object_or_empty, request_json, utc_now,
)


POLLUTANTS = ("pm25", "pm10", "o3", "no2", "so2", "co")


def station_feed(station):
    if re.fullmatch(r"A[0-9]+", station):
        # AQICN A-prefixed station feeds use negative numeric idx values,
        # as observed for the configured Karachi NED station.
        return station, -int(station[1:])
    if re.fullmatch(r"@?[0-9]+", station):
        return "@" + station.lstrip("@"), int(station.lstrip("@"))
    raise CollectorError("Set AQICN_STATION_ID to a verified station feed ID.")


def parse_station_time(value, city_timezone):
    """Prefer offset-bearing ISO or local time + provider offset; avoid time.v."""
    fields = object_or_empty(value)
    offset = str(fields.get("tz") or "").strip()
    for field in ("iso", "s"):
        raw = fields.get(field)
        if not isinstance(raw, str) or not raw.strip():
            continue
        text = raw.strip().replace("Z", "+00:00")
        try:
            stamp = datetime.fromisoformat(text)
            if stamp.tzinfo is not None:
                return stamp.astimezone(timezone.utc), raw, f"{field}_with_offset"
            if offset:
                stamp = datetime.fromisoformat(text + offset)
                if stamp.tzinfo is None:
                    continue
                return stamp.astimezone(timezone.utc), raw, f"{field}_plus_provider_tz"
            # Station is pinned to the configured city. Preserve this assumption.
            stamp = stamp.replace(tzinfo=ZoneInfo(city_timezone))
            return stamp.astimezone(timezone.utc), raw, "configured_station_timezone_assumed"
        except (ValueError, TypeError):
            continue
    raise CollectorError("AQICN observation timestamp is missing/invalid.")


def fetch_aqicn():
    city, _, _, city_timezone = location()
    feed, expected_idx = station_feed(required("AQICN_STATION_ID"))
    payload = request_json(f"https://api.waqi.info/feed/{feed}/", {
        "token": required("AQICN_TOKEN"),
    })
    if payload.get("status") != "ok" or not isinstance(payload.get("data"), dict):
        raise CollectorError("AQICN returned an API error; check station and token.")

    data = payload["data"]
    if str(data.get("idx")) != str(expected_idx):
        raise CollectorError("AQICN returned a different station ID from the configured feed.")
    aqi = number(data.get("aqi"), minimum=0)
    if aqi is None:
        raise CollectorError("The station does not currently have a valid AQI value.")

    station = object_or_empty(data.get("city"))
    geo = station.get("geo")
    if not isinstance(geo, (list, tuple)) or len(geo) < 2:
        geo = [None, None]
    stamp, source_time, time_basis = parse_station_time(data.get("time"), city_timezone)
    ingested_at = utc_now()
    iaqi = object_or_empty(data.get("iaqi"))
    sources = data.get("attributions")
    credits = [
        {"name": row.get("name"), "url": row.get("url")}
        for row in sources if isinstance(row, dict)
    ] if isinstance(sources, list) else []

    return {
        "city": city,
        "source": "aqicn",
        "station_id": str(expected_idx),
        "station_feed_id": feed,
        "station_name": station.get("name"),
        "station_url": station.get("url"),
        "data_kind": "provider_reported_station_aqi",
        "latitude": number(geo[0], -90, 90),
        "longitude": number(geo[1], -180, 180),
        "source_timestamp": source_time,
        "source_timezone": object_or_empty(data.get("time")).get("tz"),
        "timestamp_basis": time_basis,
        **freshness(stamp, ingested_at),
        "aqi": aqi,
        "aqi_scale": "WAQI US EPA-based AQI",
        "dominant_pollutant": data.get("dominentpol") or data.get("dominantpol"),
        **{f"{name}_aqi": number(object_or_empty(iaqi.get(name)).get("v"), minimum=0)
           for name in POLLUTANTS},
        "attribution": "World Air Quality Index Project (WAQI/AQICN)",
        "originating_agencies_json": json.dumps(credits, ensure_ascii=False),
    }
