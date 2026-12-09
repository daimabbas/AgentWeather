"""OpenWeather Current Weather collector (metric units)."""

from datetime import datetime, timezone

from agentweather.config import location, required
from agentweather.collectors.common import (
    CollectorError, freshness, number, object_or_empty, request_json, utc_now,
)


URL = "https://api.openweathermap.org/data/2.5/weather"


def precipitation_component(payload, name):
    # OpenWeather documents absent phenomena as not occurring. An absent
    # rain/snow object is zero; a present object with an unavailable 1h
    # field is unknown, not zero. Never divide a 3h total into an hourly value.
    if name not in payload:
        return 0.0
    return number(object_or_empty(payload[name]).get("1h"), minimum=0)


def fetch_openweather():
    city, lat, lon, _ = location()
    data = request_json(URL, {
        "lat": lat,
        "lon": lon,
        "appid": required("OPENWEATHER_API_KEY"),
        "units": "metric",
    })

    main = object_or_empty(data.get("main"))
    wind = object_or_empty(data.get("wind"))
    coord = object_or_empty(data.get("coord"))
    temp = number(main.get("temp"), minimum=-100, maximum=70)
    humidity = number(main.get("humidity"), minimum=0, maximum=100)
    speed = number(wind.get("speed"), minimum=0)
    if temp is None or humidity is None or speed is None:
        raise CollectorError("Required temperature, humidity or wind speed is missing/invalid.")

    direction = number(wind.get("deg"), minimum=0, maximum=360)
    if direction is not None:
        direction %= 360
    timestamp = number(data.get("dt"), minimum=0)
    try:
        if timestamp is None:
            raise ValueError
        observed_at = datetime.fromtimestamp(timestamp, tz=timezone.utc)
    except (ValueError, OverflowError, OSError):
        raise CollectorError("OpenWeather calculation timestamp is missing/invalid.") from None

    rain = precipitation_component(data, "rain")
    snow = precipitation_component(data, "snow")
    precipitation = rain + snow if rain is not None and snow is not None else None
    weather = data.get("weather")
    condition = object_or_empty(weather[0]) if isinstance(weather, list) and weather else {}
    ingested_at = utc_now()

    return {
        "city": city,
        "source": "openweather",
        # Current Weather is a coordinate-level estimate, not a named sensor.
        "station_id": f"location:{lat:.6f},{lon:.6f}",
        "provider_location_id": data.get("id"),
        "provider_location_name": data.get("name"),
        "data_kind": "provider_current_weather_estimate",
        "latitude": lat,
        "longitude": lon,
        "provider_latitude": number(coord.get("lat"), -90, 90),
        "provider_longitude": number(coord.get("lon"), -180, 180),
        "source_timestamp_unix": timestamp,
        **freshness(observed_at, ingested_at),
        "temperature_c": temp,
        "feels_like_c": number(main.get("feels_like")),
        "humidity_pct": humidity,
        "pressure_hpa": number(main.get("pressure"), minimum=0),
        "wind_speed_ms": speed,
        "wind_direction_deg": direction,
        "wind_gust_ms": number(wind.get("gust"), minimum=0),
        "rain_last_1h_mm": rain,
        "snow_last_1h_mm": snow,
        "precipitation_mm": precipitation,
        "rain_field_present": "rain" in data,
        "snow_field_present": "snow" in data,
        # Not available from the basic Current Weather endpoint.
        "rain_probability": None,
        "uv_index": None,
        "cloudiness_pct": number(object_or_empty(data.get("clouds")).get("all"), 0, 100),
        "visibility_m": number(data.get("visibility"), minimum=0),
        "weather_description": condition.get("description"),
    }
