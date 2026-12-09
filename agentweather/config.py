"""AgentWeather configuration. Keep credentials in environment variables."""

import math
import os
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Local .env values are loaded without replacing cloud environment variables.
load_dotenv(
    PROJECT_ROOT / ".env",
    override=False,
    encoding="utf-8-sig",
)


# Internal units. Convert rain probability to percent for the dashboard.
FORECAST_OUTPUTS = {
    "aqi": "US AQI",
    "temperature_c": "deg C",
    "precipitation_mm": "mm during the forecast hour",
    "rain_probability": "fraction from 0 to 1",
    "humidity_pct": "%",
    "uv_index": "UV Index",
    "wind_speed_ms": "m/s",
    "wind_direction_deg": "degrees from 0 to less than 360",
}


PLACEHOLDERS = {
    "replace_locally",
    "your_project_name",
    "select_a_verified_station",
    "an_available_model_from_your_account",
}


class ConfigError(Exception):
    """Contains only a safe, user-facing configuration message."""


def setting(name, default=""):
    value = os.getenv(name, default).strip()
    return "" if value.lower() in PLACEHOLDERS else value


def required(name):
    value = setting(name)

    if not value:
        raise ConfigError(
            f"{name} is empty or still contains a placeholder."
        )

    return value


def location():
    city = required("CITY")

    try:
        lat = float(required("LATITUDE"))
        lon = float(required("LONGITUDE"))
    except ValueError:
        raise ConfigError(
            "LATITUDE and LONGITUDE must be numbers."
        ) from None

    if not math.isfinite(lat) or not -90 <= lat <= 90:
        raise ConfigError(
            "LATITUDE must be a finite number between -90 and 90."
        )

    if not math.isfinite(lon) or not -180 <= lon <= 180:
        raise ConfigError(
            "LONGITUDE must be a finite number between -180 and 180."
        )

    timezone_name = required("CITY_TIMEZONE")

    try:
        ZoneInfo(timezone_name)
    except (ZoneInfoNotFoundError, ValueError):
        raise ConfigError(
            "CITY_TIMEZONE is invalid or tzdata is missing."
        ) from None

    return city, lat, lon, timezone_name