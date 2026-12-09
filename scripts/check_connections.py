# Implementation will be added in the next project steps.
"""Check each service separately without printing credentials."""

import contextlib
import io
import json
import logging
import math
import re
import subprocess
import sys
from urllib.parse import quote

from agentweather.config import (
    ConfigError,
    FORECAST_OUTPUTS,
    PROJECT_ROOT,
    location,
    required,
    setting,
)


class CheckError(Exception):
    """Contains only a controlled message, never a raw API exception."""


def redact(text):
    """Remove configured secrets from any displayed message."""
    text = str(text)

    for name in (
        "OPENWEATHER_API_KEY",
        "AQICN_TOKEN",
        "HOPSWORKS_API_KEY",
        "GROQ_API_KEY",
    ):
        secret = setting(name)

        if secret:
            text = text.replace(secret, "[REDACTED]")
            text = text.replace(
                quote(secret, safe=""),
                "[REDACTED]",
            )

    return "".join(c for c in text if c.isprintable())


def get_json(url, **kwargs):
    """Request JSON and return controlled errors without exposing URLs."""
    import requests

    try:
        response = requests.get(
            url,
            timeout=(10, 25),
            allow_redirects=False,
            **kwargs,
        )
    except requests.exceptions.Timeout:
        raise CheckError(
            "Request timed out. Try again shortly."
        ) from None
    except requests.exceptions.RequestException:
        raise CheckError(
            "Connection failed. Check internet, DNS, or TLS."
        ) from None

    if response.status_code != 200:
        messages = {
            401: (
                "Authentication rejected. "
                "Check the key and its activation."
            ),
            403: (
                "Access denied. "
                "Check the account plan or permissions."
            ),
            404: "Requested resource was not found.",
            429: "Rate limit reached. Wait before retrying.",
        }

        detail = messages.get(
            response.status_code,
            "Service request failed.",
        )

        raise CheckError(
            f"HTTP {response.status_code}. {detail}"
        )

    try:
        data = response.json()
    except ValueError:
        raise CheckError(
            "Service returned an invalid JSON response."
        ) from None

    if not isinstance(data, dict):
        raise CheckError("Unexpected response format.")

    return data


def finite_number(value):
    try:
        return (
            not isinstance(value, bool)
            and math.isfinite(float(value))
        )
    except (TypeError, ValueError, OverflowError):
        return False


def check_openweather():
    key = required("OPENWEATHER_API_KEY")
    _, lat, lon, _ = location()

    data = get_json(
        "https://api.openweathermap.org/data/2.5/weather",
        params={
            "lat": lat,
            "lon": lon,
            "appid": key,
            "units": "metric",
        },
    )

    values = (
        data.get("main", {}).get("temp"),
        data.get("main", {}).get("humidity"),
        data.get("wind", {}).get("speed"),
        data.get("dt"),
    )

    if not all(finite_number(value) for value in values):
        raise CheckError(
            "Connected, but expected current-weather fields are missing."
        )

    return (
        "PASS",
        "Current weather, humidity, wind, and timestamp received.",
    )


def check_aqicn():
    token = required("AQICN_TOKEN")
    _, lat, lon, _ = location()
    station = setting("AQICN_STATION_ID")

    if station:
        if re.fullmatch(r"@?[0-9]+", station):
            feed = "@" + station.lstrip("@")
        elif re.fullmatch(r"A[0-9]+", station):
            feed = station
        else:
            raise ConfigError(
                "AQICN_STATION_ID must be a station ID, not a URL."
            )
    else:
        # Discover a candidate station using the configured coordinates.
        feed = f"geo:{lat};{lon}"

    payload = get_json(
        f"https://api.waqi.info/feed/{feed}/",
        params={"token": token},
    )

    if (
        payload.get("status") != "ok"
        or not isinstance(payload.get("data"), dict)
    ):
        raise CheckError(
            "AQICN returned an API error. Check token and station."
        )

    data = payload["data"]
    station_id = data.get("idx")
    city = data.get("city", {})
    name = city.get("name", "Name unavailable")
    coordinates = city.get("geo", [])

    details = (
        f"Station: {name}; "
        f"ID: {station_id}; "
        f"coordinates: {coordinates}."
    )

    if not station:
        return (
            "WARN",
            f"API connected. {details} "
            "Verify this location, then set "
            "AQICN_STATION_ID in .env and run again.",
        )

    if station.lstrip("@").isdigit():
        if str(station_id) != station.lstrip("@"):
            raise CheckError(
                "Returned station ID does not match the configured ID."
            )

    if not finite_number(data.get("aqi")):
        return (
            "WARN",
            f"API connected, but the AQI reading is unavailable. {details}",
        )

    return "PASS", f"AQI feed received. {details}"


def check_hopsworks():
    import os
    import hopsworks

    project_name = required("HOPSWORKS_PROJECT")
    key = required("HOPSWORKS_API_KEY")
    host = setting("HOPSWORKS_HOST")

    options = {
        "project": project_name,
        "api_key_value": key,
        "engine": "python",
        "hostname_verification": True,
    }

    if host:
        if "://" in host or "/" in host:
            raise ConfigError(
                "HOPSWORKS_HOST must be a hostname, "
                "without https:// or a path."
            )

        options["host"] = host
    else:
        os.environ.pop("HOPSWORKS_HOST", None)

    project = hopsworks.login(**options)

    feature_store = project.get_feature_store()
    groups = feature_store.get_feature_groups()

    registry = project.get_model_registry()

    if registry is None:
        raise CheckError(
            "Model Registry connection did not return a registry."
        )

    return (
        "PASS",
        f"Feature Store metadata readable ({len(groups)} groups); "
        "Model Registry connection succeeded.",
    )

def check_groq():
    key = required("GROQ_API_KEY")

    data = get_json(
        "https://api.groq.com/openai/v1/models",
        headers={
            "Authorization": f"Bearer {key}",
        },
    )

    rows = data.get("data")

    if not isinstance(rows, list):
        raise CheckError(
            "Unexpected response from the models endpoint."
        )

    available = {
        row.get("id")
        for row in rows
        if (
            isinstance(row, dict)
            and isinstance(row.get("id"), str)
        )
    }

    model = setting("GROQ_MODEL")

    if not model:
        return (
            "WARN",
            "Authentication succeeded. Set GROQ_MODEL "
            "to a chat model from your Groq console.",
        )

    if model not in available:
        raise CheckError(
            "Configured GROQ_MODEL is not listed. "
            "Choose an available chat model."
        )

    return (
        "PASS",
        "Authenticated; configured model is listed. "
        "Generation is not tested.",
    )


CHECKS = {
    "OpenWeather": check_openweather,
    "AQICN": check_aqicn,
    "Hopsworks": check_hopsworks,
    "Groq": check_groq,
}


def run_check(name):
    # SDK errors and logs can contain URLs or credentials.
    old_logging_level = logging.root.manager.disable

    with (
        contextlib.redirect_stdout(io.StringIO()),
        contextlib.redirect_stderr(io.StringIO()),
    ):
        logging.disable(logging.CRITICAL)

        try:
            status, message = CHECKS[name]()
        except ConfigError as exc:
            status, message = "SKIP", str(exc)
        except CheckError as exc:
            status, message = "FAIL", str(exc)
        except ImportError:
            status = "FAIL"
            message = (
                "A dependency is missing or incompatible. "
                "Check the installed packages."
            )
        except Exception as exc:
            from pathlib import Path
            from traceback import walk_tb

            status = "FAIL"
            details = [type(exc).__name__]

            # Extract only the variable name, not the full error message.
            if isinstance(exc, UnboundLocalError):
                match = re.search(
                    r"\blocal variable '([A-Za-z_][A-Za-z0-9_]*)'",
                    str(exc),
                )
                if match:
                    details.append(f"variable={match.group(1)}")

            # Report only the previous exception's type.
            cause = exc.__cause__ or exc.__context__
            if cause is not None:
                details.append(f"cause={type(cause).__name__}")

            # Report filenames, line numbers, and function names.
            frames = list(walk_tb(exc.__traceback__))[-5:]
            details.extend(
                f"{Path(frame.f_code.co_filename).name}:{line}:"
                f"{frame.f_code.co_name}"
                for frame, line in frames
            )

            message = " | ".join(details)
        finally:
            logging.disable(old_logging_level)

    return {
        "status": status,
        "message": redact(message),
    }


def main():
    # A worker checks one service in an isolated process.
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        if sys.argv[2] not in CHECKS:
            return 2

        print(json.dumps(run_check(sys.argv[2])))
        return 0

    print("AgentWeather connection checks", flush=True)

    config_ok = True

    try:
        city, _, _, timezone_name = location()

        print(
            redact(
                f"[PASS] Configuration: {city}; "
                f"{timezone_name}; "
                f"{len(FORECAST_OUTPUTS)} outputs."
            )
        )
    except ConfigError as exc:
        config_ok = False
        print(redact(f"[FAIL] Configuration: {exc}"))

    results = []

    for name in CHECKS:
        print(f"\nChecking {name}...", flush=True)

        try:
            # Credentials remain in the inherited environment.
            # They are not passed as command-line arguments.
            process = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.check_connections",
                    "--worker",
                    name,
                ],
                cwd=PROJECT_ROOT,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120 if name == "Hopsworks" else 50,
            )

            if process.returncode != 0:
                raise ValueError("Worker failed")

            result = json.loads(process.stdout)

            if result["status"] not in {
                "PASS", "FAIL", "WARN", "SKIP"
            }:
                raise ValueError("Invalid result")

        except subprocess.TimeoutExpired:
            result = {
                "status": "FAIL",
                "message": (
                    "Check timed out. "
                    "The other checks will continue."
                ),
            }
        except (OSError, ValueError, KeyError, TypeError):
            result = {
                "status": "FAIL",
                "message": (
                    "Check could not finish. "
                    "Check the installation. Raw output hidden."
                ),
            }

        results.append(result)

        print(
            redact(
                f"[{result['status']}] "
                f"{name}: {result['message']}"
            ),
            flush=True,
        )

    passed = sum(
        item["status"] == "PASS"
        for item in results
    )

    print(f"\nServices passed: {passed}/{len(CHECKS)}")

    if config_ok and passed == len(CHECKS):
        print("Configuration and connection checks passed.")
        return 0

    print("Resolve FAIL, WARN, or SKIP items and run again.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())