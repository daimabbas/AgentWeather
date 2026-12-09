"""Small, shared helpers for the live data collectors."""

from datetime import datetime, timezone
import math
import time

import requests


class CollectorError(Exception):
    """A controlled error safe to display and write to a log."""


def utc_now():
    return datetime.now(timezone.utc)


def utc_iso(value):
    return value.astimezone(timezone.utc).isoformat(timespec="seconds")


def number(value, minimum=None, maximum=None):
    """Return a valid float or None; never substitute a fake zero."""
    if isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(value):
        return None
    if minimum is not None and value < minimum:
        return None
    if maximum is not None and value > maximum:
        return None
    return value


def object_or_empty(value):
    return value if isinstance(value, dict) else {}


def request_json(url, params, attempts=3):
    """Retry temporary failures. Do not expose raw request URLs or keys."""
    for attempt in range(attempts):
        try:
            response = requests.get(
                url, params=params, timeout=(10, 25), allow_redirects=False
            )
        except (requests.Timeout, requests.ConnectionError):
            if attempt + 1 < attempts:
                time.sleep(2 ** attempt)
                continue
            raise CollectorError("Network connection or request timeout.") from None
        except requests.RequestException:
            raise CollectorError("HTTP request failed.") from None

        status = response.status_code
        if status in (500, 502, 503, 504) and attempt + 1 < attempts:
            time.sleep(2 ** attempt)
            continue
        if status != 200:
            hint = {
                401: "Check the API key and its activation.",
                403: "Check access permissions and API plan.",
                404: "Check the resource or station ID.",
                429: "Rate limit reached; retry later.",
            }.get(status, "Provider request failed.")
            raise CollectorError(f"HTTP {status}. {hint}")
        try:
            result = response.json()
        except ValueError:
            raise CollectorError("Provider returned invalid JSON.") from None
        if not isinstance(result, dict):
            raise CollectorError("Provider returned an unexpected JSON structure.")
        return result
    raise CollectorError("Request retries exhausted.")


def freshness(observed_at, ingested_at):
    """Project quality flags, not provider guarantees."""
    age_hours = (ingested_at - observed_at).total_seconds() / 3600
    if age_hours < -10 / 60:
        raise CollectorError("Observation timestamp is unexpectedly in the future.")
    return {
        "observed_at": utc_iso(observed_at),
        "ingested_at": utc_iso(ingested_at),
        "age_hours": round(age_hours, 3),
        "is_stale": age_hours > 3,
    }
