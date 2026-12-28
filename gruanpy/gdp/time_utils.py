"""Time-zone and seasonal classification helpers for GRUAN GDP records."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from gruanpy.gdp.data_models import GDP

SITE_TIMEZONES: dict[str, str] = {
    "LIN": "Europe/Berlin",
    "HKO": "Asia/Hong_Kong",
    "LAU": "Pacific/Auckland",
    "POT": "Europe/Rome",
}


def _get_global_attr(gdp: GDP, attribute: str) -> str:
    """Return a single global attribute value from a GDP object."""
    attrs: pd.DataFrame | None = gdp.global_attrs
    if attrs is None or attrs.empty:
        raise KeyError(f"GDP global_attrs is missing or empty; cannot read '{attribute}'.")

    matches = attrs.loc[attrs["Attribute"] == attribute, "Value"]
    if matches.empty:
        raise KeyError(f"Attribute '{attribute}' not found in GDP global_attrs.")
    return str(matches.iloc[0])


def get_utc_time(gdp: GDP) -> str:
    """Return the scheduled/standard ISO-8601 UTC measurement timestamp."""
    return _get_global_attr(gdp, "g.Measurement.StandardTime")


def get_time_of_day(gdp: GDP) -> str:
    """Return the flight time-of-day label (e.g., daytime, nighttime, twilight)."""
    return _get_global_attr(gdp, "g.Measurement.TimeOfDay")


def to_local_time(utc_timestamp: str, site_key: str) -> datetime:
    """Convert an ISO-8601 UTC timestamp string to the local timezone of ``site_key``."""
    if site_key not in SITE_TIMEZONES:
        raise KeyError(f"Unknown site_key '{site_key}'. Expected one of {sorted(SITE_TIMEZONES)}.")

    tz = ZoneInfo(SITE_TIMEZONES[site_key])
    normalized = utc_timestamp.replace("Z", "+00:00") if utc_timestamp.endswith("Z") else utc_timestamp
    utc_dt = datetime.fromisoformat(normalized)
    return utc_dt.astimezone(tz)


def classify_season(dt: datetime, site_key: str) -> str:
    """Classify a datetime into a meteorological season accounting for hemisphere."""
    month = dt.month

    if site_key == "LAU":  # Southern Hemisphere
        if month in (12, 1, 2):
            return "summer"
        if month in (3, 4, 5):
            return "autumn"
        if month in (6, 7, 8):
            return "winter"
        return "spring"

    # Northern Hemisphere
    if month in (12, 1, 2):
        return "winter"
    if month in (3, 4, 5):
        return "spring"
    if month in (6, 7, 8):
        return "summer"
    return "autumn"