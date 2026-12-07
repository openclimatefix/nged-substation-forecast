"""Sun, calendar, lead, and knot columns."""

from datetime import timedelta

import holidays
import numpy as np
import polars as pl
from pvlib import spa

from substation_demand_forecaster.bundle import CALENDAR_TIMEZONE, CalendarConfig
from substation_demand_forecaster.features._common import (
    _HAURWITZ_EXPONENT,
    _HAURWITZ_W_M2,
    _SPA_ATMOSPHERIC_REFRACTION_DEG,
    _SPA_DELTA_T_S,
    _SPA_PRESSURE_MBAR,
    _SPA_TEMPERATURE_C,
    SUN_OFFSET,
)
from substation_demand_forecaster.features._time import _series_of_microseconds


# Production computes the sun's position twice: here, with pvlib's SPA, and in
# `ml_core.features._radiation._half_hour_clear_sky`, with a NOAA approximation. Issue #1744
# (https://github.com/openclimatefix/nged-substation-forecast/issues/1744), under the v1.1 epic,
# tracks refactoring the two into one shared sun-position function.
def _solar_position(*, microseconds: np.ndarray, latitude: float, longitude: float) -> np.ndarray:
    """Return the apparent zenith and azimuth in degrees at UTC stamps, shape (2, n).

    The angles come from pvlib's solar position algorithm (SPA).
    """
    position = spa.solar_position(
        microseconds.astype(np.float64) / 1e6,
        latitude,
        longitude,
        0.0,
        _SPA_PRESSURE_MBAR,
        _SPA_TEMPERATURE_C,
        _SPA_DELTA_T_S,
        _SPA_ATMOSPHERIC_REFRACTION_DEG,
    )
    apparent_zenith, azimuth = position[0], position[4]
    return np.stack([apparent_zenith, azimuth])


def sun_columns(*, valid_microseconds: np.ndarray, latitude: float, longitude: float) -> np.ndarray:
    """Return `cos_zenith`, `sin_azimuth`, and `cos_azimuth` at each half-hour's midpoint.

    The angles are pvlib's SPA apparent zenith and azimuth, rounded to float32 before the
    trigonometry, as research's derived-column table stores them.

    Args:
        valid_microseconds: Period-ending UTC stamps in microseconds.
        latitude: Degrees north.
        longitude: Degrees east.

    Returns:
        Float64 (n, 3).
    """
    zenith, azimuth = _solar_position(
        microseconds=valid_microseconds - int(SUN_OFFSET / timedelta(microseconds=1)),
        latitude=latitude,
        longitude=longitude,
    )
    zenith = np.radians(zenith.astype(np.float32).astype(np.float64))
    azimuth = np.radians(azimuth.astype(np.float32).astype(np.float64))
    return np.stack([np.cos(zenith), np.sin(azimuth), np.cos(azimuth)], axis=1)


def clear_sky_w_m2(
    *, valid_microseconds: np.ndarray, latitude: float, longitude: float
) -> np.ndarray:
    """Return Haurwitz clear-sky irradiance at each half-hour's midpoint, 0 with the sun down."""
    zenith, _ = _solar_position(
        microseconds=valid_microseconds - int(SUN_OFFSET / timedelta(microseconds=1)),
        latitude=latitude,
        longitude=longitude,
    )
    cosine = np.cos(np.radians(zenith))
    safe = np.where(cosine > 0.0, cosine, 1.0)
    return np.where(cosine > 0.0, _HAURWITZ_W_M2 * safe * np.exp(_HAURWITZ_EXPONENT / safe), 0.0)


def _signed_days_to_nearest(*, days: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Return target minus day, in days, for the nearest target; a tie takes the earlier target."""
    gaps = (targets[None, :] - days[:, None]).astype("timedelta64[D]").astype(np.int64)
    return gaps[np.arange(len(days)), np.abs(gaps).argmin(axis=1)]


def _holiday_gaps(*, local_dates: np.ndarray, calendar: CalendarConfig) -> np.ndarray:
    """Return days to the nearest England bank holiday (clipped) and to Christmas (NaN far away).

    The holiday gap and the Christmas gap are each positive on the days before the holiday and
    negative on the days after it. The holiday calendar spans one year either side of the dates,
    which reaches every holiday within the clip.

    Args:
        local_dates: Europe/London dates, `datetime64[D]`.
        calendar: The bundle's clip constants.

    Returns:
        Float64 (n, 2).
    """
    years = local_dates.astype("datetime64[Y]").astype(np.int64) + 1970
    span = range(int(years.min()) - 1, int(years.max()) + 2)
    holiday_dates = np.array(
        sorted(holidays.country_holidays("GB", subdiv="ENG", years=span)), dtype="datetime64[D]"
    )
    christmas_dates = np.array([np.datetime64(f"{year}-12-25") for year in span])
    nearest = _signed_days_to_nearest(days=local_dates, targets=holiday_dates)
    christmas = _signed_days_to_nearest(days=local_dates, targets=christmas_dates)
    clip, christmas_clip = calendar.nearest_holiday_clip_days, calendar.christmas_clip_days
    return np.stack(
        [
            np.clip(nearest, -clip, clip).astype(np.float64),
            np.where(np.abs(christmas) <= christmas_clip, christmas, np.nan).astype(np.float64),
        ],
        axis=1,
    )


def calendar_columns(*, valid_microseconds: np.ndarray, calendar: CalendarConfig) -> np.ndarray:
    """Return the 18 `CALENDAR_COLUMNS` of period-ending UTC stamps.

    The local hour, weekday, and date come from the stamp itself in Europe/London. The lockdown
    flag compares the UTC stamp with the lockdown's first and last days.

    Args:
        valid_microseconds: Period-ending UTC stamps in microseconds.
        calendar: The bundle's holiday and lockdown constants.

    Returns:
        Float64 (n, 18).
    """
    stamps = _series_of_microseconds(valid_microseconds)
    local = stamps.dt.convert_time_zone(CALENDAR_TIMEZONE)
    hour = (local.dt.hour().cast(pl.Float64) + local.dt.minute().cast(pl.Float64) / 60.0).to_numpy()
    weekday = local.dt.weekday().to_numpy()
    first_microseconds = int(calendar.covid_first_day.timestamp() * 1_000_000)
    stop_microseconds = int((calendar.covid_last_day + timedelta(days=1)).timestamp() * 1_000_000)
    covid = (
        (valid_microseconds >= first_microseconds) & (valid_microseconds < stop_microseconds)
    ).astype(np.float64)
    local_dates = local.dt.date().to_numpy().astype("datetime64[D]")
    unique_dates, position = np.unique(local_dates, return_inverse=True)
    gaps = _holiday_gaps(local_dates=unique_dates, calendar=calendar)[position]
    # float32 rounding of the two day counts, as research's derived-column table stores them
    nearest = gaps[:, 0].astype(np.float32).astype(np.float64)
    christmas = gaps[:, 1].astype(np.float32).astype(np.float64)
    inside = np.isfinite(christmas)
    scaled = np.where(inside, christmas / calendar.christmas_clip_days, 0.0)
    columns = [
        np.sin(2 * np.pi * hour / 24.0),
        np.cos(2 * np.pi * hour / 24.0),
        np.sin(2 * np.pi * 2.0 * hour / 24.0),
        np.cos(2 * np.pi * 2.0 * hour / 24.0),
        *((weekday == day).astype(np.float64) for day in range(1, 8)),
        covid,
        inside.astype(np.float64),
        scaled,
        np.where(inside, 1.0 - np.abs(scaled), 0.0),
        (nearest == 0).astype(np.float64),
        nearest / calendar.nearest_holiday_clip_days,
        (np.abs(nearest) < calendar.nearest_holiday_clip_days).astype(np.float64),
    ]
    return np.stack(columns, axis=1)


def lead_columns(*, lead_hours: np.ndarray, lead_scale_hours: float) -> np.ndarray:
    """Return `lead` (lead over the scale) and `lead_sqrt`, float64 (n, 2)."""
    lead = lead_hours / lead_scale_hours
    return np.stack([lead, np.sqrt(np.clip(lead, 0, None))], axis=1)


def knot_position(*, valid_microseconds: np.ndarray, first_knot_month: str) -> np.ndarray:
    """Return months since the first knot month plus the fraction of the valid time's month.

    The position is not clamped to the knot range here; the forward pass clamps it, so a valid
    time after the last knot's month holds the last knot's offset.

    Args:
        valid_microseconds: Period-ending UTC stamps in microseconds.
        first_knot_month: `YYYY-MM` of knot 0.

    Returns:
        Float32 (n,).
    """
    t = valid_microseconds.astype("datetime64[us]")
    start = t.astype("datetime64[M]")
    lo = start.astype("datetime64[us]")
    hi = (start + np.timedelta64(1, "M")).astype("datetime64[us]")
    fraction = (t - lo) / (hi - lo)
    first = np.datetime64(first_knot_month, "M")
    return ((start - first).astype(np.float64) + fraction).astype(np.float32)
