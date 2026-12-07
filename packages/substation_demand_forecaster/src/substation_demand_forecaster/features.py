"""The 60 input columns of Primary substation neural net v1, from the ENS summary and the power.

Every rule here reproduces the research code the neural network was trained on, value for value:
the golden tests compare each column against the bundle's fixtures. Times are period-ending
half-hour stamps, counted as a half-hour index (half-hours since 00:00 UTC on 1 September 2019,
`HALF_HOUR_INDEX_START`). The native origin O is the initialisation time of the 00Z run of the
ECMWF ensemble (ENS) plus 9 hours, and one forecast holds the valid times from O + 30 minutes to
O + 339 hours.

The weather run is the ENS run whose forecast fills the weather and trailing-weather columns. On a
normal day the weather run is the day's 00Z run. When the day's run is missing, the weather run is
an older run. The input rows after that run's last valid time then take the training mean in every
weather and trailing-weather column. With no usable run at all, the weather run is `None` and every
weather and trailing-weather column takes the training mean. The lead, calendar, sun, and lag
columns are always keyed on the day's run.

The input matrix has five groups of columns:

- the 14 ENS means and standard deviations of the weather run at the valid time, precipitation as
  `log1p` of the value clipped at zero;
- 21 date-time columns (`sun_columns` and `calendar_columns`) and 2 lead columns;
- 8 lag columns (`lag_columns`): the day and week lag of cleaned power, at least 24 hours before
  O, each as a value, a missing flag, and an age code, then the two lags' half-hour indices, which
  pick each lag's expected-weather row (`build_expected_rows`);
- the knot position of the per-Primary offset (`knot_position`);
- 14 trailing-weather columns (`trailing_weather_columns`), trailing aggregates over a series
  that holds the analysis proxy (`analysis_proxy`) up to the weather run's native origin and the
  weather run after it.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Final

import holidays
import numpy as np
import polars as pl
from pvlib import spa
from weather_utils import NWP_ANALYSIS_MEMBER, select_analysis_proxy

from substation_demand_forecaster.bundle import (
    CALENDAR_TIMEZONE,
    HALF_HOUR_INDEX_START,
    HALF_HOUR_INDEX_STEP,
    INPUT_HORIZON,
    PUBLICATION_DELAY,
    SUMMARY_HORIZON,
    TRAILING_WEATHER_WINDOW_STEPS,
    Bundle,
    CalendarConfig,
    LagConfig,
)
from substation_demand_forecaster.ens_summary import SUMMARY_COLUMNS, WEATHER_VARIABLES

STEPS_PER_DAY: Final[int] = 48
HALF_HOUR_INDEX_START_MICROSECONDS: Final[int] = int(HALF_HOUR_INDEX_START.timestamp() * 1_000_000)
STEP_MICROSECONDS: Final[int] = int(HALF_HOUR_INDEX_STEP / timedelta(microseconds=1))
INPUT_STEPS: Final[int] = int(INPUT_HORIZON / HALF_HOUR_INDEX_STEP)
"""Input rows per Primary: 678 half-hours from O + 30 minutes to O + 339 hours."""
SUMMARY_STEPS: Final[int] = int(SUMMARY_HORIZON / HALF_HOUR_INDEX_STEP)
"""Summary rows per Primary and run: 702 half-hours from O + 30 minutes to O + 351 hours."""

ANALYSIS_PROXY_LEADS: Final[tuple[timedelta, timedelta]] = (
    timedelta(hours=9),
    timedelta(hours=33.5),
)
"""Leads after the 00Z initialisation, both exclusive, that the analysis proxy takes from each run.

The window is each run's first day after its own native origin, (O + 0 h, O + 24 h], so
consecutive daily runs' windows touch without overlapping.
"""

EXPECTED_WEATHER_DAYS: Final[tuple[int, int]] = (8, 1)
"""The expected-weather rows cover the half-hours in (O − 8 days, O − 1 day]."""

SUN_OFFSET: Final[timedelta] = timedelta(minutes=15)
"""The sun columns and the clear-sky irradiance are evaluated at the half-hour's midpoint."""

_SPA_PRESSURE_MBAR: Final[float] = 1013.25
_SPA_TEMPERATURE_C: Final[float] = 12.0
_SPA_ATMOSPHERIC_REFRACTION_DEG: Final[float] = 0.5667
_SPA_DELTA_T_S: Final[float] = 67.0
"""`pvlib.solarposition.get_solarposition`'s defaults at sea level, which research used.

`get_solarposition` passes no `delta_t`, so `spa_python` uses its fixed default of 67 seconds rather
than the year's estimate.
"""

_HAURWITZ_W_M2: Final[float] = 1098.0
_HAURWITZ_EXPONENT: Final[float] = -0.059

# nged-ml-research calls these 14 thermal-lag and solar-gain columns "B1".
TRAILING_WEATHER_COLUMNS: Final[tuple[str, ...]] = (
    "t_mean_3h", "t_mean_6h", "t_mean_24h", "t_change_3h", "t_change_6h", "t_min_day",
    "t_max_day", "t_cold_snap_days", "sw_mean_3h", "sw_mean_6h", "sw_mean_24h", "csi_change_3h",
    "cams_prev_day_mean", "cams_prev_day_csi",
)  # fmt: skip
CALENDAR_COLUMNS: Final[tuple[str, ...]] = (
    "sin_hour", "cos_hour", "sin_hour_2", "cos_hour_2", "dow_1", "dow_2", "dow_3", "dow_4",
    "dow_5", "dow_6", "dow_7", "covid", "christmas_inside", "christmas_days", "christmas_tent",
    "bank_holiday", "nearest_days", "nearest_inside",
)  # fmt: skip
SUN_COLUMNS: Final[tuple[str, ...]] = ("cos_zenith", "sin_azimuth", "cos_azimuth")
LEAD_COLUMNS: Final[tuple[str, ...]] = ("lead", "lead_sqrt")
LAG_COLUMNS: Final[tuple[str, ...]] = (
    "day_lag_value", "day_lag_missing", "day_lag_age",
    "week_lag_value", "week_lag_missing", "week_lag_age",
    "day_lag_half_hour_index", "week_lag_half_hour_index",
)  # fmt: skip
PRIMARY_SUBSTATION_NN_V1_COLUMNS: Final[tuple[str, ...]] = (
    *SUMMARY_COLUMNS, *SUN_COLUMNS, *CALENDAR_COLUMNS, *LEAD_COLUMNS, *LAG_COLUMNS,
    "knot_position", *TRAILING_WEATHER_COLUMNS,
)  # fmt: skip
"""The 60 columns this module builds, in the order `columns.json` of a bundle lists."""
N_LAG_FREE: Final[int] = 37
"""The first 37 columns, which share one float32 standardiser."""
_TRAILING_WEATHER_START: Final[int] = PRIMARY_SUBSTATION_NN_V1_COLUMNS.index(
    TRAILING_WEATHER_COLUMNS[0]
)
_TRAILING_WEATHER_FROM_TEMPERATURE: Final[tuple[int, ...]] = tuple(
    k for k, name in enumerate(TRAILING_WEATHER_COLUMNS) if name.startswith("t_")
)
"""Positions in `TRAILING_WEATHER_COLUMNS` of the columns computed from the temperature series."""
_TRAILING_WEATHER_FROM_SHORTWAVE: Final[tuple[int, ...]] = tuple(
    k for k, name in enumerate(TRAILING_WEATHER_COLUMNS) if name.startswith(("sw_", "csi_"))
)
"""Positions in `TRAILING_WEATHER_COLUMNS` of the columns computed from the shortwave series."""


@dataclass(frozen=True)
class InputMatrix:
    """The input rows of one forecast, raw and standardised."""

    keys: pl.DataFrame
    """One row per (Primary, valid half-hour), ordered by `primary_index` then `valid_time`:
    `primary_index` (Int64), `time_series_id` (Int32), `valid_time` (Datetime, UTC),
    `lead_hours` (Float64), and `target_half_hour_index` (Int64)."""
    raw: np.ndarray
    """Float32 (rows, 60). A lag's value is its power as a fraction of effective capacity, NaN
    when missing. Every other column of the lag block, the knot position, and the half-hour indices
    already hold the values the neural network reads."""
    standardised: np.ndarray
    """Float32 (rows, 60): what the neural network reads."""


@dataclass(frozen=True)
class ExpectedRows:
    """Each Primary's expected-weather row at every half-hour a lag can read."""

    primary_index: np.ndarray
    """Int64 (rows,)."""
    half_hour_index: np.ndarray
    """Int64 (rows,)."""
    run_init_time: np.ndarray
    """`datetime64[us]` (rows,): the 00Z initialisation of the ENS run behind the row; NaT where
    no run covers the half-hour."""
    raw: np.ndarray
    """Float32 (rows, 28): the 7 ENS means (precipitation through `log1p`) and the 21
    date-time columns of the half-hour; NaN where no run covers the half-hour."""
    standardised: np.ndarray
    """Float16 (rows, 28): standardised like the first 37 input columns, clipped, NaN as 0."""


# --- time helpers ---------------------------------------------------------------------------


def half_hour_index(microseconds: np.ndarray) -> np.ndarray:
    """Return research's half-hour index of UTC microsecond stamps (Int64)."""
    return ((microseconds - HALF_HOUR_INDEX_START_MICROSECONDS) // STEP_MICROSECONDS).astype(
        np.int64
    )


def _stamps_microseconds(half_hour_index: np.ndarray) -> np.ndarray:
    return HALF_HOUR_INDEX_START_MICROSECONDS + half_hour_index.astype(np.int64) * STEP_MICROSECONDS


def _series_of_microseconds(microseconds: np.ndarray) -> pl.Series:
    return pl.Series(microseconds).cast(pl.Datetime("us", "UTC"))


def native_origin(nwp_init_time: datetime) -> datetime:
    """Return the native origin of a 00Z ENS run: its initialisation time plus 9 hours."""
    return nwp_init_time + PUBLICATION_DELAY


def _origin_index(nwp_init_time: datetime) -> int:
    return int((native_origin(nwp_init_time) - HALF_HOUR_INDEX_START) / HALF_HOUR_INDEX_STEP)


def _stamp_microseconds(index: int) -> int:
    return HALF_HOUR_INDEX_START_MICROSECONDS + index * STEP_MICROSECONDS


# --- sun, calendar, lead, and knot columns --------------------------------------------------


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


# --- lags -----------------------------------------------------------------------------------


def lag_indices(
    *, target_index: np.ndarray, origin_index: np.ndarray, lags: LagConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Return the day and week lag half-hour indices of each target.

    The day lag is the latest same-half-hour-of-day reading at least `cap_steps` before the
    origin; the week lag the latest same-half-hour-of-week reading.
    """
    newest = origin_index - lags.cap_steps
    gap = target_index - newest
    day = target_index - STEPS_PER_DAY * np.ceil(gap / STEPS_PER_DAY).astype(np.int64)
    week = target_index - lags.week_steps * np.ceil(gap / lags.week_steps).astype(np.int64)
    return day, week


def lag_columns(
    *, power: np.ndarray, lag_index: np.ndarray, target_index: np.ndarray, which: int,
    bundle: Bundle,
) -> np.ndarray:  # fmt: skip
    """Return one lag's standardised value, missing flag, and age code, float32 (rows, 3).

    A missing lag (no cleaned reading, or a negative index) reads value 0, flag 1, and the largest
    age code, the encoding the neural network was trained with.

    Args:
        power: The lag's cleaned power as a fraction of effective capacity, NaN when missing.
        lag_index: The lag's half-hour index.
        target_index: The target's half-hour index.
        which: 0 for the day lag, 1 for the week lag.
        bundle: The bundle's lag rule and statistics.

    Returns:
        Float32 (rows, 3).
    """
    config = bundle.lags
    missing = ~np.isfinite(power) | (lag_index < 0)
    mean = np.float64(bundle.standardisers.lag_mean[which])
    std = max(np.float64(bundle.standardisers.lag_std[which]), np.float64(config.std_floor))
    z = np.clip((power.astype(np.float64) - mean) / std, -config.clip_sd, config.clip_sd)
    age = (target_index - lag_index) * 0.5 / config.age_scale_hours
    missing_age = (config.missing_age_code_day, config.missing_age_code_week)[which]
    out = np.zeros((len(power), 3), dtype=np.float32)
    out[:, 0] = np.where(missing, 0.0, z)
    out[:, 1] = missing
    out[:, 2] = np.where(missing, missing_age, age)
    return out


def _power_on_half_hour_window(
    *, cleaned_power: pl.DataFrame, bundle: Bundle, first: int, length: int
) -> np.ndarray:
    """Return each Primary's cleaned power over effective capacity on a half-hour window.

    Args:
        cleaned_power: `time_series_id`, `time`, and `power` of the cleaned readings.
        bundle: The bundle's Primaries and their effective capacities.
        first: The window's first half-hour index.
        length: The window's length in half-hours.

    Returns:
        Float32 (primaries, length), covering half-hour indices `first` to `first + length - 1`.
    """
    frame = (
        cleaned_power.select("time_series_id", "time", "power")
        .join(
            bundle.primaries.select("time_series_id", "primary_index", "effective_capacity_mw"),
            on="time_series_id",
            how="inner",
        )
        .with_columns(position=pl.col("time").dt.epoch("us"))
    )
    position = half_hour_index(frame["position"].to_numpy()) - first
    inside = (position >= 0) & (position < length)
    out = np.full((bundle.primaries.height, length), np.nan, dtype=np.float32)
    fraction = frame["power"].cast(pl.Float64) / frame["effective_capacity_mw"]
    out[frame["primary_index"].to_numpy()[inside], position[inside]] = fraction.to_numpy()[inside]
    return out


# --- trailing-weather columns ("B1" in nged-ml-research) ------------------------------


def trailing_mean(*, a: np.ndarray, n: int, at: np.ndarray) -> np.ndarray:
    """Return the mean of the finite values of `a` over the `n` steps ending at each position.

    A window holding no finite value gives 0, and a window reaching before the start of `a` uses
    what exists.
    """
    finite = np.isfinite(a)
    total = np.concatenate([[0.0], np.cumsum(np.where(finite, a, 0.0))])
    count = np.concatenate([[0], np.cumsum(finite)])
    start = np.maximum(at + 1 - n, 0)
    n_found = count[at + 1] - count[start]
    return (total[at + 1] - total[start]) / np.maximum(n_found, 1)


def trailing_weather_columns(
    *, temperature: np.ndarray, shortwave: np.ndarray, clear_sky: np.ndarray,
    local_date_codes: np.ndarray, at: np.ndarray, bundle: Bundle,
) -> np.ndarray:  # fmt: skip
    """Return the 14 `TRAILING_WEATHER_COLUMNS` at positions `at` of one Primary's window.

    The result is float64, shaped (len(at), 14).

    The window starts `lookback_steps` (12 days) before the native origin and holds the analysis
    proxy up to the origin and the day's run after it, with NaN where neither has a value. Every
    aggregate skips the NaN values: a trailing mean of no finite value is 0, a change across a NaN
    is 0, and a daily minimum or maximum of no finite value stays NaN, which the
    trailing-weather standardiser maps to 0. The two previous-day CAMS columns are 0, as the
    CAMS-free bundle (arm `drop`) was trained.

    Args:
        temperature: Mean 2 m temperature over the window, degrees C.
        shortwave: Mean shortwave irradiance over the window, W/m2.
        clear_sky: Haurwitz clear-sky irradiance over the window, W/m2.
        local_date_codes: The Europe/London date of the half-hour ending at each stamp, as days
            since 1970-01-01.
        at: Window positions of the forecast's valid times; each at least 12 steps in.
        bundle: The bundle's trailing-weather constants.

    Returns:
        Float64 (len(at), 14).
    """
    trailing_weather = bundle.trailing_weather
    positions = np.arange(len(temperature))
    out = np.zeros((len(at), len(TRAILING_WEATHER_COLUMNS)))
    for k, n_steps in enumerate(TRAILING_WEATHER_WINDOW_STEPS):
        out[:, k] = trailing_mean(a=temperature, n=n_steps, at=at)
        out[:, 8 + k] = trailing_mean(a=shortwave, n=n_steps, at=at)
    out[:, 3] = np.nan_to_num(temperature[at] - temperature[at - 6], nan=0.0)
    out[:, 4] = np.nan_to_num(temperature[at] - temperature[at - 12], nan=0.0)
    new_day = np.r_[False, local_date_codes[1:] != local_date_codes[:-1]]
    group_starts = np.flatnonzero(np.r_[True, new_day[1:]])
    group = np.cumsum(new_day)
    out[:, 5] = np.fmin.reduceat(temperature, group_starts)[group[at]]
    out[:, 6] = np.fmax.reduceat(temperature, group_starts)[group[at]]
    mean_24h = trailing_mean(a=temperature, n=STEPS_PER_DAY, at=positions)
    warm = np.nan_to_num(mean_24h, nan=-99.0) > trailing_weather.cold_snap_threshold_c
    last_warm = np.maximum.accumulate(np.where(warm, positions, -1))
    days = np.where(
        last_warm >= 0, (positions - last_warm) / STEPS_PER_DAY, trailing_weather.cold_snap_cap_days
    )
    out[:, 7] = np.minimum(days, trailing_weather.cold_snap_cap_days)[at]
    csi = np.where(
        (clear_sky > trailing_weather.min_clear_sky_w_m2) & np.isfinite(shortwave),
        np.clip(shortwave / np.maximum(clear_sky, 1.0), 0.0, trailing_weather.max_clear_sky_index),
        np.nan,
    )
    held = csi[np.maximum.accumulate(np.where(np.isfinite(csi), positions, 0))]
    out[:, 11] = np.nan_to_num(held[at] - held[at - 6], nan=0.0)
    return out


def analysis_proxy(summary: pl.LazyFrame) -> pl.LazyFrame:
    """Return the analysis proxy of the ENS mean temperature and shortwave.

    Each run contributes its leads inside `ANALYSIS_PROXY_LEADS`, and `select_analysis_proxy` keeps
    the freshest run with a value at each valid time.

    Args:
        summary: `summarise_runs`' output.

    Returns:
        One row per (`time_series_id`, `valid_time`): those two, `nwp_init_time`,
        `mean_temperature_2m`, and `mean_shortwave`.
    """
    lead = pl.col("valid_time") - pl.col("nwp_init_time")
    first_day = summary.filter(
        lead > ANALYSIS_PROXY_LEADS[0], lead < ANALYSIS_PROXY_LEADS[1]
    ).select(
        "nwp_init_time",
        "time_series_id",
        "valid_time",
        "mean_temperature_2m",
        "mean_shortwave",
        ensemble_member=pl.lit(NWP_ANALYSIS_MEMBER),
    )
    return select_analysis_proxy(
        first_day, group_key="time_series_id", init_time_col="nwp_init_time"
    )


def _values_on_half_hour_window(
    *, frame: pl.DataFrame, columns: tuple[str, ...], bundle: Bundle, first: int, length: int
) -> np.ndarray:
    """Return `columns` of a (`time_series_id`, `valid_time`) frame on a half-hour window.

    Args:
        frame: Rows keyed by `time_series_id` and `valid_time`.
        columns: The columns to place on the half-hour window.
        bundle: The bundle's Primaries.
        first: The window's first half-hour index.
        length: The window's length in half-hours.

    Returns:
        Float64 (len(columns), primaries, length).
    """
    joined = frame.join(
        bundle.primaries.select("time_series_id", "primary_index"), on="time_series_id"
    )
    position = half_hour_index(joined["valid_time"].dt.epoch("us").to_numpy()) - first
    inside = (position >= 0) & (position < length)
    primary = joined["primary_index"].to_numpy()[inside]
    out = np.full((len(columns), bundle.primaries.height, length), np.nan)
    for k, column in enumerate(columns):
        out[k, primary, position[inside]] = joined[column].cast(pl.Float64).to_numpy()[inside]
    return out


def _local_date_codes(*, valid_microseconds: np.ndarray) -> np.ndarray:
    """Return the Europe/London date of the half-hour ending at each stamp, as days since 1970."""
    starts = _series_of_microseconds(valid_microseconds - STEP_MICROSECONDS)
    return starts.dt.convert_time_zone(CALENDAR_TIMEZONE).dt.date().cast(pl.Int32).to_numpy()


def _weather_run(*, summary: pl.DataFrame, weather_init_time: datetime | None) -> pl.DataFrame:
    """Return the summary rows of the weather run, or no rows when there is no weather run."""
    if weather_init_time is None:
        return summary.clear()
    return summary.filter(pl.col("nwp_init_time") == weather_init_time)


def _run_trailing_weather(
    *,
    summary: pl.DataFrame,
    weather_init_time: datetime | None,
    origin_index: int,
    bundle: Bundle,
) -> np.ndarray:
    """Return the trailing-weather columns of every Primary at the day's 702 summary valid times.

    The trailing series holds the analysis proxy of the runs initialised before the weather run,
    then the weather run's own forecast after the weather run's native origin. An older
    weather run starts at its own, earlier native origin, because the history runs'
    analysis-proxy windows stop there.

    For each Primary, the trailing-weather columns computed from temperature are NaN, which
    standardises to the training mean, at the valid times after that Primary's last finite
    temperature in the weather run. The columns computed from shortwave follow the Primary's last
    finite shortwave in the same way, and the two CAMS columns are NaN past either last finite
    value. A Primary with no finite value of a variable in the weather run therefore gets NaN in
    that variable's columns at every valid time, and every trailing-weather column is NaN when
    there is no weather run. A trailing mean over a window with no finite value is 0, so without
    this rule an uncovered valid time would read as a 0 °C trailing temperature, and the
    cold-snap count would keep rising there.

    Args:
        summary: `summarise_runs`' output for the weather run and the runs before it.
        weather_init_time: The ENS run whose forecast fills the series after its native origin, or
            `None` when no run is usable.
        origin_index: The half-hour index of the day's native origin.
        bundle: The bundle's Primaries and trailing-weather constants.

    Returns:
        Float64 (primaries, SUMMARY_STEPS, 14).

    Raises:
        ValueError: If `weather_init_time` is not `None` and is not a run in `summary`.
    """
    shape = (bundle.primaries.height, SUMMARY_STEPS, len(TRAILING_WEATHER_COLUMNS))
    run = _weather_run(summary=summary, weather_init_time=weather_init_time)
    if weather_init_time is None:
        return np.full(shape, np.nan)
    if run.is_empty():
        # Reusable-package input validation: the asset takes the weather run from the summary.
        msg = f"weather_init_time {weather_init_time} is not a run in the summary"
        raise ValueError(msg)
    lookback = bundle.trailing_weather.lookback_steps
    first = origin_index - lookback
    length = lookback + 1 + SUMMARY_STEPS
    history = analysis_proxy(
        summary.lazy().filter(pl.col("nwp_init_time") < weather_init_time)
    ).collect()
    weather = ("mean_temperature_2m", "mean_shortwave")
    series = _values_on_half_hour_window(
        frame=history, columns=weather, bundle=bundle, first=first, length=length
    )
    forecast = _values_on_half_hour_window(
        frame=run, columns=weather, bundle=bundle, first=first, length=length
    )
    # A weather run 13 or 14 days old has its native origin before the window starts.
    start = max(_origin_index(weather_init_time) + 1 - first, 0)
    series[:, :, start:] = forecast[:, :, start:]
    window_microseconds = _stamps_microseconds(np.arange(first, first + length))
    local_dates = _local_date_codes(valid_microseconds=window_microseconds)
    at = np.arange(lookback + 1, length)
    out = np.zeros(shape)
    for primary in bundle.primaries.iter_rows(named=True):
        index = primary["primary_index"]
        clear = clear_sky_w_m2(
            valid_microseconds=window_microseconds,
            latitude=primary["latitude"],
            longitude=primary["longitude"],
        )
        out[index] = trailing_weather_columns(
            temperature=series[0, index],
            shortwave=series[1, index],
            clear_sky=clear,
            local_date_codes=local_dates,
            at=at,
            bundle=bundle,
        )
    beyond_temperature, beyond_shortwave = _beyond_last_finite(
        forecast=forecast, start=start, at=at
    )
    beyond_either = beyond_temperature | beyond_shortwave
    for k in range(len(TRAILING_WEATHER_COLUMNS)):
        if k in _TRAILING_WEATHER_FROM_TEMPERATURE:
            beyond = beyond_temperature
        elif k in _TRAILING_WEATHER_FROM_SHORTWAVE:
            beyond = beyond_shortwave
        else:
            beyond = beyond_either
        out[:, :, k] = np.where(beyond, np.nan, out[:, :, k])
    return out


def _beyond_last_finite(*, forecast: np.ndarray, start: int, at: np.ndarray) -> np.ndarray:
    """Mark the positions in `at` past each variable's last finite value, per Primary.

    Args:
        forecast: Float64 (variables, primaries, window): the weather run's values on the window.
        start: The first window position the weather run fills.
        at: Window positions to test.

    Returns:
        Bool (variables, primaries, len(at)). A variable with no finite value from `start`
        onwards counts as past its last finite value at every position.
    """
    finite = np.isfinite(forecast)
    finite[:, :, :start] = False
    reversed_first = np.argmax(finite[:, :, ::-1], axis=2)
    last = np.where(finite.any(axis=2), forecast.shape[2] - 1 - reversed_first, -1)
    return at[None, None, :] > last[:, :, None]


# --- expected-weather rows ------------------------------------------------------------------


def _date_time_columns(
    *, valid_microseconds: np.ndarray, latitude: float, longitude: float, bundle: Bundle
) -> np.ndarray:
    """Return the 21 date-time columns (sun, then calendar), float64 (n, 21)."""
    return np.concatenate(
        [
            sun_columns(
                valid_microseconds=valid_microseconds, latitude=latitude, longitude=longitude
            ),
            calendar_columns(valid_microseconds=valid_microseconds, calendar=bundle.calendar),
        ],
        axis=1,
    )


def _weather_columns(values: np.ndarray) -> np.ndarray:
    """Return the neural network's weather columns from summary values, precipitation via `log1p`.

    Args:
        values: Float64 (..., 7 or 14), in the order of `WEATHER_VARIABLES` (and again for the
            standard deviations).

    Returns:
        Float64, the shape of `values`.
    """
    out = values.copy()
    for k in range(values.shape[-1]):
        if WEATHER_VARIABLES[k % len(WEATHER_VARIABLES)] == "precipitation":
            out[..., k] = np.log1p(np.clip(values[..., k], 0, None))
    return out


def build_expected_rows(
    *, bundle: Bundle, summary: pl.DataFrame, nwp_init_time: datetime
) -> ExpectedRows:
    """Return every Primary's expected-weather row at each half-hour a lag of this forecast reads.

    For each half-hour g in (O − 8 days, O − 1 day], the row comes from the ENS summary of the
    freshest run whose native origin is strictly before g; a run with no row at g is skipped, and
    the row comes from the next-freshest run that covers g. The row holds that run's 7 means
    (precipitation through `log1p`) and the 21 date-time columns of g. Where no run covers g, the
    row is NaN, which standardises to 0.

    Args:
        bundle: The bundle's Primaries and standardisers.
        summary: `summarise_runs`' output for the runs up to the day's run.
        nwp_init_time: The day's 00Z run.

    Returns:
        One row per Primary and half-hour, ordered by `primary_index` then `half_hour_index`.
    """
    origin_index = _origin_index(nwp_init_time)
    last = origin_index - EXPECTED_WEATHER_DAYS[1] * STEPS_PER_DAY
    length = (EXPECTED_WEATHER_DAYS[0] - EXPECTED_WEATHER_DAYS[1]) * STEPS_PER_DAY
    first = last - length + 1
    freshest = (
        summary.lazy()
        .filter(
            pl.col("nwp_init_time") + PUBLICATION_DELAY < pl.col("valid_time"),
            pl.col("valid_time")
            .dt.epoch("us")
            .is_between(_stamp_microseconds(first), _stamp_microseconds(last)),
        )
        .group_by("time_series_id", "valid_time")
        .agg(pl.all().sort_by("nwp_init_time").last())
        .collect()
    )
    means = tuple(f"mean_{variable}" for variable in WEATHER_VARIABLES)
    weather = _values_on_half_hour_window(
        frame=freshest, columns=means, bundle=bundle, first=first, length=length
    )
    init = _values_on_half_hour_window(
        frame=freshest.with_columns(pl.col("nwp_init_time").dt.epoch("us").cast(pl.Float64)),
        columns=("nwp_init_time",),
        bundle=bundle,
        first=first,
        length=length,
    )[0]
    half_hour_index = np.arange(first, first + length)
    valid_microseconds = _stamps_microseconds(half_hour_index)
    rows = []
    for primary in bundle.primaries.iter_rows(named=True):
        date_time = _date_time_columns(
            valid_microseconds=valid_microseconds,
            latitude=primary["latitude"],
            longitude=primary["longitude"],
            bundle=bundle,
        )
        values = np.concatenate(
            [_weather_columns(weather[:, primary["primary_index"]].T), date_time], axis=1
        )
        # A half-hour no run covers holds no weather, and research's table held no row there. A
        # covered half-hour keeps its row, with NaN only in a null weather column, as in research.
        values[~np.isfinite(init[primary["primary_index"]])] = np.nan
        rows.append(values)
    raw = np.concatenate(rows).astype(np.float32)
    positions = list(bundle.neural_net.expected_weather_positions)
    mean = bundle.standardisers.x37_mean[positions]
    std = bundle.standardisers.x37_std[positions]
    clip = bundle.neural_net.input_clip_sd
    z = np.clip((raw - mean) / std, -clip, clip)
    n = bundle.primaries.height
    return ExpectedRows(
        primary_index=np.repeat(np.arange(n, dtype=np.int64), length),
        half_hour_index=np.tile(half_hour_index, n),
        run_init_time=init.reshape(-1).astype("datetime64[us]"),
        raw=raw,
        standardised=np.nan_to_num(z, nan=0.0).astype(np.float16),
    )


# --- the input matrix -----------------------------------------------------------------------


def _check_columns(bundle: Bundle) -> None:
    if bundle.column_names != PRIMARY_SUBSTATION_NN_V1_COLUMNS:
        msg = "the bundle's column order differs from the Primary substation neural net v1 recipe's"
        raise ValueError(msg)


def raw_input_matrix(
    *,
    bundle: Bundle,
    summary: pl.DataFrame,
    cleaned_power: pl.DataFrame,
    nwp_init_time: datetime,
    weather_init_time: datetime | None,
) -> tuple[pl.DataFrame, np.ndarray]:
    """Return the keys and the raw (unstandardised) 60 input columns of one forecast.

    The 14 weather columns come from the weather run's summary rows, placed by valid time, so an
    older weather run's values land on the right input rows.

    Args:
        bundle: The bundle.
        summary: `summarise_runs`' output for the day's run and the runs of the 14 days before it.
            It must hold no run initialised after `nwp_init_time`.
        cleaned_power: `time_series_id`, `time`, and `power` of the Primaries' cleaned readings
            over the lag window, the 7 days ending 1 day before the native origin.
        nwp_init_time: The day's 00Z run, which keys the native origin, the half-hour
            indices, and the lead, calendar, sun, and lag columns.
        weather_init_time: The ENS run whose forecast fills the weather and trailing-weather
            columns: the day's run, an older run, or `None` for the training mean.

    Returns:
        The keys and the raw columns, as `InputMatrix.keys` and `InputMatrix.raw` describe them.
    """
    _check_columns(bundle)
    origin_index = _origin_index(nwp_init_time)
    origin_microseconds = _stamp_microseconds(origin_index)
    n_primaries = bundle.primaries.height
    run = _weather_run(summary=summary, weather_init_time=weather_init_time)
    summary_values = _values_on_half_hour_window(
        frame=run, columns=SUMMARY_COLUMNS, bundle=bundle, first=origin_index + 1,
        length=SUMMARY_STEPS,
    )[:, :, :INPUT_STEPS]  # fmt: skip
    target = origin_index + 1 + np.arange(INPUT_STEPS)
    valid_microseconds = _stamps_microseconds(target)
    lead_hours = (valid_microseconds - origin_microseconds) / 3.6e9
    calendar = calendar_columns(valid_microseconds=valid_microseconds, calendar=bundle.calendar)
    lead = lead_columns(lead_hours=lead_hours, lead_scale_hours=bundle.neural_net.lead_scale_hours)
    knots = knot_position(
        valid_microseconds=valid_microseconds, first_knot_month=bundle.neural_net.first_knot_month
    )
    origin = np.full(INPUT_STEPS, origin_index)
    day, week = lag_indices(target_index=target, origin_index=origin, lags=bundle.lags)
    lag_window = bundle.lags.week_steps
    lag_first = origin_index - bundle.lags.cap_steps - lag_window + 1
    power = _power_on_half_hour_window(
        cleaned_power=cleaned_power, bundle=bundle, first=lag_first, length=lag_window
    )
    trailing_weather = _run_trailing_weather(
        summary=summary,
        weather_init_time=weather_init_time,
        origin_index=origin_index,
        bundle=bundle,
    )
    raw = np.zeros(
        (n_primaries, INPUT_STEPS, len(PRIMARY_SUBSTATION_NN_V1_COLUMNS)), dtype=np.float32
    )
    for primary in bundle.primaries.iter_rows(named=True):
        p = primary["primary_index"]
        sun = sun_columns(
            valid_microseconds=valid_microseconds,
            latitude=primary["latitude"],
            longitude=primary["longitude"],
        )
        lag_block = []
        for which, index in enumerate((day, week)):
            fraction = power[p, index - lag_first]
            encoded = lag_columns(
                power=fraction, lag_index=index, target_index=target, which=which, bundle=bundle
            )
            lag_block.append(np.stack([fraction, encoded[:, 1], encoded[:, 2]], axis=1))
        raw[p] = np.concatenate(
            [
                _weather_columns(summary_values[:, p].T),
                sun,
                calendar,
                lead,
                *lag_block,
                np.stack([day, week], axis=1),
                knots[:, None],
                trailing_weather[p, :INPUT_STEPS],
            ],
            axis=1,
        )
    keys = pl.DataFrame(
        {
            "primary_index": np.repeat(np.arange(n_primaries, dtype=np.int64), INPUT_STEPS),
            "time_series_id": np.repeat(bundle.primaries["time_series_id"].to_numpy(), INPUT_STEPS),
            "valid_time": _series_of_microseconds(np.tile(valid_microseconds, n_primaries)),
            "lead_hours": np.tile(lead_hours, n_primaries),
            "target_half_hour_index": np.tile(target, n_primaries),
        }
    )
    return keys, raw.reshape(n_primaries * INPUT_STEPS, len(PRIMARY_SUBSTATION_NN_V1_COLUMNS))


def standardise_input_matrix(
    *, raw: np.ndarray, target_index: np.ndarray, bundle: Bundle
) -> np.ndarray:
    """Return the standardised matrix the neural network reads from the raw columns.

    The 37 lag-free columns use float32 arithmetic, a clip at the bundle's input clip, and NaN as
    0. Each lag value is standardised in float64 and clipped, and a missing lag gets the missing
    encoding. The half-hour indices and the knot position pass through. The trailing-weather columns
    use float32 arithmetic, no clip, and a non-finite result as 0.

    Args:
        raw: `InputMatrix.raw`.
        target_index: The half-hour index of each row's valid time.
        bundle: The bundle's standardisers.

    Returns:
        Float32 (rows, 60).
    """
    standardisers = bundle.standardisers
    clip = bundle.neural_net.input_clip_sd
    x = np.zeros(raw.shape, dtype=np.float32)
    z37 = np.clip(
        (raw[:, :N_LAG_FREE] - standardisers.x37_mean) / standardisers.x37_std, -clip, clip
    )
    x[:, :N_LAG_FREE] = np.nan_to_num(z37, nan=0.0)
    slices = bundle.neural_net.column_slices
    for which, name in enumerate(("day_lag", "week_lag")):
        start, stop = slices[name]
        index_column = bundle.neural_net.lag_half_hour_index_columns[which]
        lag_index = raw[:, index_column].astype(np.int64)
        x[:, start:stop] = lag_columns(
            power=raw[:, start], lag_index=lag_index, target_index=target_index, which=which,
            bundle=bundle,
        )  # fmt: skip
        x[:, index_column] = raw[:, index_column]
    knot = bundle.neural_net.knot_position_column
    x[:, knot] = raw[:, knot]
    trailing_weather = (
        raw[:, _TRAILING_WEATHER_START:] - standardisers.trailing_weather_mean
    ) / standardisers.trailing_weather_std
    x[:, _TRAILING_WEATHER_START:] = np.where(np.isfinite(trailing_weather), trailing_weather, 0.0)
    return x


def build_input_matrix(
    *,
    bundle: Bundle,
    summary: pl.DataFrame,
    cleaned_power: pl.DataFrame,
    nwp_init_time: datetime,
    weather_init_time: datetime | None,
) -> InputMatrix:
    """Return the 60 input columns of one forecast, raw and standardised.

    Args:
        bundle: The bundle.
        summary: `summarise_runs`' output for the day's run and the runs of the 14 days before it.
        cleaned_power: `time_series_id`, `time`, and `power` of the Primaries' cleaned readings
            over the lag window.
        nwp_init_time: The day's 00Z run.
        weather_init_time: The ENS run whose forecast fills the weather and trailing-weather
            columns: the day's run, an older run, or `None` for the training mean.

    Returns:
        The keys, the raw columns, and the standardised columns.

    Raises:
        ValueError: If the bundle's column order differs from the Primary substation neural net v1
            recipe's, or if `weather_init_time` is not `None` and is not a run in `summary`.
    """
    keys, raw = raw_input_matrix(
        bundle=bundle,
        summary=summary,
        cleaned_power=cleaned_power,
        nwp_init_time=nwp_init_time,
        weather_init_time=weather_init_time,
    )
    standardised = standardise_input_matrix(
        raw=raw, target_index=keys["target_half_hour_index"].to_numpy(), bundle=bundle
    )
    return InputMatrix(keys=keys, raw=raw, standardised=standardised)
