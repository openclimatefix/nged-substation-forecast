"""The trailing-weather columns, which nged-ml-research calls "B1"."""

from datetime import datetime

import numpy as np
import polars as pl
from weather_utils import NWP_ANALYSIS_MEMBER, select_analysis_proxy

from substation_demand_forecaster.bundle import (
    CALENDAR_TIMEZONE,
    TRAILING_WEATHER_WINDOW_STEPS,
    PrimarySubstationBundle,
)
from substation_demand_forecaster.features._common import (
    _TRAILING_WEATHER_FROM_SHORTWAVE,
    _TRAILING_WEATHER_FROM_TEMPERATURE,
    ANALYSIS_PROXY_LEADS,
    STEP_MICROSECONDS,
    STEPS_PER_DAY,
    SUMMARY_STEPS,
    TRAILING_WEATHER_COLUMNS,
)
from substation_demand_forecaster.features._sun_and_calendar import clear_sky_w_m2
from substation_demand_forecaster.features._time import (
    _origin_index,
    _series_of_microseconds,
    _stamps_microseconds,
    half_hour_index,
)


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
    local_date_codes: np.ndarray, at: np.ndarray, bundle: PrimarySubstationBundle,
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
    *,
    frame: pl.DataFrame,
    columns: tuple[str, ...],
    bundle: PrimarySubstationBundle,
    first: int,
    length: int,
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
    bundle: PrimarySubstationBundle,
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
