"""Unit tests of the input columns on synthetic data; the golden tests cover real fixtures."""

import math
from datetime import UTC, datetime, timedelta
from typing import Final

import numpy as np
import polars as pl
import pytest
from pvlib import spa
from substation_demand_forecaster.bundle import PUBLICATION_DELAY, PrimarySubstationBundle
from substation_demand_forecaster.ens_summary import SUMMARY_COLUMNS, WEATHER_VARIABLES
from substation_demand_forecaster.features import (
    ANALYSIS_PROXY_LEADS,
    CALENDAR_COLUMNS,
    PRIMARY_SUBSTATION_NN_V1_COLUMNS,
    STEPS_PER_DAY,
    SUMMARY_STEPS,
    TRAILING_WEATHER_COLUMNS,
    ExpectedRows,
    InputMatrix,
    analysis_proxy,
    build_expected_rows,
    build_input_matrix,
    calendar_columns,
    half_hour_index,
    lag_columns,
    lag_indices,
    standardise_input_matrix,
    sun_columns,
    trailing_weather_columns,
)

_LOOKBACK = 576
_WINDOW = _LOOKBACK + 1 + SUMMARY_STEPS
_AT = np.arange(_LOOKBACK + 1, _WINDOW)
_COLD_SNAP = TRAILING_WEATHER_COLUMNS.index("t_cold_snap_days")


def _microseconds(*stamps: datetime) -> np.ndarray:
    return np.array([int(stamp.timestamp() * 1_000_000) for stamp in stamps], dtype=np.int64)


def _trailing_weather(
    *, bundle: PrimarySubstationBundle, temperature: np.ndarray, at: np.ndarray = _AT
) -> np.ndarray:
    return trailing_weather_columns(
        temperature=temperature,
        shortwave=np.full(len(temperature), 100.0),
        clear_sky=np.full(len(temperature), 200.0),
        local_date_codes=np.arange(len(temperature)) // STEPS_PER_DAY,
        at=at,
        bundle=bundle,
    )


def _cold_snap_reference(*, temperature: np.ndarray, threshold: float, cap: float) -> np.ndarray:
    """Days since the trailing 24-hour mean last exceeded the threshold, by a plain loop."""
    out = np.empty(len(temperature))
    last_warm = None
    for p in range(len(temperature)):
        window = temperature[max(0, p - STEPS_PER_DAY + 1) : p + 1]
        finite = window[np.isfinite(window)]
        if (finite.mean() if len(finite) else 0.0) > threshold:
            last_warm = p
        out[p] = cap if last_warm is None else min((p - last_warm) / STEPS_PER_DAY, cap)
    return out


@pytest.mark.parametrize(("days_back", "expected"), [(11.0, 10.0), (9.5, 9.5)])
def test_cold_snap_days_caps_at_ten(
    bundle: PrimarySubstationBundle, days_back: float, expected: float
) -> None:
    # One value of -1000 C pulls any 24-hour window holding it below 5 C, so the last warm
    # 24-hour mean ends exactly at the last warm half-hour.
    at = _AT[-1]
    last_warm = at - int(days_back * STEPS_PER_DAY)
    temperature = np.where(np.arange(_WINDOW) <= last_warm, 10.0, -1000.0)
    out = _trailing_weather(bundle=bundle, temperature=temperature, at=np.array([at]))
    assert out[0, _COLD_SNAP] == expected


def test_trailing_weather_with_a_missing_history_day_is_finite_except_the_daily_extremes(
    bundle: PrimarySubstationBundle,
) -> None:
    rng = np.random.default_rng(1)
    temperature = 5.0 + 3.0 * rng.standard_normal(_WINDOW)
    # The last whole history day before the origin, on the test's local dates.
    first = _LOOKBACK - STEPS_PER_DAY
    temperature[first:_LOOKBACK] = np.nan
    at = np.arange(first + 12, _LOOKBACK)
    out = _trailing_weather(bundle=bundle, temperature=temperature, at=at)
    extremes = [
        TRAILING_WEATHER_COLUMNS.index("t_min_day"),
        TRAILING_WEATHER_COLUMNS.index("t_max_day"),
    ]
    others = [k for k in range(len(TRAILING_WEATHER_COLUMNS)) if k not in extremes]
    assert np.isfinite(out[:, others]).all()
    assert np.isnan(out[:, extremes]).all()
    # The trailing 3-hour mean over a stretch of no finite value is 0.
    assert (out[:, TRAILING_WEATHER_COLUMNS.index("t_mean_3h")] == 0.0).all()
    # The standardiser maps an all-NaN daily extreme to 0.
    raw = np.zeros((len(at), 60), dtype=np.float32)
    raw[:, 46:] = out
    standardised = standardise_input_matrix(raw=raw, target_index=at, bundle=bundle)
    assert (standardised[:, [46 + k for k in extremes]] == 0.0).all()


@pytest.mark.parametrize("missing_day", [0, 3, 6, 9, 11])
def test_cold_snap_days_with_a_missing_day_matches_a_plain_loop(
    bundle: PrimarySubstationBundle, missing_day: int
) -> None:
    hours = np.arange(_WINDOW) / 2.0
    temperature = 4.0 + 3.0 * np.sin(2 * np.pi * hours / 24.0) + np.sin(2 * np.pi * hours / 170.0)
    temperature[missing_day * STEPS_PER_DAY : (missing_day + 1) * STEPS_PER_DAY] = np.nan
    out = _trailing_weather(bundle=bundle, temperature=temperature)
    reference = _cold_snap_reference(
        temperature=temperature,
        threshold=bundle.trailing_weather.cold_snap_threshold_c,
        cap=bundle.trailing_weather.cold_snap_cap_days,
    )
    np.testing.assert_allclose(out[:, _COLD_SNAP], reference[_AT], rtol=0, atol=1e-12)


def test_lag_indices_step_back_whole_days_and_weeks_beyond_the_newest_reading(
    bundle: PrimarySubstationBundle,
) -> None:
    origin = 100_000
    target = origin + np.array([40, 60])  # 20 hours and 30 hours ahead
    day, week = lag_indices(target_index=target, origin_index=np.full(2, origin), lags=bundle.lags)
    assert (target - day).tolist() == [96, 144]
    assert (target - week).tolist() == [336, 336]


def test_a_missing_lag_reads_value_zero_flag_one_and_the_largest_age(
    bundle: PrimarySubstationBundle,
) -> None:
    target = np.array([1000, 1000, 1000])
    lag_index = np.array([904, 904, -5])
    power = np.array([0.75, np.nan, 0.5])
    out = lag_columns(power=power, lag_index=lag_index, target_index=target, which=0, bundle=bundle)
    # (0.75 - 0.5) / 0.25 = 1; 96 half-hours is 48 hours, over the 336-hour scale.
    np.testing.assert_allclose(out[0], [1.0, 0.0, 48.0 / 336.0], rtol=1e-6)
    expected_missing = [0.0, 1.0, bundle.lags.missing_age_code_day]
    np.testing.assert_allclose(out[1], expected_missing, rtol=1e-6)
    np.testing.assert_allclose(out[2], expected_missing, rtol=1e-6)


def _local_hour(columns: np.ndarray) -> np.ndarray:
    sin = columns[:, CALENDAR_COLUMNS.index("sin_hour")]
    cos = columns[:, CALENDAR_COLUMNS.index("cos_hour")]
    return np.round(np.mod(np.arctan2(sin, cos) * 24.0 / (2 * np.pi), 24.0), 6)


def test_calendar_local_hour_follows_the_clock_changes(bundle: PrimarySubstationBundle) -> None:
    spring = datetime(2026, 3, 29, tzinfo=UTC)  # clocks go forward at 01:00 UTC
    autumn = datetime(2026, 10, 25, tzinfo=UTC)  # clocks go back at 01:00 UTC
    stamps = _microseconds(
        spring + timedelta(minutes=30),
        spring + timedelta(hours=1),
        autumn + timedelta(minutes=30),
        autumn + timedelta(hours=1),
    )
    hour = _local_hour(calendar_columns(valid_microseconds=stamps, calendar=bundle.calendar))
    assert hour.tolist() == [0.5, 2.0, 1.5, 1.0]


@pytest.mark.parametrize(
    ("local_day", "inside", "days"),
    [
        (datetime(2026, 12, 11), 1.0, 1.0),  # 14 days before 25 December
        (datetime(2026, 12, 10), 0.0, 0.0),  # 15 days before
        (datetime(2027, 1, 8), 1.0, -1.0),  # 14 days after
        (datetime(2027, 1, 9), 0.0, 0.0),  # 15 days after
    ],
)
def test_christmas_window_includes_the_days_exactly_14_days_away(
    bundle: PrimarySubstationBundle, local_day: datetime, inside: float, days: float
) -> None:
    # Midday UTC is midday in Europe/London in December and January.
    stamps = _microseconds((local_day + timedelta(hours=12)).replace(tzinfo=UTC))
    columns = calendar_columns(valid_microseconds=stamps, calendar=bundle.calendar)
    assert columns[0, CALENDAR_COLUMNS.index("christmas_inside")] == inside
    assert columns[0, CALENDAR_COLUMNS.index("christmas_days")] == days


def test_calendar_marks_good_friday_by_the_local_date_of_the_stamp(
    bundle: PrimarySubstationBundle,
) -> None:
    # 23:00 UTC on 2 April is midnight BST on Good Friday, 3 April 2026.
    stamps = _microseconds(
        datetime(2026, 4, 2, 22, 30, tzinfo=UTC),
        datetime(2026, 4, 2, 23, 0, tzinfo=UTC),
        datetime(2026, 4, 3, 12, 0, tzinfo=UTC),
    )
    columns = calendar_columns(valid_microseconds=stamps, calendar=bundle.calendar)
    assert columns[:, CALENDAR_COLUMNS.index("bank_holiday")].tolist() == [0.0, 1.0, 1.0]
    nearest = columns[:, CALENDAR_COLUMNS.index("nearest_days")] * 7
    np.testing.assert_allclose(nearest, [1.0, 0.0, 0.0], atol=1e-12)


def test_sun_columns_use_pvlib_spa_at_the_half_hour_midpoint() -> None:
    stamps = _microseconds(
        *(datetime(2026, 6, 21, tzinfo=UTC) + timedelta(minutes=30 * k) for k in range(1, 49))
    )
    midpoints = (stamps - 15 * 60 * 1_000_000) / 1e6
    # pvlib's `spa_python` defaults: sea level, 1013.25 mbar, 12 C, delta T of 67 s.
    position = spa.solar_position(midpoints, 52.5, -1.9, 0.0, 1013.25, 12.0, 67.0, 0.5667)
    zenith, azimuth = np.radians(position[0]), np.radians(position[4])
    reference = np.stack([np.cos(zenith), np.sin(azimuth), np.cos(azimuth)], axis=1)
    out = sun_columns(valid_microseconds=stamps, latitude=52.5, longitude=-1.9)
    np.testing.assert_allclose(out, reference, rtol=0, atol=1e-6)
    # At the June solstice the noon sun stands 90 - 52.5 + 23.44 degrees up.
    assert math.isclose(out[:, 0].max(), math.cos(math.radians(52.5 - 23.44)), abs_tol=2e-3)


# --- expected-weather rows ------------------------------------------------------------------

_DAY = datetime(2026, 4, 17, tzinfo=UTC)


def _summary(bundle: PrimarySubstationBundle, *, run_days_back: list[int]) -> pl.DataFrame:
    """A summary whose mean temperature is the number of days the run is before `_DAY`."""
    runs = pl.DataFrame({"back": run_days_back}).with_columns(
        nwp_init_time=pl.lit(_DAY) - pl.duration(days=pl.col("back")),
        step=pl.lit(list(range(1, SUMMARY_STEPS + 1))),
    )
    frame = (
        runs.explode("step")
        .join(bundle.primaries.select("time_series_id"), how="cross")
        .with_columns(
            valid_time=pl.col("nwp_init_time")
            + PUBLICATION_DELAY
            + pl.duration(minutes=30 * pl.col("step")),
            **dict.fromkeys(SUMMARY_COLUMNS, pl.lit(0.0)),
        )
        .with_columns(mean_temperature_2m=pl.col("back").cast(pl.Float64))
        .drop("back", "step")
    )
    return frame.with_columns(
        pl.col("nwp_init_time", "valid_time").cast(pl.Datetime("us", "UTC")),
        pl.col("time_series_id").cast(pl.Int32),
        pl.col(SUMMARY_COLUMNS).cast(pl.Float32),
    )


def _row_at(rows: ExpectedRows, *, primary: int, stamp: datetime) -> int:
    index = half_hour_index(_microseconds(stamp))[0]
    return int(np.flatnonzero((rows.primary_index == primary) & (rows.half_hour_index == index))[0])


def test_expected_rows_come_from_the_freshest_run_strictly_before(
    bundle: PrimarySubstationBundle,
) -> None:
    rows = build_expected_rows(
        bundle=bundle, summary=_summary(bundle, run_days_back=list(range(14))), nwp_init_time=_DAY
    )
    origin = _DAY + PUBLICATION_DELAY
    assert len(rows.half_hour_index) == bundle.primaries.height * 7 * STEPS_PER_DAY
    temperature = 2  # mean_temperature_2m's position in the expected-weather row
    # The run 1 day back has its native origin at O - 1 day, which is not strictly before that
    # half-hour.
    for stamp, back in [(origin - timedelta(days=1), 2), (origin - timedelta(days=7.5), 8)]:
        row = _row_at(rows, primary=1, stamp=stamp)
        assert rows.raw[row, temperature] == back
        assert rows.run_init_time[row] == np.datetime64(
            (_DAY - timedelta(days=back)).replace(tzinfo=None), "us"
        )


def test_expected_rows_fall_back_to_an_older_run_then_to_zero(
    bundle: PrimarySubstationBundle,
) -> None:
    summary = _summary(bundle, run_days_back=[3, 4]).filter(
        ~((pl.col("time_series_id") == 101) & (pl.col("nwp_init_time") == _DAY - timedelta(days=3)))
    )
    rows = build_expected_rows(bundle=bundle, summary=summary, nwp_init_time=_DAY)
    origin = _DAY + PUBLICATION_DELAY
    covered = _row_at(rows, primary=0, stamp=origin - timedelta(days=1))
    assert rows.raw[covered, 2] == 4.0
    uncovered = _row_at(rows, primary=0, stamp=origin - timedelta(days=4))
    assert np.isnan(rows.raw[uncovered]).all()
    assert (rows.standardised[uncovered] == 0).all()
    assert np.isnat(rows.run_init_time[uncovered])
    assert math.isclose(
        float(rows.raw[_row_at(rows, primary=1, stamp=origin - timedelta(days=1)), 2]), 3.0
    )


def test_a_null_weather_value_leaves_the_rest_of_a_covered_row(
    bundle: PrimarySubstationBundle,
) -> None:
    summary = _summary(bundle, run_days_back=list(range(14))).with_columns(
        mean_shortwave=pl.lit(None, dtype=pl.Float32)
    )
    rows = build_expected_rows(bundle=bundle, summary=summary, nwp_init_time=_DAY)
    row = _row_at(rows, primary=0, stamp=_DAY + PUBLICATION_DELAY - timedelta(days=1))
    shortwave, temperature = 0, 2  # positions in the expected-weather row
    assert np.isnan(rows.raw[row, shortwave])
    assert rows.raw[row, temperature] == 2.0
    assert np.isfinite(rows.raw[row, 7:]).all()  # the date-time columns
    assert not np.isnat(rows.run_init_time[row])


def test_a_negative_mean_precipitation_is_clipped_to_zero(bundle: PrimarySubstationBundle) -> None:
    summary = _summary(bundle, run_days_back=list(range(14))).with_columns(
        mean_precipitation=pl.lit(-0.3, dtype=pl.Float32)
    )
    rows = build_expected_rows(bundle=bundle, summary=summary, nwp_init_time=_DAY)
    row = _row_at(rows, primary=0, stamp=_DAY + PUBLICATION_DELAY - timedelta(days=1))
    assert rows.raw[row, WEATHER_VARIABLES.index("precipitation")] == 0.0


_EMPTY_POWER: Final[pl.DataFrame] = pl.DataFrame(
    schema={"time_series_id": pl.Int32, "time": pl.Datetime("us", "UTC"), "power": pl.Float32}
)


def test_a_primary_with_no_readings_keeps_its_lag_half_hour_indices(
    bundle: PrimarySubstationBundle,
) -> None:
    matrix = build_input_matrix(
        bundle=bundle,
        summary=_summary(bundle, run_days_back=list(range(14))),
        cleaned_power=_EMPTY_POWER,
        nwp_init_time=_DAY,
        weather_init_time=_DAY,
    )
    target = matrix.keys["target_half_hour_index"].to_numpy()
    origin = half_hour_index(_microseconds(_DAY + PUBLICATION_DELAY))[0]
    day, week = lag_indices(
        target_index=target, origin_index=np.full(len(target), origin), lags=bundle.lags
    )
    columns = list(PRIMARY_SUBSTATION_NN_V1_COLUMNS)
    x = matrix.standardised
    assert (x[:, columns.index("day_lag_missing")] == 1).all()
    assert (x[:, columns.index("week_lag_missing")] == 1).all()
    assert (x[:, columns.index("day_lag_half_hour_index")] == day).all()
    assert (x[:, columns.index("week_lag_half_hour_index")] == week).all()


# Research's `holiday_gaps()` in experiment 87's `e00087_common.py` (nged-ml-research), run with
# `holidays` 0.107: (local date, `days_to_nearest_holiday`, `days_to_christmas`). The dates cover
# the valid times of the forecasts from the 2026-12-24 and 2026-12-28 origins. No golden fixture
# origin reaches Christmas, so these numbers are the only check of the Christmas columns against
# research.
_RESEARCH_CHRISTMAS_GAPS: Final[tuple[tuple[datetime, int, float], ...]] = (
    (datetime(2026, 12, 24), 1, 1.0),
    (datetime(2026, 12, 25), 0, 0.0),
    (datetime(2026, 12, 26), 0, -1.0),
    (datetime(2026, 12, 27), -1, -2.0),
    (datetime(2026, 12, 28), 0, -3.0),
    (datetime(2026, 12, 29), -1, -4.0),
    (datetime(2026, 12, 30), -2, -5.0),
    (datetime(2026, 12, 31), 1, -6.0),
    (datetime(2027, 1, 1), 0, -7.0),
    (datetime(2027, 1, 2), -1, -8.0),
    (datetime(2027, 1, 3), -2, -9.0),
    (datetime(2027, 1, 4), -3, -10.0),
    (datetime(2027, 1, 5), -4, -11.0),
    (datetime(2027, 1, 6), -5, -12.0),
    (datetime(2027, 1, 7), -6, -13.0),
    (datetime(2027, 1, 8), -7, -14.0),
    (datetime(2027, 1, 9), -7, math.nan),
    (datetime(2027, 1, 10), -7, math.nan),
    (datetime(2027, 1, 11), -7, math.nan),
    (datetime(2027, 1, 12), -7, math.nan),
)


def test_christmas_and_holiday_columns_match_research_over_christmas_2026(
    bundle: PrimarySubstationBundle,
) -> None:
    # Midday UTC is midday in Europe/London in December and January.
    stamps = _microseconds(
        *((day + timedelta(hours=12)).replace(tzinfo=UTC) for day, _, _ in _RESEARCH_CHRISTMAS_GAPS)
    )
    columns = calendar_columns(valid_microseconds=stamps, calendar=bundle.calendar)
    nearest = np.array([gap for _, gap, _ in _RESEARCH_CHRISTMAS_GAPS], dtype=np.float64)
    christmas = np.array([gap for _, _, gap in _RESEARCH_CHRISTMAS_GAPS])
    inside = np.isfinite(christmas)
    clip = bundle.calendar.christmas_clip_days
    np.testing.assert_allclose(
        columns[:, CALENDAR_COLUMNS.index("nearest_days")],
        nearest / bundle.calendar.nearest_holiday_clip_days,
        atol=1e-12,
    )
    assert columns[:, CALENDAR_COLUMNS.index("bank_holiday")].tolist() == (nearest == 0).tolist()
    assert columns[:, CALENDAR_COLUMNS.index("christmas_inside")].tolist() == inside.tolist()
    np.testing.assert_allclose(
        columns[:, CALENDAR_COLUMNS.index("christmas_days")],
        np.where(inside, christmas / clip, 0.0),
        atol=1e-12,
    )


def test_the_analysis_proxy_leaves_a_missing_runs_window_empty() -> None:
    # Runs 3 and 2 days before D and run D, with the run 1 day before D missing. Each run's mean
    # temperature is its own day offset, so each proxy value names the run it came from.
    day = datetime(2026, 4, 17, tzinfo=UTC)
    rows = [
        {
            "nwp_init_time": day - timedelta(days=back),
            "time_series_id": 101,
            "valid_time": day - timedelta(days=back) + timedelta(minutes=30 * step),
            "mean_temperature_2m": float(back),
            "mean_shortwave": 0.0,
        }
        for back in (3, 2, 0)
        for step in range(1, 72 * 2 + 1)
    ]
    summary = pl.DataFrame(rows).with_columns(
        pl.col("nwp_init_time", "valid_time").cast(pl.Datetime("us", "UTC")),
        pl.col("time_series_id").cast(pl.Int32),
    )
    proxy = analysis_proxy(summary.lazy()).collect()
    missing_window = pl.col("valid_time").is_between(
        day - timedelta(days=1) + ANALYSIS_PROXY_LEADS[0],
        day - timedelta(days=1) + ANALYSIS_PROXY_LEADS[1],
        closed="none",
    )
    # No older run's later leads fill the missing run's first day.
    assert proxy.filter(missing_window).is_empty()
    # Each present run fills its own first day, 48 half-hours, and nothing more.
    assert proxy.height == 3 * STEPS_PER_DAY


# --- the weather run ------------------------------------------------------------------------


def _matrix(
    bundle: PrimarySubstationBundle, *, summary: pl.DataFrame, weather_days_back: int | None
) -> InputMatrix:
    weather_init_time = (
        None if weather_days_back is None else _DAY - timedelta(days=weather_days_back)
    )
    return build_input_matrix(
        bundle=bundle,
        summary=summary,
        cleaned_power=_EMPTY_POWER,
        nwp_init_time=_DAY,
        weather_init_time=weather_init_time,
    )


def _column(name: str) -> int:
    return PRIMARY_SUBSTATION_NN_V1_COLUMNS.index(name)


def _valid_times(matrix: InputMatrix) -> np.ndarray:
    return matrix.keys["valid_time"].dt.replace_time_zone(None).to_numpy()


def test_an_older_weather_run_fills_the_weather_columns_up_to_its_last_valid_time(
    bundle: PrimarySubstationBundle,
) -> None:
    matrix = _matrix(
        bundle, summary=_summary(bundle, run_days_back=list(range(1, 14))), weather_days_back=1
    )
    temperature = matrix.raw[:, _column("mean_temperature_2m")]
    covered = _valid_times(matrix) <= np.datetime64(
        (_DAY + timedelta(days=14)).replace(tzinfo=None)
    )
    assert covered.any()
    assert not covered.all()
    assert (temperature[covered] == 1.0).all()
    assert np.isnan(temperature[~covered]).all()
    assert (matrix.standardised[~covered, _column("mean_temperature_2m")] == 0.0).all()


def test_an_older_weather_run_fills_the_trailing_weather_series_from_its_own_native_origin(
    bundle: PrimarySubstationBundle,
) -> None:
    # The run 2 days back is 10 C up to the day's native origin and 2 C after it.
    summary = _summary(bundle, run_days_back=[2]).with_columns(
        mean_temperature_2m=pl.when(pl.col("valid_time") <= _DAY + PUBLICATION_DELAY)
        .then(10.0)
        .otherwise(2.0)
        .cast(pl.Float32)
    )
    matrix = _matrix(bundle, summary=summary, weather_days_back=2)
    first_row = 0
    # The 24-hour window ending at the first input row holds 47 half-hours at or before the day's
    # native origin and one after it.
    assert matrix.raw[first_row, _column("t_mean_24h")] == pytest.approx((47 * 10.0 + 2.0) / 48)


def test_trailing_weather_columns_take_the_training_mean_past_the_weather_runs_last_valid_time(
    bundle: PrimarySubstationBundle,
) -> None:
    matrix = _matrix(bundle, summary=_summary(bundle, run_days_back=[2]), weather_days_back=2)
    # The run 2 days back ends 360 hours after its initialisation: 00:00 UTC 13 days after the day.
    uncovered = _valid_times(matrix) > np.datetime64(
        (_DAY + timedelta(days=13)).replace(tzinfo=None)
    )
    assert uncovered.any()
    trailing_weather = [_column(name) for name in TRAILING_WEATHER_COLUMNS]
    assert (matrix.standardised[np.ix_(uncovered, trailing_weather)] == 0.0).all()
    last_covered = _valid_times(matrix) == np.datetime64(
        (_DAY + timedelta(days=13)).replace(tzinfo=None)
    )
    assert last_covered.sum() == bundle.primaries.height
    assert np.isfinite(matrix.raw[np.ix_(last_covered, trailing_weather)]).all()


_TRAILING_WEATHER_TEMPERATURE: Final[list[int]] = [
    PRIMARY_SUBSTATION_NN_V1_COLUMNS.index(name)
    for name in TRAILING_WEATHER_COLUMNS
    if name.startswith("t_")
]
_TRAILING_WEATHER_SHORTWAVE: Final[list[int]] = [
    PRIMARY_SUBSTATION_NN_V1_COLUMNS.index(name)
    for name in ("sw_mean_3h", "sw_mean_6h", "sw_mean_24h")
]


def test_a_primary_missing_from_the_weather_run_gets_the_training_mean_in_trailing_weather_columns(
    bundle: PrimarySubstationBundle,
) -> None:
    summary = _summary(bundle, run_days_back=[2]).filter(pl.col("time_series_id") != 101)
    matrix = _matrix(bundle, summary=summary, weather_days_back=2)
    missing = (matrix.keys["time_series_id"] == 101).to_numpy()
    covered = _valid_times(matrix) <= np.datetime64(
        (_DAY + timedelta(days=13)).replace(tzinfo=None)
    )
    trailing_weather = [_column(name) for name in TRAILING_WEATHER_COLUMNS]
    assert (matrix.standardised[np.ix_(missing, trailing_weather)] == 0.0).all()
    assert np.isfinite(matrix.raw[np.ix_(~missing & covered, trailing_weather)]).all()


_TRAILING_WEATHER_CAMS: Final[list[int]] = [
    PRIMARY_SUBSTATION_NN_V1_COLUMNS.index(name)
    for name in ("cams_prev_day_mean", "cams_prev_day_csi")
]


@pytest.mark.parametrize(
    ("variable", "masked", "kept"),
    [
        (
            "mean_temperature_2m",
            _TRAILING_WEATHER_TEMPERATURE,
            [*_TRAILING_WEATHER_SHORTWAVE, _column("csi_change_3h")],
        ),
        (
            "mean_shortwave",
            [*_TRAILING_WEATHER_SHORTWAVE, _column("csi_change_3h")],
            _TRAILING_WEATHER_TEMPERATURE,
        ),
    ],
    ids=["temperature", "shortwave"],
)
def test_a_null_tail_masks_only_that_primarys_columns_from_that_variable_and_cams(
    bundle: PrimarySubstationBundle, variable: str, masked: list[int], kept: list[int]
) -> None:
    end = _DAY + timedelta(days=5)
    summary = _summary(bundle, run_days_back=[2]).with_columns(
        pl.when((pl.col("time_series_id") == 101) & (pl.col("valid_time") > end))
        .then(None)
        .otherwise(pl.col(variable))
        .alias(variable)
    )
    matrix = _matrix(bundle, summary=summary, weather_days_back=2)
    valid = _valid_times(matrix)
    primary_101 = (matrix.keys["time_series_id"] == 101).to_numpy()
    covered = valid <= np.datetime64((_DAY + timedelta(days=13)).replace(tzinfo=None))
    after = primary_101 & covered & (valid > np.datetime64(end.replace(tzinfo=None)))
    at_end = primary_101 & (valid == np.datetime64(end.replace(tzinfo=None)))
    assert after.any()
    assert np.isnan(matrix.raw[np.ix_(after, [*masked, *_TRAILING_WEATHER_CAMS])]).all()
    assert np.isfinite(matrix.raw[np.ix_(after, kept)]).all()
    assert np.isfinite(matrix.raw[np.ix_(at_end, masked)]).all()
    # The other Primary keeps every trailing-weather column.
    other = ~primary_101 & covered
    trailing_weather = [_column(name) for name in TRAILING_WEATHER_COLUMNS]
    assert np.isfinite(matrix.raw[np.ix_(other, trailing_weather)]).all()


@pytest.mark.parametrize(
    ("warm_run_days_back", "warm_lead", "half_hours_since_warm"),
    [
        # The weather run's first value, at its native origin plus 30 minutes.
        (2, PUBLICATION_DELAY + timedelta(minutes=30), 49),
        # The history's last value, the run before's lead at the weather run's native origin.
        (3, PUBLICATION_DELAY + timedelta(days=1), 50),
    ],
    ids=["weather_run_first_value", "history_last_value"],
)
def test_the_trailing_weather_series_joins_the_history_and_the_weather_run_at_its_native_origin(
    bundle: PrimarySubstationBundle,
    warm_run_days_back: int,
    warm_lead: timedelta,
    half_hours_since_warm: int,
) -> None:
    # Every run is -10 C but one warm half-hour, which resets the cold-snap count. The count on the
    # first input row then dates the warm half-hour, which is lost if the join is one step off.
    warm = (pl.col("nwp_init_time") == _DAY - timedelta(days=warm_run_days_back)) & (
        pl.col("valid_time") == pl.col("nwp_init_time") + warm_lead
    )
    summary = _summary(bundle, run_days_back=list(range(2, 14))).with_columns(
        mean_temperature_2m=pl.when(warm).then(1000.0).otherwise(-10.0).cast(pl.Float32)
    )
    matrix = _matrix(bundle, summary=summary, weather_days_back=2)
    assert matrix.raw[0, _column("t_cold_snap_days")] == pytest.approx(half_hours_since_warm / 48)


def test_a_weather_run_absent_from_the_summary_raises(bundle: PrimarySubstationBundle) -> None:
    with pytest.raises(ValueError, match="not a run in the summary"):
        _matrix(bundle, summary=_summary(bundle, run_days_back=[3]), weather_days_back=2)


def test_a_weather_run_14_days_old_fills_the_trailing_weather_series_from_the_window_start(
    bundle: PrimarySubstationBundle,
) -> None:
    matrix = _matrix(bundle, summary=_summary(bundle, run_days_back=[14]), weather_days_back=14)
    assert matrix.raw[0, _column("t_mean_3h")] == 14.0


def test_no_weather_run_gives_the_training_mean_in_every_weather_and_trailing_weather_column(
    bundle: PrimarySubstationBundle,
) -> None:
    matrix = _matrix(
        bundle, summary=_summary(bundle, run_days_back=list(range(1, 14))), weather_days_back=None
    )
    columns = [_column(name) for name in (*SUMMARY_COLUMNS, *TRAILING_WEATHER_COLUMNS)]
    assert (matrix.standardised[:, columns] == 0.0).all()
    assert np.isnan(matrix.raw[:, [_column(name) for name in TRAILING_WEATHER_COLUMNS]]).all()
