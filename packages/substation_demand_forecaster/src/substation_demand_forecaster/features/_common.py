"""Constants, column names, and the two result types shared by the feature modules."""

from dataclasses import dataclass
from datetime import timedelta
from typing import Final

import numpy as np
import polars as pl

from substation_demand_forecaster.bundle import (
    HALF_HOUR_INDEX_START,
    HALF_HOUR_INDEX_STEP,
    INPUT_HORIZON,
    SUMMARY_HORIZON,
)
from substation_demand_forecaster.ens_summary import SUMMARY_COLUMNS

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
