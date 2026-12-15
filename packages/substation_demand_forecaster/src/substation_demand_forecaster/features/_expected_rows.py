"""The expected-weather rows that each lag's half-hour index picks."""

from datetime import datetime

import numpy as np
import polars as pl

from substation_demand_forecaster.bundle import PUBLICATION_DELAY, PrimarySubstationBundle
from substation_demand_forecaster.ens_summary import WEATHER_VARIABLES
from substation_demand_forecaster.features._common import (
    EXPECTED_WEATHER_DAYS,
    STEPS_PER_DAY,
    ExpectedRows,
)
from substation_demand_forecaster.features._sun_and_calendar import calendar_columns, sun_columns
from substation_demand_forecaster.features._time import (
    _origin_index,
    _stamp_microseconds,
    _stamps_microseconds,
)
from substation_demand_forecaster.features._trailing_weather import _values_on_half_hour_window


def _date_time_columns(
    *,
    valid_microseconds: np.ndarray,
    latitude: float,
    longitude: float,
    bundle: PrimarySubstationBundle,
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
    *, bundle: PrimarySubstationBundle, summary: pl.DataFrame, nwp_init_time: datetime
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
