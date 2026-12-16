"""The member mean and spread of each ECMWF ensemble (ENS) run, per site and half-hour.

A forecaster summarises a run in three steps: `upsample_members` interpolates each member to
half-hours on its own, the forecaster derives its own per-member variables with an ordinary
`.with_columns`, and `summarise_members` then takes the member mean and the population standard
deviation. The order of the steps matters: on the run of 2026-04-01, research experiment 705 found
that averaging the members first and interpolating once gives wind speeds up to 4.24 m/s away from
research's stored summary.
"""

from collections.abc import Mapping, Sequence
from datetime import timedelta
from typing import Final

import patito as pt
import polars as pl
from contracts.weather_schemas import Nwp, NwpSite
from ml_core.features._nwp import WIND_COMPONENT_COLUMNS, _upsample_nwp_to_half_hourly

__all__ = [
    "WIND_COMPONENTS_10M",
    "WIND_COMPONENT_COLUMNS",
    "summarise_members",
    "upsample_members",
]

WIND_COMPONENTS_10M: Final[tuple[str, str]] = ("wind_u_10m", "wind_v_10m")
"""The eastward and northward wind components at 10 m, the pair a forecaster reads for its 10 m
wind speed. `WIND_COMPONENT_COLUMNS` holds the two 10 m components and the pair at 100 m."""


def upsample_members(
    nwp: pt.LazyFrame[Nwp],
    sites: pt.DataFrame[NwpSite],
    *,
    source_columns: Mapping[str, str],
    pchip_wind_components: bool = False,
) -> pl.LazyFrame:
    """Return each ENS member's weather at each site, interpolated to half-hours.

    Args:
        nwp: Rows of the `nwp` table for one or more runs of one weather model. Only `h3_index`,
            `init_time`, `ensemble_member`, `valid_time`, and the `source_columns` values are
            read, so the frame may hold just those columns.
        sites: Each site takes the weather of the H3 cell its row names.
        source_columns: Variable name to the `nwp` column it is read from, in the order the columns
            are read. A column kept under its own name maps to itself.
        pchip_wind_components: Interpolate the four wind components (`wind_u_10m`, `wind_v_10m`,
            `wind_u_100m`, and `wind_v_100m`) with a piecewise cubic Hermite interpolating
            polynomial (PCHIP) through each member's non-null native values, rather than
            linearly. A half-hour outside a member's first and last non-null value is null.

    Returns:
        One row per (`nwp_init_time`, `time_series_id`, `ensemble_member`, `valid_time`):
        `nwp_init_time` and `valid_time` (Datetime, UTC), `time_series_id`, `ensemble_member`, and
        one column per `source_columns` key.
    """
    # Polars refuses to join two frames of different Patito models, so both inputs are stripped
    # back to plain Polars frames.
    plain_sites = pl.DataFrame._from_pydf(sites._df).lazy()
    native = (
        pl.LazyFrame._from_pyldf(nwp._ldf)
        .select("h3_index", "init_time", "ensemble_member", "valid_time", *source_columns.values())
        .join(plain_sites.select("time_series_id", "h3_index"), on="h3_index", how="inner")
        # `_upsample_nwp_to_half_hourly` raises on any column that is neither a weather variable
        # nor a resampling key. The cell identifier is therefore dropped, and the run's key renamed.
        .drop("h3_index")
        .rename({"init_time": "nwp_init_time"})
    )
    half_hourly = _upsample_nwp_to_half_hourly(
        native,
        solar_coordinates=plain_sites.select("time_series_id", "latitude", "longitude"),
        # One run with an unusual radiation lead leaves its radiation null rather than failing.
        strict_radiation_schedule=False,
        pchip_wind_components=pchip_wind_components,
    )
    return half_hourly.rename({source: name for name, source in source_columns.items()})


def summarise_members(
    half_hourly: pl.LazyFrame,
    *,
    variables: Sequence[str],
    origin_offset: timedelta,
    horizon: timedelta,
) -> pl.LazyFrame:
    """Return the member mean and population standard deviation of each variable, per half-hour.

    Args:
        half_hourly: `upsample_members`' output, plus any variables the caller derived per member.
        variables: The variables to summarise, in the order of the output's columns.
        origin_offset: The run's origin minus its initialisation time.
        horizon: How far after the origin the summary reaches.

    Returns:
        One row per (`nwp_init_time`, `time_series_id`, `valid_time`) for valid times in
        (O, O + `horizon`], where O is `nwp_init_time` plus `origin_offset`, sorted by
        `nwp_init_time`, `time_series_id`, and `valid_time`: those three columns, then
        `mean_<variable>` for each variable, then `std_<variable>` for each variable (Float32).
    """
    origin = pl.col("nwp_init_time") + origin_offset
    summary_columns = [
        f"{statistic}_{variable}" for statistic in ("mean", "std") for variable in variables
    ]
    return (
        half_hourly.filter(pl.col("valid_time") > origin, pl.col("valid_time") <= origin + horizon)
        .group_by("nwp_init_time", "time_series_id", "valid_time")
        .agg(
            *(pl.col(variable).mean().alias(f"mean_{variable}") for variable in variables),
            *(pl.col(variable).std(ddof=0).alias(f"std_{variable}") for variable in variables),
        )
        .cast(dict.fromkeys(summary_columns, pl.Float32))
        .sort("nwp_init_time", "time_series_id", "valid_time")
    )
