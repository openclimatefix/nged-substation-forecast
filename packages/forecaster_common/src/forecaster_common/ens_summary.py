"""The member mean and spread of each ECMWF ensemble (ENS) run, per site and half-hour.

A forecaster summarises a run in three steps: `upsample_members` interpolates each member to
half-hours on its own, the forecaster derives its own per-member variables with an ordinary
`.with_columns`, and `summarise_members` then takes the member mean and the population standard
deviation. The order of the steps matters: on the run of 2026-04-01, research experiment 705 (the
first export of a bundle of Primary substation neural net v1) found that averaging the members
first and interpolating once gives wind speeds up to 4.24 m/s away from research's stored summary.
"""

from collections.abc import Mapping, Sequence
from datetime import timedelta

import polars as pl
from ml_core.features._nwp import _upsample_nwp_to_half_hourly


def upsample_members(
    nwp: pl.LazyFrame, sites: pl.DataFrame, *, source_columns: Mapping[str, str]
) -> pl.LazyFrame:
    """Return each ENS member's weather at each site, interpolated to half-hours.

    Args:
        nwp: Rows of the `nwp` table with `h3_index`, `init_time`, `ensemble_member`,
            `valid_time`, and the `source_columns` values, for one or more runs of one weather
            model.
        sites: One row per site: `time_series_id` (Int32), `h3_index` (Int64), and `latitude` and
            `longitude` (Float64). Each site takes the weather of the H3 cell its row names, so the
            caller chooses the cell.
        source_columns: Variable name to the `nwp` column it is read from, in the order the columns
            are read. A column kept under its own name maps to itself.

    Returns:
        One row per (`nwp_init_time`, `time_series_id`, `ensemble_member`, `valid_time`):
        `nwp_init_time` and `valid_time` (Datetime, UTC), `time_series_id`, `ensemble_member`, and
        one column per `source_columns` key.
    """
    native = (
        nwp.select(
            "h3_index", "init_time", "ensemble_member", "valid_time", *source_columns.values()
        )
        .join(sites.lazy().select("time_series_id", "h3_index"), on="h3_index", how="inner")
        # `_upsample_nwp_to_half_hourly` raises on any column that is neither a weather variable
        # nor one of its resampling keys, so the cell identifier goes and the run's key is renamed.
        .drop("h3_index")
        .rename({"init_time": "nwp_init_time"})
    )
    half_hourly = _upsample_nwp_to_half_hourly(
        native,
        solar_coordinates=sites.lazy().select("time_series_id", "latitude", "longitude"),
        # One run with an unusual radiation lead leaves its radiation null rather than failing.
        strict_radiation_schedule=False,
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
        One row per (`nwp_init_time`, `time_series_id`, `valid_time`) for valid times after the
        run's initialisation time plus `origin_offset`, up to and including `horizon` after that,
        sorted by those keys: the keys, then `mean_<variable>` for each variable, then
        `std_<variable>` for each variable (Float32).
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
