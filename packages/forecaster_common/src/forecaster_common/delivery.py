"""Turn a forecaster's quantiles in megawatts into the validated rows of `power_forecasts`.

Every live forecaster returns its quantiles in megawatts (or megavolt-amperes) at the 13 delivery
levels. `delivery_rows` bounds the quantiles, keeps the 14-day window after the 12:00 UTC origin,
and stamps the columns that identify the forecast, so the bounds and the stamp live in one place.
"""

from datetime import datetime, timedelta
from typing import Final

import patito as pt
import polars as pl
from contracts.power_schemas import POWER_FCST_QUANTILE_COLUMNS, PowerForecast

from forecaster_common.bundle import BundleRelease
from forecaster_common.served import ServedSites

FORECAST_INIT_HOUR_UTC: Final[int] = 12
"""`power_fcst_init_time` is the partition's date at 12:00 UTC: the contract origin."""

FORECAST_HORIZON: Final[timedelta] = timedelta(days=14)
"""The rows keep the valid times strictly after `power_fcst_init_time` and strictly before
`power_fcst_init_time + FORECAST_HORIZON`: 671 half-hours, from 12:30 UTC to 11:30 UTC 14 days
later."""


def delivery_rows(
    *,
    quantiles_mw: pl.DataFrame,
    sites: pt.DataFrame[ServedSites],
    release: BundleRelease,
    model_name: str,
    experiment_name: str,
    weather_init_time: datetime | None,
    nwp_init_time: datetime,
) -> pt.DataFrame[PowerForecast]:
    """Return the `PowerForecast` rows of one forecast, at the 12:00 UTC origin.

    Clips each quantile at zero for an `MVA` series, because apparent power cannot be negative, and
    at `max_fraction_of_capacity` times `capacity_mw` for a series where `max_fraction_of_capacity`
    is not null. A `MW` series has no lower bound, because a `MW` series can be negative. The clip
    keeps each row's quantiles in non-decreasing order. The rows keep the valid times strictly after
    `power_fcst_init_time` and strictly before `FORECAST_HORIZON` after it, in the order of
    `quantiles_mw`.

    Args:
        quantiles_mw: `ServedForecast.quantiles_mw`.
        sites: The bundle's sites, whose capacity, unit, and upper bound apply to each series.
        release: The bundle's release, whose number becomes `power_fcst_model_version`.
        model_name: The rows' `power_fcst_model_name`.
        experiment_name: The rows' `experiment_name`, naming the deployment.
        weather_init_time: The ENS run the forecast's weather came from, written as each row's
            `nwp_init_time`; `None` for a forecast from no run, written as null.
        nwp_init_time: The day's 00Z run, which sets `power_fcst_init_time`.

    Returns:
        Validated rows, Float32 quantiles, `fold_id` `"live"`.

    Raises:
        ValueError: If `quantiles_mw` is empty, or holds a `time_series_id` that is not in
            `sites`. An empty `quantiles_mw` and an unknown `time_series_id` are each a bug of ours,
            not a fault of the outside world.
    """
    if quantiles_mw.is_empty():
        msg = f"{experiment_name} forecast no rows: the bundle holds no sites"
        raise ValueError(msg)
    unknown = sorted(set(quantiles_mw["time_series_id"].to_list()) - set(sites["time_series_id"]))
    if unknown:
        msg = f"{experiment_name} forecast time series {unknown} that its bundle does not list"
        raise ValueError(msg)
    init = nwp_init_time + timedelta(hours=FORECAST_INIT_HOUR_UTC)
    upper_bound = pl.col("max_fraction_of_capacity") * pl.col("capacity_mw")
    bounded = [
        # Polars orders NaN above every number, so a NaN must be excluded or it would be clipped.
        pl.when(upper_bound.is_not_null() & ~floored.is_nan() & (floored > upper_bound))
        .then(upper_bound)
        .otherwise(floored)
        .cast(pl.Float32)
        .alias(column)
        for column in POWER_FCST_QUANTILE_COLUMNS
        for floored in [
            pl.when(pl.col("unit") == "MVA")
            .then(pl.col(column).clip(lower_bound=0.0))
            .otherwise(pl.col(column))
        ]
    ]
    rows = (
        quantiles_mw.join(
            sites.select("time_series_id", "capacity_mw", "unit", "max_fraction_of_capacity"),
            on="time_series_id",
            how="inner",
            maintain_order="left",
        )
        .filter(pl.col("valid_time") > init, pl.col("valid_time") < init + FORECAST_HORIZON)
        .select(
            "valid_time",
            "time_series_id",
            *bounded,
            ml_flow_experiment_id=pl.lit(None, dtype=pl.Int32),
            nwp_init_time=pl.lit(weather_init_time, dtype=pl.Datetime("us", "UTC")),
            power_fcst_model_name=pl.lit(model_name),
            experiment_name=pl.lit(experiment_name),
            power_fcst_model_version=pl.lit(release.model_release, dtype=pl.Int16),
            power_fcst_init_time=pl.lit(init, dtype=pl.Datetime("us", "UTC")),
            fold_id=pl.lit("live"),
        )
    )
    return PowerForecast.validate(rows)
