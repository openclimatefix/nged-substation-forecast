"""The degradation message of the solar forecast's outputs, which only the farms have.

The weather run's own checks are shared by every forecaster and live in
`forecaster_common.weather_run`. The check here reports the daylight half-hours that took the
climatology table although a weather run covered them.
"""

from datetime import datetime

import polars as pl

from solar_forecaster.bundle import SolarFarmBundle
from solar_forecaster.inputs import InputMatrix


def climatology_rows_within_the_trained_lead(
    *, matrix: InputMatrix, assembled: pl.DataFrame, bundle: SolarFarmBundle
) -> pl.DataFrame:
    """Return the climatology rows that the run's age does not explain.

    A daylight half-hour within the run's trained lead takes climatology only because no member of
    the run has a finite value there for one of the inputs: a radiation lead is missing, the farm's
    cell is missing, or the run stops short.

    Args:
        matrix: The forecast's inputs, whose `lead_hours` places each row.
        assembled: `solar_forecaster.forecast.assemble`'s output, row for row with `matrix.rows`.
        bundle: The bundle's trained lead.

    Returns:
        One row per farm with such half-hours: `time_series_id` (Int32) and `n` (UInt32).
    """
    within_lead = (matrix.rows["lead_hours"] <= bundle.trained_lead_hours).fill_null(value=False)
    return (
        assembled.filter(pl.col("from_climatology") & within_lead)
        .group_by("time_series_id")
        .agg(n=pl.len())
        .sort("time_series_id")
    )


def climatology_rows_message(
    *,
    unexplained: pl.DataFrame,
    nwp_init_time: datetime,
    weather_init_time: datetime | None,
) -> str | None:
    """Return the message counting the climatology rows within the trained lead, or `None`."""
    if unexplained.is_empty() or weather_init_time is None:
        return None
    by_series = ", ".join(f"{series}: {n}" for series, n in unexplained.iter_rows())
    return (
        f"for the {nwp_init_time.date().isoformat()} partition filled {unexplained['n'].sum()}"
        " daylight half-hour(s) within the trained lead of the"
        f" {weather_init_time.date().isoformat()} 00Z ENS run from the climatology table, because"
        " no member of that run has a finite value there for one of the inputs: a missing or"
        " non-finite radiation lead, a missing cell, or a run that stops short. Half-hours by"
        f" time series: {by_series}."
    )
