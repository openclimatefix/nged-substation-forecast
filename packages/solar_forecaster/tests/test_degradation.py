"""Tests of the solar forecast's degradation message and the rows it counts."""

from datetime import UTC, datetime
from typing import Final

import polars as pl
from solar_forecaster.bundle import SolarFarmBundle
from solar_forecaster.degradation import (
    climatology_rows_message,
    climatology_rows_within_the_trained_lead,
)
from solar_forecaster.inputs import InputMatrix

_DAY: Final[datetime] = datetime(2026, 4, 17, tzinfo=UTC)


def test_the_climatology_rows_within_the_trained_lead_include_the_last_trained_lead(
    bundle: SolarFarmBundle,
) -> None:
    matrix = InputMatrix(rows=pl.DataFrame({"lead_hours": [347.5, 348.0]}))
    assembled = pl.DataFrame(
        {"time_series_id": [21, 21], "from_climatology": [True, True]},
        schema={"time_series_id": pl.Int32, "from_climatology": pl.Boolean},
    )
    unexplained = climatology_rows_within_the_trained_lead(
        matrix=matrix, assembled=assembled, bundle=bundle
    )
    assert unexplained.rows() == [(21, 1)]


def test_the_climatology_rows_within_the_trained_lead_are_named_by_time_series() -> None:
    unexplained = pl.DataFrame(
        {"time_series_id": [21, 22], "n": [3, 4]},
        schema={"time_series_id": pl.Int32, "n": pl.UInt32},
    )
    assert climatology_rows_message(
        unexplained=unexplained, nwp_init_time=_DAY, weather_init_time=_DAY
    ) == (
        "for the 2026-04-17 partition filled 7 daylight half-hour(s) within the trained lead of"
        " the 2026-04-17 00Z ENS run from the climatology table, because no member of that run"
        " has a finite value there for one of the inputs: a missing or non-finite radiation lead,"
        " a missing cell, or a run that stops short. Half-hours by time series: 21: 3, 22: 4."
    )


def test_no_climatology_rows_or_no_weather_run_reports_nothing() -> None:
    unexplained = pl.DataFrame(
        {"time_series_id": [21], "n": [3]}, schema={"time_series_id": pl.Int32, "n": pl.UInt32}
    )
    assert (
        climatology_rows_message(
            unexplained=unexplained.clear(), nwp_init_time=_DAY, weather_init_time=_DAY
        )
        is None
    )
    assert (
        climatology_rows_message(
            unexplained=unexplained, nwp_init_time=_DAY, weather_init_time=None
        )
        is None
    )
