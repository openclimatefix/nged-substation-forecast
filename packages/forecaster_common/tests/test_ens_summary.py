"""Tests of the ENS member upsample and summary."""

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
from forecaster_common.ens_summary import summarise_members, upsample_members

_INIT = datetime(2026, 4, 17, tzinfo=UTC)
_SITES = pl.DataFrame(
    {
        "time_series_id": [7],
        "h3_index": [599686042433355775],
        "latitude": [52.5],
        "longitude": [-1.9],
    },
    schema={
        "time_series_id": pl.Int32,
        "h3_index": pl.Int64,
        "latitude": pl.Float64,
        "longitude": pl.Float64,
    },
)


def _nwp(members: dict[int, tuple[float, float]]) -> pl.LazyFrame:
    """Hourly rows of one run in the site's cell, each member holding constant values."""
    valid = [_INIT + timedelta(hours=h) for h in range(25)]
    frames = [
        pl.DataFrame(
            {
                "init_time": _INIT,
                "valid_time": valid,
                "ensemble_member": member,
                "h3_index": _SITES["h3_index"][0],
                "temperature_2m": temperature,
                "pressure_surface": pressure,
            }
        )
        for member, (temperature, pressure) in members.items()
    ]
    return (
        pl.concat(frames)
        .with_columns(
            pl.col("init_time", "valid_time").cast(pl.Datetime("us", "UTC")),
            pl.col("ensemble_member").cast(pl.Int8),
            pl.col("temperature_2m", "pressure_surface").cast(pl.Float32),
        )
        .lazy()
    )


def _summary(nwp: pl.LazyFrame, *, origin_offset: timedelta, horizon: timedelta) -> pl.DataFrame:
    half_hourly = upsample_members(
        nwp=nwp, sites=_SITES, source_columns={"t": "temperature_2m", "p": "pressure_surface"}
    )
    return summarise_members(
        half_hourly.with_columns(product=pl.col("t") * pl.col("p")),
        variables=("t", "product"),
        origin_offset=origin_offset,
        horizon=horizon,
    ).collect()


def test_a_variable_derived_per_member_is_summarised_with_the_population_std() -> None:
    summary = _summary(
        _nwp({0: (1.0, 2.0), 1: (3.0, 4.0)}),
        origin_offset=timedelta(hours=3),
        horizon=timedelta(days=1),
    )
    assert summary.columns == [
        "nwp_init_time", "time_series_id", "valid_time", "mean_t", "mean_product", "std_t",
        "std_product",
    ]  # fmt: skip
    assert summary["time_series_id"].unique().to_list() == [7]
    # The per-member products are 2 and 12: their mean is 7, where the product of the member
    # means (2 and 3) would be 6.
    np.testing.assert_allclose(summary["mean_product"].to_numpy(), 7.0, rtol=1e-6)
    np.testing.assert_allclose(summary["std_product"].to_numpy(), 5.0, rtol=1e-6)
    np.testing.assert_allclose(summary["mean_t"].to_numpy(), 2.0, rtol=1e-6)
    # The population standard deviation of 1 and 3; the sample one would be about 1.41.
    np.testing.assert_allclose(summary["std_t"].to_numpy(), 1.0, rtol=1e-6)
    assert all(summary[column].dtype == pl.Float32 for column in summary.columns[3:])


def test_the_summary_keeps_valid_times_after_the_origin_up_to_the_horizon() -> None:
    summary = _summary(
        _nwp({0: (1.0, 2.0)}), origin_offset=timedelta(hours=3), horizon=timedelta(hours=2)
    )
    # The input holds every half-hour from init to init + 24 hours, so the row at the origin,
    # init + 3 hours, and the row after the horizon, init + 5.5 hours, are both present and dropped.
    assert summary["valid_time"].to_list() == [
        _INIT + timedelta(hours=hours) for hours in (3.5, 4.0, 4.5, 5.0)
    ]
