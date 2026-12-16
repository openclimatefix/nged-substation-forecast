"""Tests of the ENS member upsample and summary."""

from datetime import UTC, datetime, timedelta

import numpy as np
import patito as pt
import polars as pl
from contracts.weather_schemas import Nwp, NwpSite
from forecaster_common.nwp_ens_processing import summarise_members, upsample_members
from scipy.interpolate import PchipInterpolator

_INIT = datetime(2026, 4, 17, tzinfo=UTC)
_SITES = NwpSite.DataFrame(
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
        nwp=pt.LazyFrame.from_existing(nwp).set_model(Nwp),
        sites=_SITES,
        source_columns={"t": "temperature_2m", "p": "pressure_surface"},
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
    # The per-member products are 2 and 12: their mean is 7, where the product of the member
    # means (2 and 3) would be 6.
    np.testing.assert_allclose(summary["mean_product"].to_numpy(), 7.0, rtol=1e-6)
    # The population standard deviation of 2 and 12; the sample one would be about 7.07.
    np.testing.assert_allclose(summary["std_product"].to_numpy(), 5.0, rtol=1e-6)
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


def test_the_summary_drops_a_cell_with_no_site_and_is_sorted_by_valid_time() -> None:
    other_cell = _nwp({0: (5.0, 6.0)}).with_columns(h3_index=pl.lit(1, dtype=pl.Int64))
    summary = _summary(
        pl.concat([_nwp({0: (1.0, 2.0)}), other_cell]),
        origin_offset=timedelta(hours=3),
        horizon=timedelta(days=1),
    )
    # The 42 half-hours from init + 3.5 hours to the run's last valid time, init + 24 hours.
    assert summary["time_series_id"].to_list() == [7] * 42
    assert summary["valid_time"].is_sorted()


def _wind_run() -> pl.LazyFrame:
    """One member whose eastward 100 m wind rises and falls over four 3-hourly stamps."""
    return pl.LazyFrame(
        {
            "init_time": [_INIT] * 4,
            "valid_time": [_INIT + timedelta(hours=h) for h in (0, 3, 6, 9)],
            "ensemble_member": [0] * 4,
            "h3_index": [_SITES["h3_index"][0]] * 4,
            "wind_u_100m": [0.0, 4.0, 5.0, 1.0],
        },
        schema_overrides={
            "init_time": pl.Datetime("us", "UTC"),
            "valid_time": pl.Datetime("us", "UTC"),
            "ensemble_member": pl.Int8,
            "wind_u_100m": pl.Float64,
        },
    )


def test_upsample_members_passes_pchip_wind_components_through() -> None:
    upsampled = (
        upsample_members(
            nwp=pt.LazyFrame.from_existing(_wind_run()).set_model(Nwp),
            sites=_SITES,
            source_columns={"u100": "wind_u_100m"},
            pchip_wind_components=True,
        )
        .collect()
        .sort("valid_time")["u100"]
        .to_numpy()
    )
    np.testing.assert_allclose(
        upsampled,
        PchipInterpolator([0.0, 3.0, 6.0, 9.0], [0.0, 4.0, 5.0, 1.0])(np.arange(0.0, 9.5, 0.5)),
        rtol=0,
        atol=1e-9,
    )


def test_upsample_members_interpolates_the_wind_components_linearly_by_default() -> None:
    upsampled = (
        upsample_members(
            nwp=pt.LazyFrame.from_existing(_wind_run()).set_model(Nwp),
            sites=_SITES,
            source_columns={"u100": "wind_u_100m"},
        )
        .collect()
        .sort("valid_time")["u100"]
        .to_numpy()
    )
    np.testing.assert_allclose(
        upsampled,
        np.interp(np.arange(0.0, 9.5, 0.5), [0.0, 3.0, 6.0, 9.0], [0.0, 4.0, 5.0, 1.0]),
        rtol=0,
        atol=1e-9,
    )
