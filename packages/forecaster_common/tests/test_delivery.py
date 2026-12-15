"""Tests of the delivery rows: the bounds, the 14-day window, and the stamped columns."""

from datetime import UTC, datetime, timedelta
from typing import Final

import patito as pt
import polars as pl
import pytest
from contracts.power_schemas import POWER_FCST_QUANTILE_COLUMNS
from forecaster_common.bundle import BundleRelease
from forecaster_common.delivery import FORECAST_HORIZON, delivery_rows
from forecaster_common.served import ServedSites

_DAY: Final[datetime] = datetime(2026, 4, 17, tzinfo=UTC)
_INIT: Final[datetime] = _DAY + timedelta(hours=12)
_RELEASE: Final[BundleRelease] = BundleRelease(
    model_release=7,
    research_commit="abc123",
    refit_month="2026-04",
    refit_time_utc=datetime(2026, 4, 1, tzinfo=UTC),
)
_NAME: Final[str] = "an_experiment"


def _sites(*rows: tuple[int, float, str, float | None]) -> pt.DataFrame[ServedSites]:
    return ServedSites.validate(
        pl.DataFrame(
            rows,
            schema=["time_series_id", "capacity_mw", "unit", "max_fraction_of_capacity"],
            orient="row",
        ).cast({"time_series_id": pl.Int32, "max_fraction_of_capacity": pl.Float64})
    )


_FIRST: Final[datetime] = _INIT + timedelta(minutes=30)


def _quantiles(*rows: tuple[int, datetime, float]) -> pl.DataFrame:
    """One row per (series, valid time, value); every quantile column of a row holds its value."""
    return pl.DataFrame(
        {
            "time_series_id": [series for series, _, _ in rows],
            "valid_time": [time for _, time, _ in rows],
            **{column: [value for _, _, value in rows] for column in POWER_FCST_QUANTILE_COLUMNS},
        },
        schema={
            "time_series_id": pl.Int32,
            "valid_time": pl.Datetime("us", "UTC"),
            **dict.fromkeys(POWER_FCST_QUANTILE_COLUMNS, pl.Float64),
        },
    )


def _deliver(
    quantiles_mw: pl.DataFrame,
    sites: pt.DataFrame[ServedSites],
    *,
    weather_init_time: datetime | None = _DAY,
) -> pt.DataFrame:
    return delivery_rows(
        quantiles_mw=quantiles_mw,
        sites=sites,
        release=_RELEASE,
        model_name="a_model",
        experiment_name=_NAME,
        weather_init_time=weather_init_time,
        nwp_init_time=_DAY,
    )


def test_an_mva_series_is_floored_at_zero_and_a_mw_series_is_not() -> None:
    sites = _sites((1, 10.0, "MVA", None), (2, 10.0, "MW", None))
    rows = _deliver(_quantiles((1, _FIRST, -3.0), (2, _FIRST, -3.0)), sites)
    assert rows.filter(pl.col("time_series_id") == 1)["power_fcst_p50"].to_list() == [0.0]
    assert rows.filter(pl.col("time_series_id") == 2)["power_fcst_p50"].to_list() == [-3.0]


def test_the_mva_floor_applies_to_megavolt_amperes_after_the_capacity_multiplication() -> None:
    capacity = 20.0
    sites = _sites((1, capacity, "MVA", None))
    second = _FIRST + timedelta(minutes=30)
    # A negative fraction of capacity is floored, and a positive one passes through unchanged.
    rows = _deliver(_quantiles((1, _FIRST, -0.15 * capacity), (1, second, 0.4 * capacity)), sites)
    assert rows["power_fcst_p50"].to_list() == pytest.approx([0.0, 8.0])


def test_the_upper_bound_clips_the_quantiles_and_a_null_bound_leaves_them() -> None:
    sites = _sites((1, 10.0, "MW", 1.025), (2, 10.0, "MW", None))
    rows = _deliver(_quantiles((1, _FIRST, 12.0), (2, _FIRST, 12.0)), sites)
    assert rows.filter(pl.col("time_series_id") == 1)["power_fcst_p99"].to_list() == pytest.approx(
        [10.25]
    )
    assert rows.filter(pl.col("time_series_id") == 2)["power_fcst_p99"].to_list() == [12.0]


def test_the_window_keeps_valid_times_after_the_origin_and_before_the_14th_day() -> None:
    sites = _sites((1, 10.0, "MW", None))
    last = _INIT + FORECAST_HORIZON
    times = [_INIT, _FIRST, last - timedelta(minutes=30), last]
    rows = _deliver(_quantiles(*[(1, time, 1.0) for time in times]), sites)
    assert rows["valid_time"].to_list() == times[1:3]


def test_the_rows_carry_the_stamped_columns_with_the_contract_dtypes() -> None:
    rows = _deliver(_quantiles((1, _FIRST, 1.0)), _sites((1, 10.0, "MW", None)))
    (row,) = rows.to_dicts()
    assert row["ml_flow_experiment_id"] is None
    assert row["nwp_init_time"] == _DAY
    assert row["power_fcst_model_name"] == "a_model"
    assert row["experiment_name"] == _NAME
    assert row["power_fcst_model_version"] == 7
    assert row["power_fcst_init_time"] == _INIT
    assert row["fold_id"] == "live"
    assert rows.schema["power_fcst_p50"] == pl.Float32
    assert rows.schema["power_fcst_model_version"] == pl.Int16
    assert rows.schema["ml_flow_experiment_id"] == pl.Int32


def test_a_forecast_with_no_weather_run_is_stamped_with_a_null_nwp_init_time() -> None:
    rows = _deliver(
        _quantiles((1, _FIRST, 1.0)), _sites((1, 10.0, "MW", None)), weather_init_time=None
    )
    assert rows["nwp_init_time"].is_null().all()


def test_the_rows_keep_the_order_of_the_quantiles() -> None:
    sites = _sites((1, 10.0, "MW", None), (2, 10.0, "MW", None))
    second = _FIRST + timedelta(minutes=30)
    quantiles = _quantiles((2, _FIRST, 1.0), (2, second, 2.0), (1, _FIRST, 3.0), (1, second, 4.0))
    rows = _deliver(quantiles, sites)
    assert rows["time_series_id"].to_list() == [2, 2, 1, 1]
    assert rows["power_fcst_p50"].to_list() == [1.0, 2.0, 3.0, 4.0]


def test_an_empty_forecast_raises_naming_the_forecaster() -> None:
    sites = _sites((1, 10.0, "MW", None))
    with pytest.raises(ValueError, match=f"{_NAME} forecast no rows"):
        _deliver(_quantiles((1, _FIRST, 1.0)).clear(), sites)


def test_a_time_series_the_bundle_does_not_list_raises_naming_the_forecaster() -> None:
    sites = _sites((1, 10.0, "MW", None))
    with pytest.raises(ValueError, match=rf"{_NAME} forecast time series \[2\]"):
        _deliver(_quantiles((1, _FIRST, 1.0), (2, _FIRST, 1.0)), sites)
