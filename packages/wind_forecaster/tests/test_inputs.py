"""Tests of the input matrix: the network lead, the masked rows, the cut, and the farm columns."""

from datetime import UTC, datetime, timedelta
from typing import Any, Final

import numpy as np
import polars as pl
import pytest
from _wind_farm_nn_v2_bundle_test_data import (
    CELLS,
    FARMS,
    FILL_VALUES,
    WEATHER_INPUTS,
    native_frame,
    wind_run_records,
)
from polars.testing import assert_frame_equal
from wind_forecaster import inputs
from wind_forecaster.bundle import WindFarmBundle
from wind_forecaster.inputs import InputMatrix, build_inputs

_DAY: Final[datetime] = datetime(2026, 4, 17, tzinfo=UTC)
_ROWS_PER_FARM: Final[int] = 671


def _native(run: datetime = _DAY) -> pl.DataFrame:
    return native_frame(wind_run_records(run))


def _build(
    bundle: WindFarmBundle, native: pl.DataFrame, run: datetime | None = _DAY
) -> InputMatrix:
    return build_inputs(native=native, bundle=bundle, weather_init_time=run, nwp_init_time=_DAY)


def _set(native: pl.DataFrame, *, value: float | None, where: pl.Expr) -> pl.DataFrame:
    """Set `wind_u_10m` to `value` on the rows `where` selects."""
    return native.with_columns(
        wind_u_10m=pl.when(where).then(pl.lit(value, dtype=pl.Float32)).otherwise("wind_u_10m")
    )


def _at(*, hours: int, cell: int = CELLS[1], member: int = 5) -> pl.Expr:
    return (
        (pl.col("valid_time") == _DAY + timedelta(hours=hours))
        & (pl.col("h3_index") == cell)
        & (pl.col("ensemble_member") == member)
    )


def _masked_per_farm(matrix: InputMatrix) -> dict[int, int]:
    return dict(
        matrix.rows.group_by("time_series_id")
        .agg((pl.col("masked") == 1.0).sum())
        .sort("time_series_id")
        .iter_rows()
    )


def _all_farms(count: int) -> dict[int, int]:
    return {farm["time_series_id"]: count for farm in FARMS}


def _masked_after(matrix: InputMatrix, *, end_label: datetime) -> bool:
    """Whether exactly the rows after `end_label`, of every farm, are masked."""
    after = (matrix.rows["valid_time"] > end_label).to_numpy()
    return bool((matrix.masked == after).all())


def test_the_day_run_gives_every_row_unmasked_with_leads_from_3_5_to_338_5_hours(
    bundle: WindFarmBundle,
) -> None:
    matrix = _build(bundle, _native())
    rows = matrix.rows
    assert rows.height == 3 * _ROWS_PER_FARM
    assert not matrix.masked.any()
    contract_lead = (rows["valid_time"] - _DAY).dt.total_microseconds().to_numpy() / 3.6e9
    np.testing.assert_allclose(rows["network_lead_hours"].to_numpy(), contract_lead - 9.0)
    assert rows["network_lead_hours"].min() == 3.5
    assert rows["network_lead_hours"].max() == 338.5
    angle = 2.0 * np.pi * rows["network_lead_hours"].to_numpy() / 24.0
    np.testing.assert_allclose(rows["lead_sin_24h"].to_numpy(), np.sin(angle), atol=1e-12)
    np.testing.assert_allclose(rows["lead_cos_24h"].to_numpy(), np.cos(angle), atol=1e-12)
    np.testing.assert_allclose(
        rows["lead_hours_over_100"].to_numpy(), rows["network_lead_hours"].to_numpy() / 100.0
    )


def test_the_farm_columns_are_one_hot_by_each_farms_input_column(bundle: WindFarmBundle) -> None:
    rows = _build(bundle, _native()).rows
    for farm in FARMS:
        for other in FARMS:
            values = rows.filter(pl.col("time_series_id") == farm["time_series_id"])[
                other["input_column"]
            ]
            assert (values == float(other is farm)).all()


@pytest.mark.parametrize("days_old", [1, 2, 3])
def test_a_stale_run_masks_48_rows_a_day_beyond_347_5_hours_with_leads_from_the_day_run(
    bundle: WindFarmBundle, days_old: int
) -> None:
    run = _DAY - timedelta(days=days_old)
    matrix = _build(bundle, _native(run), run=run)
    assert _masked_per_farm(matrix) == _all_farms(48 * days_old)
    rows = matrix.rows.with_columns(
        day_lead=(pl.col("valid_time") - _DAY).dt.total_microseconds() / 3.6e9 - 9.0,
        run_lead=(pl.col("valid_time") - run).dt.total_microseconds() / 3.6e9 - 9.0,
    )
    masked, unmasked = rows.filter(pl.col("masked") == 1.0), rows.filter(pl.col("masked") == 0.0)
    assert (masked["valid_time"] - run > timedelta(hours=347.5)).all()
    assert (masked["network_lead_hours"] == masked["day_lead"]).all()
    assert (unmasked["network_lead_hours"] == unmasked["run_lead"]).all()
    assert masked.select(WEATHER_INPUTS).unique().rows() == [FILL_VALUES]
    leads = rows["network_lead_hours"].to_numpy()
    assert leads.min() >= 3.5
    assert leads.max() <= 338.5


def test_no_run_masks_every_row_with_leads_from_the_day_run(bundle: WindFarmBundle) -> None:
    matrix = _build(bundle, _native().clear(), run=None)
    assert _masked_per_farm(matrix) == _all_farms(_ROWS_PER_FARM)
    assert matrix.rows["network_lead_hours"].min() == 3.5
    assert matrix.rows["network_lead_hours"].max() == 338.5
    assert matrix.rows.select(WEATHER_INPUTS).unique().rows() == [FILL_VALUES]


@pytest.mark.parametrize(
    "drop",
    [
        pl.col("ensemble_member") == 7,
        (pl.col("ensemble_member") == 7) & (pl.col("h3_index") == CELLS[0]),
        pl.col("h3_index") == CELLS[2],
    ],
    ids=["a member absent from every cell", "a member absent from one cell", "a missing cell"],
)
def test_a_missing_member_or_cell_masks_every_row_of_every_farm_measured_from_the_run(
    bundle: WindFarmBundle, drop: pl.Expr
) -> None:
    matrix = _build(bundle, _native().filter(~drop))
    assert _masked_per_farm(matrix) == _all_farms(_ROWS_PER_FARM)
    assert matrix.rows["network_lead_hours"].min() == 3.5


def test_a_nan_at_step_0_of_one_member_in_one_cell_masks_every_row_without_raising(
    bundle: WindFarmBundle,
) -> None:
    matrix = _build(bundle, _set(_native(), value=float("nan"), where=_at(hours=0)))
    assert _masked_per_farm(matrix) == _all_farms(_ROWS_PER_FARM)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), None], ids=["NaN", "inf", "null"])
def test_a_bad_value_inside_the_run_masks_every_farm_from_that_step_on(
    bundle: WindFarmBundle, value: float | None
) -> None:
    native = _native()
    matrix = _build(bundle, _set(native, value=value, where=_at(hours=96)))
    assert _masked_after(matrix, end_label=_DAY + timedelta(hours=93))
    truncated = _build(bundle, native.filter(pl.col("valid_time") < _DAY + timedelta(hours=96)))
    early = pl.col("valid_time") <= _DAY + timedelta(hours=93)
    assert_frame_equal(matrix.rows.filter(early), truncated.rows.filter(early))


@pytest.mark.parametrize(
    "stop",
    [pl.lit(value=True), pl.col("h3_index") == CELLS[0]],
    ids=["in every cell", "in one cell"],
)
def test_a_run_that_stops_at_72_hours_masks_every_farm_after_the_72_hour_end_label(
    bundle: WindFarmBundle, stop: pl.Expr
) -> None:
    native = _native().filter(~(stop & (pl.col("valid_time") > _DAY + timedelta(hours=72))))
    matrix = _build(bundle, native)
    assert _masked_after(matrix, end_label=_DAY + timedelta(hours=72))


@pytest.mark.parametrize("fault", ["nan", "missing member"])
def test_a_fault_at_the_360_hour_step_alone_changes_no_row(
    bundle: WindFarmBundle, fault: str
) -> None:
    native = _native()
    faulty = (
        _set(native, value=float("nan"), where=_at(hours=360))
        if fault == "nan"
        else native.filter(~_at(hours=360))
    )
    assert_frame_equal(_build(bundle, faulty).rows, _build(bundle, native).rows)


def test_a_fault_at_the_354_hour_step_cuts_the_run_there(bundle: WindFarmBundle) -> None:
    native = _native()
    whole = _build(bundle, native).rows
    cut = _build(bundle, _set(native, value=float("nan"), where=_at(hours=354))).rows
    # No row of the day's run reaches past the 348-hour step kept, so none is masked, but the last
    # interval's PCHIP end slope now comes from one side, so the latest rows' wind inputs move.
    assert (cut["masked"] == 0.0).all()
    late = pl.col("valid_time") > _DAY + timedelta(hours=342)
    assert not cut.filter(late)["speed10_mean"].equals(whole.filter(late)["speed10_mean"])
    early = pl.col("valid_time") <= _DAY + timedelta(hours=336)
    assert_frame_equal(cut.filter(early), whole.filter(early))


def test_a_stale_run_that_stops_at_72_hours_measures_each_masked_row_from_its_own_rule(
    bundle: WindFarmBundle,
) -> None:
    run = _DAY - timedelta(days=1)
    native = _native(run).filter(pl.col("valid_time") <= run + timedelta(hours=72))
    matrix = _build(bundle, native, run=run)
    rows = matrix.rows
    assert _masked_after(matrix, end_label=run + timedelta(hours=72))
    within = rows.filter(pl.col("valid_time") - run <= timedelta(hours=347.5))
    beyond = rows.filter(pl.col("valid_time") - run > timedelta(hours=347.5))
    assert beyond.height == 3 * 48
    run_lead = (within["valid_time"] - run).dt.total_microseconds().to_numpy() / 3.6e9 - 9.0
    day_lead = (beyond["valid_time"] - _DAY).dt.total_microseconds().to_numpy() / 3.6e9 - 9.0
    np.testing.assert_array_equal(within["network_lead_hours"].to_numpy(), run_lead)
    np.testing.assert_array_equal(beyond["network_lead_hours"].to_numpy(), day_lead)


@pytest.mark.parametrize("bad", [None, float("nan")], ids=["null", "NaN"])
def test_a_summary_that_is_not_finite_after_the_join_masks_its_row(
    bundle: WindFarmBundle, monkeypatch: pytest.MonkeyPatch, bad: float | None
) -> None:
    real = inputs.member_summary
    target = _DAY + timedelta(hours=24)

    def broken(**kwargs: Any) -> pl.DataFrame:
        summary = real(**kwargs)
        return summary.with_columns(
            temp_sd=pl.when(pl.col("valid_time") == target)
            .then(pl.lit(bad, dtype=pl.Float32))
            .otherwise("temp_sd")
        )

    monkeypatch.setattr(inputs, "member_summary", broken)
    matrix = _build(bundle, _native())
    rows = matrix.rows
    masked = rows.filter(pl.col("masked") == 1.0)
    assert masked["valid_time"].unique().to_list() == [target]
    assert masked.height == 3
    assert masked.select(WEATHER_INPUTS).unique().rows() == [FILL_VALUES]
