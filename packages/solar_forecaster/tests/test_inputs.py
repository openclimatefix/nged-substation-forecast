"""Tests of the forecast's input columns."""

import math
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest
from _solar_farm_nn_v1_bundle_test_data import FARMS, native_frame, run_records
from forecaster_common.sun_position import solar_position
from solar_forecaster.bundle import PhysicsConfig, SolarFarmBundle
from solar_forecaster.inputs import (
    FORECAST_HALF_HOURS,
    InputMatrix,
    build_inputs,
    faiman_cell_temperature,
    physics_lite,
    relative_humidity,
)

_DAY = datetime(2026, 6, 17, tzinfo=UTC)
_ORIGIN = _DAY + timedelta(hours=12)

_PHYSICS = PhysicsConfig(
    faiman_u0=25.0,
    faiman_u1=6.84,
    temperature_coefficient_per_c=-0.004,
    reference_irradiance_w_m2=1000.0,
    reference_cell_temperature_c=25.0,
    clip=(0.0, 1.0),
    magnus_a=17.625,
    magnus_b_c=243.04,
)


def _evaluate(expression: pl.Expr, **columns: list[float]) -> list[float]:
    return pl.DataFrame(columns).select(out=expression)["out"].to_list()


def test_physics_lite_matches_formula() -> None:
    cell = _evaluate(
        faiman_cell_temperature(
            ghi=pl.col("ghi"), temp=pl.col("temp"), wind=pl.col("wind"), physics=_PHYSICS
        ),
        ghi=[500.0],
        temp=[10.0],
        wind=[2.0],
    )
    assert cell == pytest.approx([10.0 + 500.0 / (25.0 + 6.84 * 2.0)])
    power = _evaluate(
        physics_lite(ghi=pl.col("ghi"), cell=pl.col("cell"), physics=_PHYSICS),
        ghi=[500.0, 2000.0, -10.0],
        cell=[35.0, 25.0, 25.0],
    )
    # The first is 0.5 × (1 − 0.004 × 10); the second and third clip at 1 and 0.
    assert power == pytest.approx([0.48, 1.0, 0.0])


def test_relative_humidity_magnus() -> None:
    humidity = _evaluate(
        relative_humidity(temp=pl.col("temp"), dew_point=pl.col("dew"), physics=_PHYSICS),
        temp=[12.0, 20.0, 10.0],
        dew=[12.0, 10.0, 15.0],
    )
    expected = 100.0 * math.exp(17.625 * 10.0 / 253.04 - 17.625 * 20.0 / 263.04)
    # A dew point above the temperature is clipped at 100.
    assert humidity == pytest.approx([100.0, expected, 100.0])


def _inputs(
    bundle: SolarFarmBundle, members: dict[int, dict[str, float]], *, weather_days_back: int = 0
) -> InputMatrix:
    """Build the day's inputs from one run whose members hold the given constant values."""
    init_time = _DAY - timedelta(days=weather_days_back)
    native = native_frame(run_records(init_time, members=tuple(members)))
    for member, values in members.items():
        native = native.with_columns(
            pl.when(pl.col("ensemble_member") == member)
            .then(pl.lit(value, dtype=pl.Float32))
            .otherwise(pl.col(column))
            .alias(column)
            for column, value in values.items()
        )
    return build_inputs(
        native=native, bundle=bundle, weather_init_time=init_time, power_fcst_init_time=_ORIGIN
    )


def test_wind_speed_derived_per_member_before_averaging(bundle: SolarFarmBundle) -> None:
    opposite = {
        0: {"wind_u_10m": 3.0, "wind_v_10m": 4.0},
        1: {"wind_u_10m": -3.0, "wind_v_10m": -4.0},
    }
    rows = _inputs(bundle, opposite).rows
    # The mean of the components is zero, but each member blows at 5 m/s.
    np.testing.assert_allclose(rows["wind_mean"].to_numpy(), 5.0, rtol=1e-6)
    np.testing.assert_allclose(rows["wind_sd"].to_numpy(), 0.0, atol=1e-6)


def test_relative_humidity_from_ensemble_means(bundle: SolarFarmBundle) -> None:
    members = {
        0: {"temperature_2m": 0.0, "dew_point_temperature_2m": -20.0},
        1: {"temperature_2m": 30.0, "dew_point_temperature_2m": 30.0},
    }
    rows = _inputs(bundle, members).rows
    of_means = _evaluate(
        relative_humidity(temp=pl.col("temp"), dew_point=pl.col("dew"), physics=_PHYSICS),
        temp=[15.0],
        dew=[5.0],
    )[0]
    mean_of_each = np.mean(
        _evaluate(
            relative_humidity(temp=pl.col("temp"), dew_point=pl.col("dew"), physics=_PHYSICS),
            temp=[0.0, 30.0],
            dew=[-20.0, 30.0],
        )
    )
    np.testing.assert_allclose(rows["relative_humidity"].to_numpy(), of_means, rtol=1e-6)
    assert abs(of_means - mean_of_each) > 5.0


def test_spread_is_population_standard_deviation(bundle: SolarFarmBundle) -> None:
    rows = _inputs(bundle, {0: {"temperature_2m": 10.0}, 1: {"temperature_2m": 20.0}}).rows
    # The population standard deviation of 10 and 20; the sample one would be about 7.07.
    np.testing.assert_allclose(rows["temp_sd"].to_numpy(), 5.0, rtol=1e-6)


def test_physics_lite_and_cell_temperature_per_member(bundle: SolarFarmBundle) -> None:
    bright, dark = (
        {"downward_short_wave_radiation_flux_surface": 2000.0},
        {"downward_short_wave_radiation_flux_surface": 0.0},
    )
    rows = _inputs(bundle, {0: bright, 1: dark}).rows.filter(
        pl.col("ghi_mean").is_between(1100.0, 3000.0)
    )
    assert rows.height > 0
    # One member clips at 1 and the other is 0, where physics-lite power of the mean shortwave
    # would clip at 1.
    np.testing.assert_allclose(rows["pl_mean"].to_numpy(), 0.5, rtol=1e-12)
    np.testing.assert_allclose(rows["pl_sd"].to_numpy(), 0.5, rtol=1e-6)


def test_daylight_at_end_label_minus_15_minutes(bundle: SolarFarmBundle) -> None:
    rows = _inputs(bundle, {0: {}, 1: {}}).rows.filter(pl.col("time_series_id") == 21)
    stamps = rows["valid_time"].dt.epoch("us").to_numpy()
    farm = FARMS[0]

    def zenith(offset_minutes: int) -> np.ndarray:
        return solar_position(
            microseconds=stamps + offset_minutes * 60_000_000,
            latitude=farm["latitude"],
            longitude=farm["longitude"],
            altitude_m=farm["altitude_m"],
            pressure_pa=farm["pressure_pa"],
        )[0]

    daylight = rows["daylight"].to_numpy()
    np.testing.assert_array_equal(daylight, zenith(-15) < 90.0)
    # At sunrise and sunset the midpoint and the end label disagree.
    assert (daylight != (zenith(0) < 90.0)).any()
    np.testing.assert_allclose(rows["elevation_deg"].to_numpy(), 90.0 - zenith(-15))


def test_every_half_hour_of_14_days_is_a_row_and_leads_past_the_trained_lead_are_uncovered(
    bundle: SolarFarmBundle,
) -> None:
    rows = _inputs(bundle, {0: {}, 1: {}}, weather_days_back=2).rows
    assert rows.group_by("time_series_id").len()["len"].to_list() == [FORECAST_HALF_HOURS] * 2
    first = rows.filter(pl.col("time_series_id") == 21)
    assert first["valid_time"][0] == _DAY + timedelta(hours=12, minutes=30)
    assert first["valid_time"][-1] == _DAY + timedelta(days=14, hours=11, minutes=30)
    # The run 2 days old reaches 347.5 hours at 11:30 UTC 12 days after the day's run, so the last
    # 2 days of each farm are uncovered.
    assert first["covered"].to_list() == [True] * (FORECAST_HALF_HOURS - 96) + [False] * 96
    assert first["lead_hours"][0] == 60.5


def _with_nan_radiation(native: pl.DataFrame, *, members: tuple[int, ...]) -> pl.DataFrame:
    """Set the radiation of `members` to NaN at lead 36 hours."""
    radiation = "downward_short_wave_radiation_flux_surface"
    return native.with_columns(
        pl.when(
            pl.col("valid_time") == _DAY + timedelta(hours=36),
            pl.col("ensemble_member").is_in(members),
        )
        .then(float("nan"))
        .otherwise(pl.col(radiation))
        .alias(radiation)
    )


def test_one_members_nan_value_is_left_out_of_the_member_mean(bundle: SolarFarmBundle) -> None:
    native = native_frame(run_records(_DAY))
    rows = build_inputs(
        native=_with_nan_radiation(native, members=(1,)), bundle=bundle, weather_init_time=_DAY,
        power_fcst_init_time=_ORIGIN,
    ).rows  # fmt: skip
    member_0 = build_inputs(
        native=native.filter(pl.col("ensemble_member") == 0), bundle=bundle,
        weather_init_time=_DAY, power_fcst_init_time=_ORIGIN,
    ).rows  # fmt: skip
    affected = (_DAY + timedelta(hours=33) < rows["valid_time"]) & (
        rows["valid_time"] <= _DAY + timedelta(hours=36)
    )
    assert affected.any()
    assert rows["covered"].all()
    np.testing.assert_allclose(
        rows.filter(affected)["ghi_mean"].to_numpy(),
        member_0.filter(affected)["ghi_mean"].to_numpy(),
    )


def test_a_lead_with_no_finite_radiation_leaves_its_rows_uncovered(bundle: SolarFarmBundle) -> None:
    native = _with_nan_radiation(native_frame(run_records(_DAY)), members=(0, 1))
    rows = build_inputs(
        native=native, bundle=bundle, weather_init_time=_DAY, power_fcst_init_time=_ORIGIN
    ).rows
    uncovered = rows.filter(~pl.col("covered"))
    assert uncovered.height > 0
    assert uncovered["ghi_mean"].is_null().all()
    assert rows.filter(pl.col("covered"))["ghi_mean"].is_finite().all()


def test_each_feature_column_takes_its_own_summary(bundle: SolarFarmBundle) -> None:
    member = {
        "temperature_2m": 10.0,
        "wind_u_10m": 3.0,
        "wind_v_10m": 4.0,
        "precipitation_surface": 2.0**-13,
        "pressure_surface": 100_000.0,
    }
    rows = _inputs(bundle, {0: member}).rows.filter(pl.col("ghi_mean") > 100.0)
    assert rows.height > 0
    np.testing.assert_allclose(rows["precipitation"].to_numpy(), 2.0**-13)
    np.testing.assert_allclose(rows["pressure_surface"].to_numpy(), 100_000.0)
    np.testing.assert_allclose(
        rows["cell_mean"].to_numpy(),
        10.0 + rows["ghi_mean"].to_numpy() / (25.0 + 6.84 * 5.0),
        rtol=1e-6,
    )


def test_azimuth_and_day_of_year_columns(bundle: SolarFarmBundle) -> None:
    rows = _inputs(bundle, {0: {}, 1: {}}).rows.filter(pl.col("time_series_id") == 21)
    farm = FARMS[0]
    _, azimuth = solar_position(
        microseconds=rows["valid_time"].dt.epoch("us").to_numpy() - 15 * 60_000_000,
        latitude=farm["latitude"],
        longitude=farm["longitude"],
        altitude_m=farm["altitude_m"],
        pressure_pa=farm["pressure_pa"],
    )
    np.testing.assert_allclose(rows["azimuth_sin"].to_numpy(), np.sin(np.radians(azimuth)))
    np.testing.assert_allclose(rows["azimuth_cos"].to_numpy(), np.cos(np.radians(azimuth)))
    # The day of year is that of the end label, so the half-hour ending 00:00 UTC on 18 June is
    # day 169, not day 168.
    midnight = rows.filter(pl.col("valid_time") == _DAY + timedelta(days=1))
    angle = 169 * 2.0 * math.pi / 366.0
    assert midnight["doy_sin"].item() == pytest.approx(math.sin(angle))
    assert midnight["doy_cos"].item() == pytest.approx(math.cos(angle))


def test_a_non_finite_calibrator_only_input_leaves_its_rows_uncovered(
    bundle: SolarFarmBundle,
) -> None:
    # `weather_to_power` reads only the sun's elevation, so only the calibrator's `ghi_sd` is left
    # to be null under a radiation lead missing from every member.
    sun_only = replace(
        bundle, weather_to_power=replace(bundle.weather_to_power, columns=("elevation_deg",))
    )
    native = _with_nan_radiation(native_frame(run_records(_DAY)), members=(0, 1))
    rows = build_inputs(
        native=native, bundle=sun_only, weather_init_time=_DAY, power_fcst_init_time=_ORIGIN
    ).rows
    no_radiation = rows["ghi_sd"].is_null()
    assert no_radiation.any()
    assert not rows.filter(no_radiation)["covered"].any()
