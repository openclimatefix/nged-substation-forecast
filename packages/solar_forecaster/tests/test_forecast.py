"""Tests of the two stages and of the assembly of the forecast."""

import math
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from _solar_farm_nn_v1_bundle_test_data import climatology_value, native_frame, run_records
from contracts.common import DELIVERY_QUANTILES
from contracts.power_schemas import POWER_FCST_QUANTILE_COLUMNS
from solar_forecaster.bundle import MEDIAN_INDEX, SolarFarmBundle
from solar_forecaster.forecast import (
    StageQuantiles,
    assemble,
    calibrate,
    calibrator_forward,
    calibrator_inputs,
    weather_to_power_forward,
    weather_to_power_quantiles,
)
from solar_forecaster.inputs import FORECAST_HALF_HOURS, InputMatrix, build_inputs

_DAY = datetime(2026, 6, 17, tzinfo=UTC)
_ORIGIN = _DAY + timedelta(hours=12)
_LEVELS = len(DELIVERY_QUANTILES)


def _matrix(bundle: SolarFarmBundle, *, weather_days_back: int = 0) -> InputMatrix:
    init_time = _DAY - timedelta(days=weather_days_back)
    return build_inputs(
        native=native_frame(run_records(init_time)),
        bundle=bundle,
        weather_init_time=init_time,
        power_fcst_init_time=_ORIGIN,
    )


def _forecast(bundle: SolarFarmBundle, matrix: InputMatrix) -> tuple[StageQuantiles, pl.DataFrame]:
    weather_to_power = weather_to_power_quantiles(bundle=bundle, matrix=matrix)
    calibrated = calibrate(bundle=bundle, matrix=matrix, weather_to_power=weather_to_power.mean)
    return weather_to_power, assemble(bundle=bundle, matrix=matrix, quantiles=calibrated.mean)


def _weather_to_power_with_bias(bundle: SolarFarmBundle, *, bias: list[float]) -> SolarFarmBundle:
    """Return the bundle with one `weather_to_power` seed whose output is `bias` on every row."""
    weights = {
        name: torch.zeros_like(tensor)
        for name, tensor in bundle.weather_to_power.weights[0].items()
    }
    weights["net.4.bias"] = torch.tensor(bias, dtype=torch.float32)
    return replace(bundle, weather_to_power=replace(bundle.weather_to_power, weights=(weights,)))


def _megawatts(assembled: pl.DataFrame) -> np.ndarray:
    return assembled.select(POWER_FCST_QUANTILE_COLUMNS).to_numpy()


def test_night_rows_are_zero_whatever_the_inputs(bundle: SolarFarmBundle) -> None:
    matrix = _matrix(bundle)
    night = ~matrix.rows["daylight"].to_numpy()
    # The constant test weather is finite and covered at night too.
    assert matrix.rows.filter(~pl.col("daylight"))["covered"].all()
    _, assembled = _forecast(bundle, matrix)
    assert (_megawatts(assembled)[night] == 0.0).all()
    assert (_megawatts(assembled)[~night] > 0.0).any()
    # With no weather run, night is still zero and every daylight row takes climatology.
    no_run = build_inputs(
        native=native_frame(run_records(_DAY)), bundle=bundle, weather_init_time=None,
        power_fcst_init_time=_ORIGIN,
    )  # fmt: skip
    _, assembled = _forecast(bundle, no_run)
    assert (_megawatts(assembled)[night] == 0.0).all()
    np.testing.assert_array_equal(assembled["from_climatology"].to_numpy(), ~night)


def test_leads_beyond_trained_take_climatology(bundle: SolarFarmBundle) -> None:
    matrix = _matrix(bundle, weather_days_back=2)
    weather_to_power, assembled = _forecast(bundle, matrix)
    assert assembled.group_by("time_series_id").len()["len"].to_list() == [FORECAST_HALF_HOURS] * 2
    rows = matrix.rows.with_row_index()
    beyond = rows.filter(pl.col("daylight"), pl.col("lead_hours") > bundle.trained_lead_hours)
    # The last 2 days' daylight rows of each farm.
    assert (beyond["valid_time"] > _DAY + timedelta(days=12, hours=11, minutes=30)).all()
    index = beyond["index"].to_numpy()
    assert np.isnan(weather_to_power.mean[index]).all()
    assert assembled["from_climatology"].to_numpy()[index].all()
    assert assembled["from_climatology"].sum() == len(index)
    first = beyond.row(0, named=True)
    farm_index = 0 if first["time_series_id"] == 21 else 1
    time = first["valid_time"]
    half_hour = (time.hour * 2 + time.minute // 30 - 1) % 48
    cap = bundle.quantile_cap * (10.0 if farm_index == 0 else 4.0)
    expected = sorted(
        min(max(climatology_value(farm_index=farm_index, month=time.month, half_hour=half_hour,
                                  level=level), 0.0), cap)
        for level in range(_LEVELS)
    )  # fmt: skip
    np.testing.assert_allclose(_megawatts(assembled)[index[0]], expected)


def test_climatology_quantiles_are_clipped_to_zero_and_the_cap(bundle: SolarFarmBundle) -> None:
    no_run = build_inputs(
        native=native_frame(run_records(_DAY)), bundle=bundle, weather_init_time=None,
        power_fcst_init_time=_ORIGIN,
    )  # fmt: skip
    _, assembled = _forecast(bundle, no_run)
    megawatts = _megawatts(assembled)
    # In June the synthetic climatology's top level is above the 4 MW farm's cap, and its bottom
    # level is below 0 for both farms.
    farm_22 = (assembled["from_climatology"] & (assembled["time_series_id"] == 22)).to_numpy()
    assert farm_22.any()
    assert (megawatts[farm_22, -1] == bundle.quantile_cap * 4.0).all()
    assert (megawatts <= bundle.quantile_cap * 10.0).all()
    assert (megawatts[assembled["from_climatology"].to_numpy(), 0] == 0.0).all()
    assert (np.diff(megawatts, axis=1) >= 0).all()


def test_quantiles_clamped_to_cap_and_sorted(bundle: SolarFarmBundle) -> None:
    # Equal logits, then means of 5 and of -5 standard units, each with a tiny spread: the mixture's
    # quantiles sit at the bisection's bounds of -2 and +2 around the physics-lite power.
    pushed = _weather_to_power_with_bias(bundle, bias=[0, 0, 0, 5, 5, -5, -6, -6, -6])
    matrix = _matrix(pushed)
    quantiles = weather_to_power_quantiles(bundle=pushed, matrix=matrix)
    run = matrix.runs_the_model
    assert (quantiles.mean[run][:, -1] == pushed.quantile_cap).all()
    assert (quantiles.mean[run][:, 0] == 0.0).all()
    assert (np.diff(quantiles.per_seed[:, run], axis=2) >= 0).all()
    assert (np.diff(quantiles.mean[run], axis=1) >= 0).all()


def test_mixture_centred_on_raw_pl_mean(bundle: SolarFarmBundle) -> None:
    centred = _weather_to_power_with_bias(bundle, bias=[0, 0, 0, 0.1, 0.1, 0.1, -6, -6, -6])
    matrix = _matrix(centred)
    run = matrix.runs_the_model & (matrix.rows["pl_mean"].to_numpy() < 0.8)
    median = weather_to_power_quantiles(bundle=centred, matrix=matrix).mean[run, MEDIAN_INDEX]
    pl_mean = matrix.rows["pl_mean"].to_numpy()[run].astype(np.float32).astype(np.float64)
    # The bias reaches the read-out as a float32.
    np.testing.assert_allclose(median, pl_mean + float(np.float32(0.1)), rtol=0, atol=1e-11)


def _base(matrix: InputMatrix) -> np.ndarray:
    """`weather_to_power`'s mean quantiles: 0.1 to 0.7 on every row the model runs on."""
    base = np.full((matrix.rows.height, _LEVELS), np.nan)
    base[matrix.runs_the_model] = np.linspace(0.1, 0.7, _LEVELS)
    return base


def _calibrator_with_head(bundle: SolarFarmBundle, *, bias: list[float]) -> SolarFarmBundle:
    weights = dict(bundle.calibrator.weights[0])
    weights["head.weight"] = torch.zeros_like(weights["head.weight"])
    weights["head.bias"] = torch.tensor(bias, dtype=torch.float32)
    return replace(bundle, calibrator=replace(bundle.calibrator, weights=(weights,)))


def test_calibrator_keeps_weather_to_power_median(bundle: SolarFarmBundle) -> None:
    matrix = _matrix(bundle)
    base = _base(matrix)
    run = matrix.runs_the_model
    calibrated = calibrate(bundle=bundle, matrix=matrix, weather_to_power=base)
    assert (calibrated.per_seed[:, run, MEDIAN_INDEX] == base[run, MEDIAN_INDEX]).all()
    np.testing.assert_allclose(
        calibrated.mean[run, MEDIAN_INDEX], base[run, MEDIAN_INDEX], rtol=0, atol=1e-12
    )
    assert (np.diff(calibrated.mean[run], axis=1) >= 0).all()
    assert not np.allclose(calibrated.mean[run], base[run])


def test_calibrator_zero_head_is_identity(bundle: SolarFarmBundle) -> None:
    identity = _calibrator_with_head(bundle, bias=[0.0] * (_LEVELS - 1))
    matrix = _matrix(identity)
    base = _base(matrix)
    calibrated = calibrate(bundle=identity, matrix=matrix, weather_to_power=base)
    np.testing.assert_allclose(calibrated.mean, base, rtol=0, atol=1e-15)


def test_calibrator_scale_factor_formula(bundle: SolarFarmBundle) -> None:
    z = 0.1
    scaled = _calibrator_with_head(bundle, bias=[z] + [0.0] * (_LEVELS - 2))
    matrix = _matrix(scaled)
    base = _base(matrix)
    run = matrix.runs_the_model
    calibrated = calibrate(bundle=scaled, matrix=matrix, weather_to_power=base)
    q50, q01 = base[run][0, MEDIAN_INDEX], base[run][0, 0]
    expected = q50 + 2.0 ** (3.0 * math.tanh(z)) * (q01 - q50)
    assert expected > 0.0
    np.testing.assert_allclose(calibrated.mean[run][:, 0], expected, rtol=1e-6)
    np.testing.assert_allclose(calibrated.mean[run][:, 1:], base[run][:, 1:], rtol=0, atol=1e-15)


def test_calibrated_quantiles_clamped_to_cap(bundle: SolarFarmBundle) -> None:
    # The largest factor, 8, takes the upper levels far above the cap.
    widened = _calibrator_with_head(bundle, bias=[0.0] * 6 + [10.0] * 6)
    matrix = _matrix(widened)
    run = matrix.runs_the_model
    calibrated = calibrate(bundle=widened, matrix=matrix, weather_to_power=_base(matrix))
    assert (calibrated.mean[run][:, -1] == widened.quantile_cap).all()


def test_calibrator_runs_on_every_covered_daylight_row(bundle: SolarFarmBundle) -> None:
    matrix = _matrix(bundle)
    base = _base(matrix)
    calibrated = calibrate(bundle=bundle, matrix=matrix, weather_to_power=base)
    elevation = matrix.rows["elevation_deg"].to_numpy()
    low = matrix.runs_the_model & (elevation < 5.0)
    assert low.any()
    assert (elevation[low] > 0.0).all()
    assert not np.isnan(calibrated.mean[low]).any()
    assert not np.allclose(calibrated.mean[low], base[low])


def test_calibrator_inputs_order_and_definitions(bundle: SolarFarmBundle) -> None:
    matrix = _matrix(bundle, weather_days_back=1)
    base = _base(matrix)
    raw = calibrator_inputs(bundle=bundle, matrix=matrix, weather_to_power=base)
    i = int(np.flatnonzero(matrix.runs_the_model)[0])
    row = dict(zip(bundle.calibrator.columns, raw[i], strict=True))
    assert row["q50_frac"] == base[i, MEDIAN_INDEX]
    assert row["off_q01"] == base[i, 0] - base[i, MEDIAN_INDEX]
    assert row["off_q99"] == base[i, -1] - base[i, MEDIAN_INDEX]
    valid_time = matrix.rows["valid_time"][i]
    lead_hours = (valid_time - (_DAY - timedelta(days=1))) / timedelta(hours=1)
    assert row["lead_scaled"] == pytest.approx(lead_hours / 348.0)
    angle = valid_time.timetuple().tm_yday * 2.0 * math.pi / 366.0
    assert row["doy_sin"] == pytest.approx(math.sin(angle))
    assert row["doy_cos"] == pytest.approx(math.cos(angle))
    assert row["elevation_deg"] == matrix.rows["elevation_deg"][i]
    assert row["ghi_sd"] == matrix.rows["ghi_sd"][i]
    assert list(row)[:2] == ["q50_frac", "off_q01"]


def test_each_stage_averages_its_seeds(bundle: SolarFarmBundle) -> None:
    matrix = _matrix(bundle)
    run = matrix.runs_the_model
    weather_to_power = weather_to_power_quantiles(bundle=bundle, matrix=matrix)
    calibrated = calibrate(bundle=bundle, matrix=matrix, weather_to_power=weather_to_power.mean)
    for stage in (weather_to_power, calibrated):
        assert not np.allclose(stage.per_seed[0, run], stage.per_seed[1, run])
        np.testing.assert_array_equal(
            stage.mean[run], np.sort(stage.per_seed[:, run].mean(axis=0), axis=1)
        )


def test_a_nan_forward_pass_leaves_nan_quantiles(bundle: SolarFarmBundle) -> None:
    broken = [dict(weights) for weights in bundle.weather_to_power.weights]
    broken[0]["net.4.bias"] = broken[0]["net.4.bias"].clone()
    broken[0]["net.4.bias"][3] = torch.nan
    bundle = replace(
        bundle, weather_to_power=replace(bundle.weather_to_power, weights=tuple(broken))
    )
    matrix = _matrix(bundle)
    run = matrix.runs_the_model
    weather_to_power, assembled = _forecast(bundle, matrix)
    assert np.isnan(weather_to_power.per_seed[0, run]).all()
    assert not np.isnan(weather_to_power.per_seed[1, run]).any()
    assert np.isnan(weather_to_power.mean[run]).all()
    assert np.isnan(_megawatts(assembled)[run]).all()


def test_model_rows_are_the_quantiles_times_the_farms_power_scale(bundle: SolarFarmBundle) -> None:
    matrix = _matrix(bundle)
    run = matrix.runs_the_model
    quantiles = _base(matrix)
    assembled = assemble(bundle=bundle, matrix=matrix, quantiles=quantiles)
    scale = matrix.rows["time_series_id"].replace_strict({21: 10.0, 22: 4.0}).to_numpy()[:, None]
    assert not assembled["from_climatology"].to_numpy()[run].any()
    np.testing.assert_array_equal(_megawatts(assembled)[run], (quantiles * scale)[run])


@pytest.mark.parametrize(
    ("forward", "activation", "prefixes"),
    [
        (weather_to_power_forward, F.gelu, ("net.0", "net.2", "net.4")),
        (calibrator_forward, F.silu, ("body.0", "body.2", "head")),
    ],
    ids=["weather_to_power GELU", "calibrator SiLU"],
)
def test_forward_pass_activation_on_a_negative_input(
    forward: Callable[..., torch.Tensor],
    activation: Callable[[torch.Tensor], torch.Tensor],
    prefixes: tuple[str, str, str],
) -> None:
    # Three 1-by-1 identity layers, so the output is the activation applied twice; a ReLU would
    # give 0 for the negative input.
    weights = {
        name: tensor
        for prefix in prefixes
        for name, tensor in (
            (f"{prefix}.weight", torch.ones(1, 1)),
            (f"{prefix}.bias", torch.zeros(1)),
        )
    }
    x = torch.tensor([[-1.0]])
    output = forward(w=weights, x=x)
    torch.testing.assert_close(output, activation(activation(x)))
    assert output.item() != 0.0
