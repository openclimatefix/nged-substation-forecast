"""Tests of the forward pass and the read-out, against an independent recomputation of research's.

`_wind_reference_arithmetic` vendors the pure functions of the `reference_check.py` research ships
in each wind bundle, so these tests check the whole path without the private fixtures.
"""

import dataclasses
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl
import pytest
import torch
from _wind_farm_nn_v2_bundle_test_data import (
    SEEDS,
    native_frame,
    wind_run_records,
    write_wind_bundle,
)
from _wind_reference_arithmetic import reference_quantiles
from wind_forecaster.bundle import WindFarmBundle, load_bundle
from wind_forecaster.forecast import network_quantiles, quantiles_mw, standardise
from wind_forecaster.inputs import FORECAST_HALF_HOURS, InputMatrix, build_inputs

_DAY: Final[datetime] = datetime(2026, 4, 17, tzinfo=UTC)
_LEVELS: Final[int] = 13


def _matrix(bundle: WindFarmBundle, run: datetime | None = _DAY) -> InputMatrix:
    native = native_frame(wind_run_records(run or _DAY))
    return build_inputs(native=native, bundle=bundle, weather_init_time=run, nwp_init_time=_DAY)


def _perturb_one_component(path: Path) -> None:
    """Move the mean of mixture component 0 of seed 100, and leave the other components alone."""
    weights = path / "components" / "wind_s" / "weights" / "seed100.npz"
    with np.load(weights) as stored:
        arrays = {name: stored[name].copy() for name in stored.files}
    arrays["b2"][3] += 0.3
    np.savez(weights, **arrays)


@pytest.mark.parametrize(
    ("days_old", "perturb"),
    [(0, False), (1, False), (3, False), (None, False), (0, True)],
    ids=["day run", "a day old", "three days old", "no run", "one component perturbed"],
)
def test_the_whole_path_matches_researchs_arithmetic(
    tmp_path: Path, days_old: int | None, perturb: bool
) -> None:
    path = write_wind_bundle(tmp_path / "bundle")
    if perturb:
        _perturb_one_component(path)
    bundle = load_bundle(path)
    run = None if days_old is None else _DAY - timedelta(days=days_old)
    native = native_frame(wind_run_records(run or _DAY))
    matrix = build_inputs(native=native, bundle=bundle, weather_init_time=run, nwp_init_time=_DAY)
    expected = reference_quantiles(
        bundle=path, native=native, nwp_init_time=_DAY, weather_init_time=run
    )

    assert (matrix.masked == expected["masked"].to_numpy()).all()
    np.testing.assert_allclose(
        standardise(bundle=bundle, matrix=matrix).numpy(),
        expected.select(f"std__{column}" for column in bundle.columns).to_numpy(),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        network_quantiles(bundle=bundle, matrix=matrix).mean,
        expected.select(f"q{i}" for i in range(_LEVELS)).to_numpy(),
        atol=1e-5,
    )


def test_each_seed_is_clamped_and_sorted_before_the_mean_is_clamped_and_sorted_again(
    bundle: WindFarmBundle,
) -> None:
    quantiles = network_quantiles(bundle=bundle, matrix=_matrix(bundle))
    per_seed = quantiles.per_seed
    assert per_seed.shape == (len(SEEDS), 3 * FORECAST_HALF_HOURS, _LEVELS)
    assert (np.diff(per_seed, axis=2) >= 0).all()
    assert per_seed.min() >= 0.0
    assert per_seed.max() <= bundle.quantile_cap
    expected = np.sort(np.clip(per_seed.mean(axis=0), 0.0, bundle.quantile_cap), axis=1)
    np.testing.assert_array_equal(quantiles.mean, expected)
    # The synthetic network's lowest level sits below zero, so the clamp is exercised.
    assert (per_seed[..., 0] == 0.0).any()
    # The seeds differ, so a median of the three seeds would not match the mean.
    assert not np.array_equal(per_seed[0], per_seed[1])


def test_a_seed_mean_above_the_cap_is_clamped_to_the_cap(bundle: WindFarmBundle) -> None:
    raised = dataclasses.replace(bundle, centre=bundle.centre + 1.0)
    quantiles = network_quantiles(bundle=raised, matrix=_matrix(bundle))
    assert (quantiles.mean == bundle.quantile_cap).any()
    assert quantiles.mean.max() == bundle.quantile_cap


def test_the_inputs_are_standardised_in_float64(bundle: WindFarmBundle) -> None:
    matrix = _matrix(bundle)
    raw = matrix.rows.select(bundle.columns).to_numpy().astype(np.float64)
    expected = ((raw - bundle.mean) / bundle.std).astype(np.float32)
    np.testing.assert_array_equal(standardise(bundle=bundle, matrix=matrix).numpy(), expected)


def test_the_centre_is_added_in_float64(bundle: WindFarmBundle) -> None:
    matrix = _matrix(bundle)
    shift = 1e-9  # well below float32's resolution of about 3e-8 at 0.25
    base = network_quantiles(bundle=bundle, matrix=matrix).per_seed
    shifted = network_quantiles(
        bundle=dataclasses.replace(bundle, centre=bundle.centre + shift), matrix=matrix
    ).per_seed
    inside = (base > 0.0) & (base < bundle.quantile_cap)
    np.testing.assert_allclose((shifted - base)[inside], shift, rtol=1e-3)


@pytest.mark.parametrize(("run", "masked"), [(_DAY, False), (None, True)])
def test_a_nan_forward_pass_leaves_nan_quantiles(
    bundle: WindFarmBundle, run: datetime | None, masked: bool
) -> None:
    matrix = _matrix(bundle, run)
    assert (matrix.masked == masked).all()
    broken = [dict(weights) for weights in bundle.weights]
    broken[0]["b2"] = broken[0]["b2"].clone()
    broken[0]["b2"][3] = torch.nan
    quantiles = network_quantiles(
        bundle=dataclasses.replace(bundle, weights=tuple(broken)), matrix=matrix
    )
    assert np.isnan(quantiles.per_seed[0]).all()
    assert not np.isnan(quantiles.per_seed[1]).any()
    assert np.isnan(quantiles.mean).all()


def test_the_quantiles_are_scaled_by_each_farms_capacity(bundle: WindFarmBundle) -> None:
    matrix = _matrix(bundle)
    fractions = network_quantiles(bundle=bundle, matrix=matrix).mean
    megawatts = quantiles_mw(bundle=bundle, matrix=matrix, quantiles=fractions)
    scale = megawatts["time_series_id"].replace_strict({33: 20.0, 31: 10.0, 32: 4.0}).to_numpy()
    np.testing.assert_allclose(
        megawatts.drop("time_series_id", "valid_time").to_numpy(), fractions * scale[:, None]
    )
    assert megawatts.select("time_series_id", "valid_time").equals(
        matrix.rows.select("time_series_id", "valid_time")
    )
    assert megawatts.schema["power_fcst_p50"] == pl.Float64
