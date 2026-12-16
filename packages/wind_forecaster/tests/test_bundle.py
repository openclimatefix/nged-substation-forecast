"""Tests of the bundle loader's checks."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from _wind_farm_nn_v2_bundle_test_data import (
    CENTRE,
    COLUMNS,
    FILL_VALUES,
    K_FULL_WEATHER,
    K_MASKED,
    SEEDS,
    write_wind_bundle,
)
from wind_forecaster.bundle import WindFarmBundle, load_bundle


def test_a_bundle_is_read_with_its_farms_columns_seeds_and_widening_factors(
    bundle: WindFarmBundle,
) -> None:
    assert bundle.farms["time_series_id"].to_list() == [33, 31, 32]
    assert bundle.farms["input_column"].to_list() == ["farm_W1", "farm_W3", "farm_W2"]
    assert bundle.columns == COLUMNS
    assert bundle.seeds == SEEDS
    assert len(bundle.weights) == len(SEEDS)
    assert (bundle.std_scale_full_weather, bundle.std_scale_masked) == (K_FULL_WEATHER, K_MASKED)
    assert bundle.quantile_cap == 1.025
    assert bundle.centre == CENTRE
    assert bundle.mixture.bisection_range == 2.0
    assert bundle.release.model_release == 0


def test_the_standard_deviations_are_floored_at_std_floor(tmp_path: Path) -> None:
    path = write_wind_bundle(tmp_path)
    standardisers_path = path / "components" / "wind_s" / "standardisers.json"
    standardisers = json.loads(standardisers_path.read_text())
    standardisers["std"][0] = 0.0
    standardisers_path.write_text(json.dumps(standardisers))
    assert load_bundle(path).std[0] == 1e-6


def test_load_bundle_rejects_a_wrong_format_version(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="bundle_format_version"):
        load_bundle(write_wind_bundle(tmp_path, manifest_overrides={"bundle_format_version": "1"}))


def test_load_bundle_rejects_experiment_811s_kind(tmp_path: Path) -> None:
    v1 = {"components": {"wind_s": {"kind": "wind_farm_nn_v1"}}}
    with pytest.raises(ValueError, match="component kind"):
        load_bundle(write_wind_bundle(tmp_path, manifest_overrides=v1))


def test_load_bundle_rejects_quantile_levels_other_than_the_delivery_levels(tmp_path: Path) -> None:
    def edit(config: dict[str, Any]) -> None:
        config["components"]["wind_s"]["quantile_levels"] = [0.1, 0.5, 0.9]

    with pytest.raises(ValueError, match="quantile_levels"):
        load_bundle(write_wind_bundle(tmp_path, edit_config=edit))


def test_load_bundle_rejects_a_seed_list_that_differs_from_the_weights_index(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match=r"weights_index\.json seeds"):
        load_bundle(write_wind_bundle(tmp_path, manifest_overrides={"seeds": [100]}))


def test_load_bundle_rejects_a_first_layer_that_does_not_match_the_columns(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"seed 100 \(inputs, outputs\)"):
        load_bundle(write_wind_bundle(tmp_path, first_layer_inputs=len(COLUMNS) - 1))


def test_load_bundle_rejects_a_head_that_is_not_9_wide(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"seed 100 \(inputs, outputs\)"):
        load_bundle(write_wind_bundle(tmp_path, head_outputs=6))


def test_load_bundle_rejects_standardisers_of_different_columns(tmp_path: Path) -> None:
    swapped = (COLUMNS[1], COLUMNS[0], *COLUMNS[2:])
    with pytest.raises(ValueError, match=r"standardisers\.json columns"):
        load_bundle(write_wind_bundle(tmp_path, standardiser_columns=swapped))


@pytest.mark.parametrize(
    ("edit_shared", "match"),
    [
        (lambda shared: shared["network_lead_hours"].update(run_to_stamp_hours=12.0), "stamp"),
        (lambda shared: shared["end_label_lead_hours"].update(last=371.5), "end_label"),
        (lambda shared: shared.update(ens_members=50), "ens_members"),
        (lambda shared: shared["ens_stamps_hours"].pop(), "ens_stamps_hours"),
    ],
    ids=[
        "a different lead origin",
        "a different last lead",
        "a different member count",
        "a missing ENS lead",
    ],
)
def test_load_bundle_rejects_a_shared_constant_it_does_not_implement(
    tmp_path: Path, edit_shared: Any, match: str
) -> None:
    def edit(config: dict[str, Any]) -> None:
        edit_shared(config["shared"])

    with pytest.raises(ValueError, match=match):
        load_bundle(write_wind_bundle(tmp_path, edit_config=edit))


@pytest.mark.parametrize(
    ("edit_component", "match"),
    [
        (lambda component: component["weather_columns"].reverse(), "config weather_columns"),
        (
            lambda component: component["mixture_readout"].update(components=2),
            r"mixture_readout\.components",
        ),
    ],
    ids=["weather columns in another order", "a two-component mixture"],
)
def test_load_bundle_rejects_a_component_constant_it_does_not_implement(
    tmp_path: Path, edit_component: Any, match: str
) -> None:
    def edit(config: dict[str, Any]) -> None:
        edit_component(config["components"]["wind_s"])

    with pytest.raises(ValueError, match=match):
        load_bundle(write_wind_bundle(tmp_path, edit_config=edit))


@pytest.mark.parametrize(
    "fill_values",
    [[*FILL_VALUES[:-1], float("nan")], list(FILL_VALUES[:-1])],
    ids=["a NaN", "one value short"],
)
def test_load_bundle_rejects_fill_values_that_are_not_one_finite_number_per_weather_column(
    tmp_path: Path, fill_values: list[float]
) -> None:
    path = write_wind_bundle(tmp_path)
    columns_path = path / "components" / "wind_s" / "columns.json"
    columns = json.loads(columns_path.read_text())
    columns["fill_values"] = fill_values
    columns_path.write_text(json.dumps(columns))
    with pytest.raises(ValueError, match="fill_values"):
        load_bundle(path)


def test_load_bundle_rejects_a_widening_factor_that_is_not_above_zero(tmp_path: Path) -> None:
    def edit(config: dict[str, Any]) -> None:
        config["components"]["wind_s"]["widening_constant_k_masked"] = 0.0

    with pytest.raises(ValueError, match="widening_constant_k_masked"):
        load_bundle(write_wind_bundle(tmp_path, edit_config=edit))


@pytest.mark.parametrize("cap", [0.0, float("nan"), float("inf")], ids=["zero", "NaN", "inf"])
def test_load_bundle_rejects_a_quantile_cap_that_is_not_finite_and_above_zero(
    tmp_path: Path, cap: float
) -> None:
    def edit(config: dict[str, Any]) -> None:
        config["components"]["wind_s"]["quantile_cap"] = cap

    with pytest.raises(ValueError, match="quantile_cap"):
        load_bundle(write_wind_bundle(tmp_path, edit_config=edit))


@pytest.mark.parametrize("scale", [-1.0, float("nan")], ids=["negative", "NaN"])
def test_load_bundle_rejects_a_farm_capacity_that_is_not_finite_and_above_zero(
    tmp_path: Path, scale: float
) -> None:
    path = write_wind_bundle(tmp_path)
    farms = json.loads((path / "farms.json").read_text())
    farms["farms"][1]["capacity_scale_mw"] = scale
    (path / "farms.json").write_text(json.dumps(farms))
    with pytest.raises(ValueError, match="capacity_scale_mw of time series 31"):
        load_bundle(path)


def test_load_bundle_rejects_a_column_it_cannot_build(tmp_path: Path) -> None:
    path = write_wind_bundle(tmp_path)
    columns_path = path / "components" / "wind_s" / "columns.json"
    columns = json.loads(columns_path.read_text())
    columns["columns"] = [*columns["columns"], "cloud_mean"]
    columns_path.write_text(json.dumps(columns))
    with pytest.raises(ValueError, match=r"columns\.json columns"):
        load_bundle(path)


def test_load_bundle_turns_a_missing_key_into_a_value_error(tmp_path: Path) -> None:
    def edit(config: dict[str, Any]) -> None:
        del config["components"]["wind_s"]["quantile_cap"]

    with pytest.raises(ValueError, match="has no key 'quantile_cap'"):
        load_bundle(write_wind_bundle(tmp_path, edit_config=edit))


def test_load_bundle_turns_a_missing_file_into_a_value_error(tmp_path: Path) -> None:
    path = write_wind_bundle(tmp_path)
    (path / "components" / "wind_s" / "weights" / "seed101.npz").unlink()
    with pytest.raises(ValueError, match="has no file"):
        load_bundle(path)


def test_the_fill_values_are_read_in_weather_column_order(bundle: WindFarmBundle) -> None:
    np.testing.assert_array_equal(bundle.fill_values, FILL_VALUES)
