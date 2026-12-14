"""Tests of the bundle loader's checks."""

import json
from pathlib import Path
from typing import Any

import pytest
from _solar_farm_nn_v1_bundle_test_data import CALIBRATOR_COLUMNS, write_solar_bundle
from solar_forecaster.bundle import load_bundle


def test_a_bundle_is_read_with_both_stages_and_every_farms_climatology(tmp_path: Path) -> None:
    bundle = load_bundle(write_solar_bundle(tmp_path))
    assert bundle.farms["time_series_id"].to_list() == [21, 22]
    assert bundle.weather_to_power.seeds == (310, 311)
    assert bundle.calibrator.seeds == (8060, 8061)
    assert bundle.climatology.height == 2 * 12 * 48
    assert bundle.quantile_cap == 1.025
    assert bundle.trained_lead_hours == 347.5


def _component(**changes: Any) -> dict[str, Any]:
    return {
        "solar_farm_nn_v1": {
            "kind": "solar_farm_nn_v1",
            "stages": {
                "weather_to_power": {"seeds": [310, 311]},
                "calibrator": {"seeds": [8060, 8061]},
            },
        }
        | changes
    }


def _eleven_levels(config: dict[str, Any]) -> None:
    levels = [0.01, 0.05, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 0.95, 0.99]
    config["components"]["solar_farm_nn_v1"]["calibrator"]["quantile_levels"] = levels


def test_load_bundle_rejects_wrong_kind_and_levels(tmp_path: Path) -> None:
    demand_kind = {"components": _component(kind="primary_substation_nn_v1")}
    with pytest.raises(ValueError, match="component kind"):
        load_bundle(write_solar_bundle(tmp_path / "kind", manifest_overrides=demand_kind))
    with pytest.raises(ValueError, match=r"calibrator\.quantile_levels"):
        load_bundle(write_solar_bundle(tmp_path / "levels", edit_config=_eleven_levels))


@pytest.mark.parametrize("head", [10, 13])
def test_load_bundle_rejects_a_calibrator_head_without_one_output_per_non_median_level(
    tmp_path: Path, head: int
) -> None:
    with pytest.raises(ValueError, match=r"calibrator \(inputs, outputs\)"):
        load_bundle(write_solar_bundle(tmp_path, calibrator_head=head))


def test_load_bundle_rejects_a_first_layer_that_does_not_match_the_columns(
    tmp_path: Path,
) -> None:
    stage = write_solar_bundle(tmp_path) / "components/solar_farm_nn_v1/calibrator"
    # The weights read 21 columns; the stage and its standardisers now name 20.
    (stage / "columns.json").write_text(
        json.dumps([{"name": name} for name in CALIBRATOR_COLUMNS[:-1]])
    )
    (stage / "standardisers.json").write_text(json.dumps({"mean": [0.0] * 20, "std": [1.0] * 20}))
    with pytest.raises(ValueError, match=r"calibrator \(inputs, outputs\)"):
        load_bundle(tmp_path)


def test_load_bundle_rejects_a_column_the_package_cannot_build(tmp_path: Path) -> None:
    columns = (*CALIBRATOR_COLUMNS[:-1], "tcc_mean")
    with pytest.raises(ValueError, match="tcc_mean"):
        load_bundle(write_solar_bundle(tmp_path, calibrator_columns=columns))


def test_load_bundle_rejects_climatology_gap(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="climatology for time series 21"):
        load_bundle(write_solar_bundle(tmp_path, drop_climatology_row=True))


def test_load_bundle_rejects_a_calibrator_with_a_shift_output(tmp_path: Path) -> None:
    def shift(config: dict[str, Any]) -> None:
        config["components"]["solar_farm_nn_v1"]["calibrator"]["shift"] = True

    with pytest.raises(ValueError, match=r"calibrator\.shift"):
        load_bundle(write_solar_bundle(tmp_path, edit_config=shift))


def test_load_bundle_rejects_stages_with_different_caps(tmp_path: Path) -> None:
    def cap(config: dict[str, Any]) -> None:
        config["components"]["solar_farm_nn_v1"]["calibrator"]["quantile_cap"] = 1.0

    with pytest.raises(ValueError, match=r"calibrator\.quantile_cap"):
        load_bundle(write_solar_bundle(tmp_path, edit_config=cap))


@pytest.mark.parametrize(
    "missing",
    ["manifest.json", "config.json", "components/solar_farm_nn_v1/climatology/22.parquet"],
    ids=["manifest", "config", "climatology table"],
)
def test_load_bundle_raises_value_error_naming_a_missing_file(tmp_path: Path, missing: str) -> None:
    root = write_solar_bundle(tmp_path)
    (root / missing).unlink()
    with pytest.raises(ValueError, match=f"has no file .*{missing}"):
        load_bundle(root)
