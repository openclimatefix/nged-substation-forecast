"""Tests of the bundle loader's checks."""

import json
from pathlib import Path
from typing import Any

import pytest
from _solar_farm_nn_v1_bundle_test_data import (
    CALIBRATOR_COLUMNS,
    WEATHER_TO_POWER_COLUMNS,
    write_solar_bundle,
)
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


def test_load_bundle_rejects_a_wrong_kind(tmp_path: Path) -> None:
    demand_kind = {"components": _component(kind="primary_substation_nn_v1")}
    with pytest.raises(ValueError, match="component kind"):
        load_bundle(write_solar_bundle(tmp_path, manifest_overrides=demand_kind))


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        (
            "quantile_levels",
            [0.01, 0.05, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 0.95, 0.99],
            r"calibrator\.quantile_levels",
        ),
        ("shift", True, r"calibrator\.shift"),
        ("quantile_cap", 1.0, r"calibrator\.quantile_cap"),
    ],
    ids=["eleven levels", "a shift output", "a different cap"],
)
def test_load_bundle_rejects_a_calibrator_config_it_does_not_implement(
    tmp_path: Path, key: str, value: object, match: str
) -> None:
    def edit(config: dict[str, Any]) -> None:
        config["components"]["solar_farm_nn_v1"]["calibrator"][key] = value

    with pytest.raises(ValueError, match=match):
        load_bundle(write_solar_bundle(tmp_path, edit_config=edit))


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


@pytest.mark.parametrize(
    "missing",
    [
        "manifest.json",
        "config.json",
        "components/solar_farm_nn_v1/climatology/22.parquet",
        "components/solar_farm_nn_v1/calibrator/weights/seed8061.npz",
    ],
    ids=["manifest", "config", "climatology table", "weights"],
)
def test_load_bundle_raises_value_error_naming_a_missing_file(tmp_path: Path, missing: str) -> None:
    root = write_solar_bundle(tmp_path)
    (root / missing).unlink()
    with pytest.raises(ValueError, match=f"has no file .*{missing}"):
        load_bundle(root)


def test_load_bundle_rejects_a_weather_to_power_stage_without_pl_mean(tmp_path: Path) -> None:
    stage = write_solar_bundle(tmp_path) / "components/solar_farm_nn_v1/weather_to_power"
    columns = ["ghi_sd" if name == "pl_mean" else name for name in WEATHER_TO_POWER_COLUMNS]
    (stage / "columns.json").write_text(json.dumps([{"name": name} for name in columns]))
    with pytest.raises(ValueError, match="pl_mean"):
        load_bundle(tmp_path)
