"""Fixtures of a synthetic bundle of Wind farm neural net v2, written to a temp dir."""

from pathlib import Path

import pytest
from _wind_farm_nn_v2_bundle_test_data import write_wind_bundle
from wind_forecaster.bundle import WindFarmBundle, load_bundle


@pytest.fixture
def bundle_path(tmp_path: Path) -> Path:
    return write_wind_bundle(tmp_path / "bundle")


@pytest.fixture
def bundle(bundle_path: Path) -> WindFarmBundle:
    return load_bundle(bundle_path)
