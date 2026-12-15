"""Fixtures of a synthetic bundle of Solar farm neural net v1, written to a temp dir."""

from pathlib import Path

import pytest
from _solar_farm_nn_v1_bundle_test_data import write_solar_bundle
from solar_forecaster.bundle import SolarFarmBundle, load_bundle


@pytest.fixture
def bundle(tmp_path: Path) -> SolarFarmBundle:
    return load_bundle(write_solar_bundle(tmp_path / "bundle"))
