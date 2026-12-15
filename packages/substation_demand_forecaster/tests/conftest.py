"""Fixtures of a synthetic bundle of Primary substation neural net v1, written to a temp dir."""

from pathlib import Path

import pytest
from _primary_substation_nn_v1_bundle_test_data import write_bundle
from substation_demand_forecaster.bundle import PrimarySubstationBundle, load_bundle


@pytest.fixture
def bundle(tmp_path: Path) -> PrimarySubstationBundle:
    return load_bundle(write_bundle(tmp_path / "bundle"))
