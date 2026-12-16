"""Tests of the live forecaster registry: every entry is complete, unique, and wired into Dagster.

The tests loop over `LIVE_FORECASTERS`, so a forecaster added to the registry is covered without a
new test. They guard the wiring that a new forecaster would otherwise leave half done.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Final

import pytest
from _primary_substation_nn_v1_bundle_test_data import write_bundle
from _solar_farm_nn_v1_bundle_test_data import write_solar_bundle
from _wind_farm_nn_v2_bundle_test_data import write_wind_bundle
from dagster import DefaultSensorStatus
from forecaster_common.served import ServedForecaster, ServedSites

from nged_substation_forecast.definitions import defs
from nged_substation_forecast.defs.forecasters import LIVE_FORECASTERS, LiveForecaster

_WRITE_BUNDLE: Final[dict[str, Callable[[Path], Path]]] = {
    "primary_substation": write_bundle,
    "solar_farm": write_solar_bundle,
    "wind_farm": write_wind_bundle,
}
"""Each entry's synthetic bundle writer, keyed by the entry's name."""

_ENTRIES = pytest.mark.parametrize("entry", LIVE_FORECASTERS, ids=lambda entry: entry.name)


def test_every_entry_has_a_synthetic_bundle_in_these_tests() -> None:
    assert {entry.name for entry in LIVE_FORECASTERS} == set(_WRITE_BUNDLE)


@_ENTRIES
def test_an_entry_loads_its_packages_bundle_as_a_served_forecaster(
    entry: LiveForecaster, tmp_path: Path
) -> None:
    served = entry.load_served(_WRITE_BUNDLE[entry.name](tmp_path / "bundle"))
    assert isinstance(served, ServedForecaster)


@_ENTRIES
def test_an_entry_reads_weather_exactly_when_its_bundle_does(
    entry: LiveForecaster, tmp_path: Path
) -> None:
    served = entry.load_served(_WRITE_BUNDLE[entry.name](tmp_path / "bundle"))
    assert entry.reads_weather == (served.weather is not None)


@_ENTRIES
def test_a_bundles_sites_are_exactly_the_standard_sites_frame(
    entry: LiveForecaster, tmp_path: Path
) -> None:
    sites = entry.load_served(_WRITE_BUNDLE[entry.name](tmp_path / "bundle")).sites
    assert sites.columns == list(ServedSites.columns)
    ServedSites.validate(sites, allow_superfluous_columns=False)
    assert sites.height > 0


@_ENTRIES
def test_an_entry_has_a_job_and_a_schedule_and_a_sensor_when_it_reads_weather(
    entry: LiveForecaster,
) -> None:
    repository = defs.get_repository_def()
    job = repository.get_job(f"{entry.asset_name}_job")
    assert {key.to_user_string() for key in job.asset_layer.executable_asset_keys} == {
        entry.asset_name
    }
    assert repository.has_schedule_def(f"{entry.asset_name}_schedule")
    sensor_name = f"rerun_{entry.asset_name}_on_the_day_run"
    assert repository.has_sensor_def(sensor_name) == entry.reads_weather
    if entry.reads_weather:
        assert repository.get_sensor_def(sensor_name).default_status == DefaultSensorStatus.STOPPED


@_ENTRIES
def test_an_entry_has_an_asset_that_depends_on_its_upstream_assets(entry: LiveForecaster) -> None:
    graph = defs.resolve_asset_graph()
    (key,) = [key for key in graph.get_all_asset_keys() if key.to_user_string() == entry.asset_name]
    upstream = {dep.to_user_string() for dep in graph.get(key).parent_keys}
    assert upstream == set(entry.deps)


def test_no_two_entries_share_a_name_an_asset_or_an_experiment() -> None:
    for attribute in ("name", "asset_name", "experiment_name"):
        values = [getattr(entry, attribute) for entry in LIVE_FORECASTERS]
        assert len(values) == len(set(values)), attribute


def test_the_monitor_slugs_are_the_ones_sentry_already_watches() -> None:
    assert {entry.monitor_slug for entry in LIVE_FORECASTERS} == {
        "live-primary-substation-forecasts",
        "live-solar-forecasts",
        "live-wind-forecasts",
    }
