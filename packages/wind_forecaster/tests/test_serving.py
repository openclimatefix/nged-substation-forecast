"""Tests of the adapter that lets the live forecast asset serve the wind bundle."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

import numpy as np
import pytest
from _wind_farm_nn_v2_bundle_test_data import CELLS, native_frame, wind_run_records
from contracts.power_schemas import POWER_FCST_QUANTILE_COLUMNS
from wind_forecaster.bundle import WindFarmBundle
from wind_forecaster.forecast import network_quantiles
from wind_forecaster.inputs import FORECAST_HALF_HOURS, build_inputs
from wind_forecaster.serving import ServedWindFarms, load_served, run_forecast

_DAY: Final[datetime] = datetime(2026, 4, 17, tzinfo=UTC)


@pytest.fixture
def served(bundle_path: Path) -> ServedWindFarms:
    return load_served(bundle_path)


def test_sites_carry_the_capacity_scale_in_megawatts_and_the_cap(served: ServedWindFarms) -> None:
    assert served.sites.rows() == [
        (33, 20.0, "MW", 1.025),
        (31, 10.0, "MW", 1.025),
        (32, 4.0, "MW", 1.025),
    ]


def test_the_weather_read_is_the_four_wind_components_and_temperature_in_the_farms_cells(
    served: ServedWindFarms,
) -> None:
    needs = served.weather
    assert needs.columns == (
        "wind_u_10m",
        "wind_v_10m",
        "wind_u_100m",
        "wind_v_100m",
        "temperature_2m",
    )
    assert needs.cells == frozenset(CELLS)
    assert needs.oldest_run_days == 13
    assert served.power_window(_DAY) is None


def test_prepare_returns_no_checks_and_run_returns_sorted_quantiles_and_the_masked_count(
    served: ServedWindFarms,
) -> None:
    run = _DAY - timedelta(days=1)
    prepared = served.prepare(
        nwp_init_time=_DAY,
        weather_init_time=run,
        weather=native_frame(wind_run_records(run)),
        cleaned_power=None,
    )
    assert prepared.checks == {}
    assert prepared.weather_init_time == run
    forecast = prepared.run()
    assert forecast.checks == {}
    n_masked_rows = forecast.metadata["n_masked_rows"]
    assert callable(n_masked_rows)
    assert n_masked_rows() == 3 * 48
    quantiles = forecast.quantiles_mw.select(POWER_FCST_QUANTILE_COLUMNS).to_numpy()
    assert quantiles.shape == (3 * FORECAST_HALF_HOURS, 13)
    assert (np.diff(quantiles, axis=1) >= 0).all()


def test_prepare_raises_without_weather(served: ServedWindFarms) -> None:
    with pytest.raises(ValueError, match="reads weather"):
        served.prepare(nwp_init_time=_DAY, weather_init_time=None, weather=None, cleaned_power=None)


def test_run_forecast_serves_the_seed_mean_times_each_farms_capacity(
    bundle: WindFarmBundle,
) -> None:
    matrix = build_inputs(
        native=native_frame(wind_run_records(_DAY)),
        bundle=bundle,
        weather_init_time=_DAY,
        nwp_init_time=_DAY,
    )
    served = run_forecast(bundle=bundle, matrix=matrix).quantiles_mw
    capacity = served["time_series_id"].replace_strict({33: 20.0, 31: 10.0, 32: 4.0}).to_numpy()
    np.testing.assert_allclose(
        served.select(POWER_FCST_QUANTILE_COLUMNS).to_numpy(),
        network_quantiles(bundle=bundle, matrix=matrix).mean * capacity[:, None],
    )
