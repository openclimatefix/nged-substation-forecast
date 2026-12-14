"""Golden tests: `solar_forecaster` against a research bundle's fixtures.

The tests read the bundle at `Settings().solar_bundle_path`, which `SOLAR_BUNDLE_PATH` sets and
which otherwise defaults to `solar_bundle` under the local artifacts folder. They skip when that
directory holds no fixtures. The fixtures are computed from NGED telemetry-trained weights on real
weather, so they are not committed and the tests run on the workstation only. The tests read the
weather from production's own `nwp` Delta table (through `get_settings()`), so they test the real
read path, including the choice of weather run. Each origin reads the table only up to the
weather run its `outputs_contract.parquet` names, so an origin built from an older run stays
reproducible after the table gains that day's run. The fixtures are the expected values only.

Each fixture origin is a directory `fixtures/solar_farm_nn_v1/origin=<YYYY-MM-DD>/` whose parquet
files are keyed by `time_series_id` and `valid_time`:

- `weather_to_power_inputs.parquet` and `calibrator_inputs.parquet`: `raw__<column>` and
  `std__<column>` for each of the stage's input columns;
- `weather_to_power_quantiles.parquet` and `calibrator_quantiles.parquet`: `seed<N>__<label>` for
  each seed and `mean__<label>` for the sorted seed mean, where `<label>` is `p1` to `p99`, null
  where the model did not run;
- `outputs_contract.parquet`: the `PowerForecast` rows the asset writes.

Every input column and every quantile column of both stages is null exactly on the rows where the
model did not run: the night rows, and the rows no weather run covers.
"""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from contracts.common import DELIVERY_QUANTILES, quantile_label
from contracts.power_schemas import POWER_FCST_QUANTILE_COLUMNS
from contracts.settings import get_settings
from solar_forecaster.bundle import MEDIAN_INDEX, SolarBundle, Stage, load_bundle
from solar_forecaster.forecast import (
    StageQuantiles,
    assemble,
    calibrate,
    calibrator_inputs,
    weather_to_power_quantiles,
)
from solar_forecaster.inputs import InputMatrix, build_inputs

from nged_substation_forecast.defs import solar_forecast_assets

BUNDLE_PATH = Path(get_settings().solar_bundle_path)
LABELS = tuple(quantile_label(level) for level in DELIVERY_QUANTILES)
RELATIVE_TOLERANCE = 1e-5
"""Of the larger of the value and 1: `pressure_surface` is about 1e5 Pa."""
QUANTILE_TOLERANCE = 2e-5
"""In fractions of the farm's scale, or in megawatts over the scale for the contract rows."""


def _fixture_dirs() -> list[Path]:
    return sorted((BUNDLE_PATH / "fixtures" / "solar_farm_nn_v1").glob("origin=*"))


pytestmark = pytest.mark.skipif(
    not _fixture_dirs(),
    reason=f"{BUNDLE_PATH} holds no fixtures; set SOLAR_BUNDLE_PATH to a bundle",
)


@dataclass(frozen=True)
class Run:
    fixture: Path
    bundle: SolarBundle
    matrix: InputMatrix
    weather_to_power: StageQuantiles
    calibrator_raw: np.ndarray
    calibrated: StageQuantiles
    contract: pl.DataFrame


@pytest.fixture(scope="module")
def bundle() -> SolarBundle:
    return load_bundle(BUNDLE_PATH)


def _build(*, fixture: Path, bundle: SolarBundle) -> Run:
    day = datetime.fromisoformat(fixture.name.removeprefix("origin=")).replace(tzinfo=UTC)
    # The `nwp` table gains every past day's run, so a fixture made from an older run would see a
    # fresher one. Reading only up to the fixture's own run reproduces the stale case.
    (fixture_run,) = pl.read_parquet(fixture / "outputs_contract.parquet")["nwp_init_time"].unique()
    native = solar_forecast_assets._read_native_nwp(
        settings=get_settings(), bundle=bundle, nwp_init_time=fixture_run
    )
    weather_init_time = solar_forecast_assets.choose_weather_run(native)
    assert weather_init_time == fixture_run
    matrix = build_inputs(
        native=native,
        bundle=bundle,
        weather_init_time=weather_init_time,
        power_fcst_init_time=day + timedelta(hours=12),
    )
    weather_to_power = weather_to_power_quantiles(bundle=bundle, matrix=matrix)
    calibrated = calibrate(bundle=bundle, matrix=matrix, weather_to_power=weather_to_power.mean)
    contract = solar_forecast_assets.contract_rows(
        assembled=assemble(bundle=bundle, matrix=matrix, quantiles=calibrated.mean),
        bundle=bundle,
        nwp_init_time=day,
        weather_init_time=weather_init_time,
    )
    return Run(
        fixture=fixture,
        bundle=bundle,
        matrix=matrix,
        weather_to_power=weather_to_power,
        calibrator_raw=calibrator_inputs(
            bundle=bundle, matrix=matrix, weather_to_power=weather_to_power.mean
        ),
        calibrated=calibrated,
        contract=contract,
    )


_RUNS: dict[Path, Run] = {}


@pytest.fixture(params=_fixture_dirs(), ids=lambda path: path.name)
def run(request: pytest.FixtureRequest, bundle: SolarBundle) -> Run:
    fixture = request.param
    if fixture not in _RUNS:
        _RUNS[fixture] = _build(fixture=fixture, bundle=bundle)
    return _RUNS[fixture]


def _stored(run: Run, name: str) -> pl.DataFrame:
    """Return a fixture file's rows in `run.matrix.rows` order, asserting the keys match."""
    keys = run.matrix.rows.select("time_series_id", "valid_time")
    stored = pl.read_parquet(run.fixture / name).with_columns(
        pl.col("time_series_id").cast(pl.Int32)
    )
    joined = keys.join(
        stored, on=["time_series_id", "valid_time"], how="left", maintain_order="left"
    )
    assert stored.height == keys.height == joined.height
    return joined


def _max_relative(want: np.ndarray, got: np.ndarray) -> float:
    """Return the largest absolute difference, each divided by the larger of `|want|` and 1."""
    want, got = want.astype(np.float64), got.astype(np.float64)
    assert np.array_equal(np.isnan(want), np.isnan(got)), "the NaN positions differ"
    finite = ~np.isnan(want)
    if not finite.any():
        return 0.0
    return float((np.abs(got[finite] - want[finite]) / np.maximum(np.abs(want[finite]), 1.0)).max())


def _max_abs(want: np.ndarray, got: np.ndarray) -> float:
    want, got = want.astype(np.float64), got.astype(np.float64)
    assert np.array_equal(np.isnan(want), np.isnan(got)), "the NaN positions differ"
    finite = ~np.isnan(want)
    return float(np.abs(got[finite] - want[finite]).max()) if finite.any() else 0.0


def _compare_inputs(*, run: Run, name: str, stage: Stage, raw: np.ndarray) -> None:
    stored = _stored(run, name)
    standardised = (raw - stage.mean) / stage.std
    for index, column in enumerate(stage.columns):
        want_raw = stored[f"raw__{column}"].fill_null(np.nan).to_numpy()
        want_std = stored[f"std__{column}"].fill_null(np.nan).to_numpy()
        assert _max_relative(want_raw, raw[:, index]) <= RELATIVE_TOLERANCE, column
        assert _max_relative(want_std, standardised[:, index]) <= RELATIVE_TOLERANCE, column


def _compare_quantiles(*, run: Run, name: str, stage: Stage, quantiles: StageQuantiles) -> None:
    stored = _stored(run, name)
    for position, seed in enumerate(stage.seeds):
        want = stored.select(f"seed{seed}__{label}" for label in LABELS).fill_null(np.nan)
        assert _max_abs(want.to_numpy(), quantiles.per_seed[position]) <= QUANTILE_TOLERANCE, seed
    want = stored.select(f"mean__{label}" for label in LABELS).fill_null(np.nan).to_numpy()
    assert _max_abs(want, quantiles.mean) <= QUANTILE_TOLERANCE


def test_weather_to_power_inputs(run: Run) -> None:
    run_rows = run.matrix.runs_the_model
    raw = run.matrix.rows.select(run.bundle.weather_to_power.columns).to_numpy()
    raw = np.where(run_rows[:, None], raw, np.nan)
    _compare_inputs(
        run=run, name="weather_to_power_inputs.parquet", stage=run.bundle.weather_to_power, raw=raw
    )


def test_weather_to_power_quantiles(run: Run) -> None:
    _compare_quantiles(
        run=run,
        name="weather_to_power_quantiles.parquet",
        stage=run.bundle.weather_to_power,
        quantiles=run.weather_to_power,
    )


def test_calibrator_inputs(run: Run) -> None:
    _compare_inputs(
        run=run,
        name="calibrator_inputs.parquet",
        stage=run.bundle.calibrator,
        raw=np.where(run.matrix.runs_the_model[:, None], run.calibrator_raw, np.nan),
    )


def test_calibrator_quantiles(run: Run) -> None:
    _compare_quantiles(
        run=run,
        name="calibrator_quantiles.parquet",
        stage=run.bundle.calibrator,
        quantiles=run.calibrated,
    )


def test_the_calibrator_keeps_the_median(run: Run) -> None:
    run_rows = run.matrix.runs_the_model
    assert np.allclose(
        run.calibrated.mean[run_rows, MEDIAN_INDEX],
        run.weather_to_power.mean[run_rows, MEDIAN_INDEX],
        rtol=0.0,
        atol=1e-12,
    )


def test_the_contract_rows(run: Run) -> None:
    stored = pl.read_parquet(run.fixture / "outputs_contract.parquet").with_columns(
        pl.col("time_series_id").cast(pl.Int32)
    )
    joined = run.contract.join(
        stored, on=["time_series_id", "valid_time"], how="full", suffix="_want"
    )
    assert joined.height == stored.height == run.contract.height
    scale = joined.join(
        run.bundle.farms.select("time_series_id", "power_scale_mw"), on="time_series_id"
    )["power_scale_mw"].to_numpy()
    for column in POWER_FCST_QUANTILE_COLUMNS:
        difference = (joined[column] - joined[f"{column}_want"]).abs().to_numpy() / scale
        assert difference.max() <= QUANTILE_TOLERANCE, column
    assert joined["nwp_init_time"].equals(joined["nwp_init_time_want"], check_names=False)
