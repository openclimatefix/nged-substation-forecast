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

A quantile-valued column passes by a bound, not by matching every row, because float32 rounding of
the network's output can move a quantile a long way where a mixture weight sits just below a
quantile level. The quantile-valued columns are each seed's and the seed mean's quantiles of both
stages, the calibrator's `raw__q50_frac` and 12 `raw__off_qXX` inputs, which are built from
`weather_to_power`'s quantiles, and the contract rows' quantile columns. Gaps are in fractions of
`power_scale_mw`; contract gaps are in MW divided by `power_scale_mw`. For each such column and
origin, the gap is at most `QUANTILE_BOUND` on every row, and at most `QUANTILE_TOLERANCE` on at
least `MIN_WITHIN_TOLERANCE_SHARE` of the daylight rows where the model ran, counted column by
column. The rows over `QUANTILE_TOLERANCE` are printed, so run with `-s` to see them, and are
listed in a failing assertion's message. Every other `raw__` input column must match to a relative
`RELATIVE_TOLERANCE`. Each `std__` column, those of the quantile-valued inputs included, must match
the fixture's own `raw__` column standardised by the bundle's means and standard deviations, to a
relative `RELATIVE_TOLERANCE`.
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
from forecaster_common.delivery import delivery_rows
from forecaster_common.weather_run import choose_weather_run
from solar_forecaster import MODEL_NAME
from solar_forecaster.bundle import (
    MEDIAN_INDEX,
    QUANTILE_INPUT_COLUMNS,
    SolarFarmBundle,
    Stage,
    load_bundle,
)
from solar_forecaster.forecast import (
    StageQuantiles,
    calibrate,
    calibrator_inputs,
    weather_to_power_quantiles,
)
from solar_forecaster.inputs import InputMatrix, build_inputs

from nged_substation_forecast.defs._live_forecast import read_native_nwp
from nged_substation_forecast.defs.forecasters import LIVE_FORECASTERS

_ENTRY = next(entry for entry in LIVE_FORECASTERS if entry.name == "solar_farm")
BUNDLE_PATH = Path(get_settings().solar_bundle_path)
LABELS = tuple(quantile_label(level) for level in DELIVERY_QUANTILES)
RELATIVE_TOLERANCE = 1e-5
"""Of the larger of the value and 1: `pressure_surface` is about 1e5 Pa."""
QUANTILE_TOLERANCE = 2e-5
"""In fractions of the farm's scale, or in megawatts over the scale for the contract rows."""
QUANTILE_BOUND = 5e-4
"""The largest gap a quantile-valued column may have on any row, in the same units."""
MIN_WITHIN_TOLERANCE_SHARE = 0.95
"""The share of the daylight rows where the model ran on which each quantile-valued column must be
within `QUANTILE_TOLERANCE`."""
UNITS = "gaps in fractions of power_scale_mw; contract gaps in MW divided by power_scale_mw"


def _fixture_dirs() -> list[Path]:
    return sorted((BUNDLE_PATH / "fixtures" / "solar_farm_nn_v1").glob("origin=*"))


pytestmark = pytest.mark.skipif(
    not _fixture_dirs(),
    reason=f"{BUNDLE_PATH} holds no fixtures; set SOLAR_BUNDLE_PATH to a bundle",
)


@dataclass(frozen=True)
class Run:
    fixture: Path
    bundle: SolarFarmBundle
    matrix: InputMatrix
    weather_to_power: StageQuantiles
    calibrator_raw: np.ndarray
    calibrated: StageQuantiles
    contract: pl.DataFrame


@pytest.fixture(scope="module")
def bundle() -> SolarFarmBundle:
    return load_bundle(BUNDLE_PATH)


def _build(*, fixture: Path, bundle: SolarFarmBundle) -> Run:
    day = datetime.fromisoformat(fixture.name.removeprefix("origin=")).replace(tzinfo=UTC)
    # The `nwp` table gains every past day's run, so a fixture made from an older run would see a
    # fresher one. Reading only up to the fixture's own run reproduces the stale case.
    (fixture_run,) = pl.read_parquet(fixture / "outputs_contract.parquet")["nwp_init_time"].unique()
    needs = bundle.weather
    native = read_native_nwp(
        settings=get_settings(),
        cells=needs.cells,
        columns=needs.columns,
        oldest_init_time=fixture_run - timedelta(days=needs.oldest_run_days),
        nwp_init_time=fixture_run,
    )
    weather_init_time = choose_weather_run(native)
    assert weather_init_time == fixture_run
    matrix = build_inputs(
        native=native,
        bundle=bundle,
        weather_init_time=weather_init_time,
        power_fcst_init_time=day + timedelta(hours=12),
    )
    weather_to_power = weather_to_power_quantiles(bundle=bundle, matrix=matrix)
    calibrated = calibrate(bundle=bundle, matrix=matrix, weather_to_power=weather_to_power.mean)
    # The end-to-end path of the live asset: `prepare`, `run`, and `delivery_rows`.
    prepared = bundle.prepare(
        nwp_init_time=day,
        weather_init_time=weather_init_time,
        weather=native,
        cleaned_power=None,
    )
    contract = delivery_rows(
        quantiles_mw=prepared.run().quantiles_mw,
        sites=bundle.sites,
        release=bundle.release,
        model_name=MODEL_NAME,
        experiment_name=_ENTRY.experiment_name,
        weather_init_time=prepared.weather_init_time,
        nwp_init_time=day,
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
def run(request: pytest.FixtureRequest, bundle: SolarFarmBundle) -> Run:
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


def _gap(want: np.ndarray, got: np.ndarray) -> np.ndarray:
    """Return Float64 `|got - want|`, NaN where both are NaN, asserting the NaN positions match."""
    want, got = want.astype(np.float64), got.astype(np.float64)
    assert np.array_equal(np.isnan(want), np.isnan(got)), "the NaN positions differ"
    return np.abs(got - want)


def _check_quantile_columns(*, run: Run, name: str, gaps: dict[str, np.ndarray]) -> None:
    """Assert the bound on each quantile-valued column's gaps, and print the rows over tolerance.

    Args:
        run: The origin, whose `runs_the_model` rows set the share.
        name: The fixture file, for the messages.
        gaps: Float64 (rows,) gaps in `run.matrix.rows` order, keyed by column.
    """
    keys = run.matrix.rows.select("time_series_id", "valid_time")
    run_rows = run.matrix.runs_the_model
    over_rows, faults, shares = [], [], []
    for column, gap in gaps.items():
        over = np.nan_to_num(gap, nan=0.0) > QUANTILE_TOLERANCE
        over_rows += [(*keys.row(int(i)), column, float(gap[i])) for i in np.flatnonzero(over)]
        share = 1.0 - over[run_rows].sum() / max(int(run_rows.sum()), 1)
        largest = float(np.nanmax(gap)) if not np.isnan(gap).all() else 0.0
        shares.append(share)
        if largest > QUANTILE_BOUND or share < MIN_WITHIN_TOLERANCE_SHARE:
            faults.append(f"{column}: largest gap {largest:.3g}, share within {share:.4f}")
    largest = max(
        (float(np.nanmax(gap)) for gap in gaps.values() if not np.isnan(gap).all()), default=0.0
    )
    print(
        f"{run.fixture.name} {name}: lowest share within {QUANTILE_TOLERANCE} {min(shares):.4f},"
        f" largest gap {largest:.3g}, {len(over_rows)} value(s) over ({UNITS})"
    )
    for row in over_rows:
        print(f"  {row}")
    assert not faults, f"{name} ({UNITS}): {faults}; values over {QUANTILE_TOLERANCE}: {over_rows}"


def _compare_inputs(*, run: Run, name: str, stage: Stage, raw: np.ndarray) -> None:
    """Compare the `raw__` and `std__` columns; the quantile-valued ones go through the bound."""
    stored = _stored(run, name)
    quantile_gaps = {}
    for index, column in enumerate(stage.columns):
        want_raw = stored[f"raw__{column}"].fill_null(np.nan).to_numpy()
        want_std = stored[f"std__{column}"].fill_null(np.nan).to_numpy()
        if column in QUANTILE_INPUT_COLUMNS:
            quantile_gaps[f"raw__{column}"] = _gap(want_raw, raw[:, index])
        else:
            assert _max_relative(want_raw, raw[:, index]) <= RELATIVE_TOLERANCE, column
        own_standardised = (want_raw - stage.mean[index]) / stage.std[index]
        assert _max_relative(want_std, own_standardised) <= RELATIVE_TOLERANCE, column
    if quantile_gaps:
        _check_quantile_columns(run=run, name=name, gaps=quantile_gaps)


def _compare_quantiles(*, run: Run, name: str, stage: Stage, quantiles: StageQuantiles) -> None:
    stored = _stored(run, name)
    gaps = {}
    for position, seed in enumerate(stage.seeds):
        for index, label in enumerate(LABELS):
            want = stored[f"seed{seed}__{label}"].fill_null(np.nan).to_numpy()
            gaps[f"seed{seed}__{label}"] = _gap(want, quantiles.per_seed[position, :, index])
    for index, label in enumerate(LABELS):
        want = stored[f"mean__{label}"].fill_null(np.nan).to_numpy()
        gaps[f"mean__{label}"] = _gap(want, quantiles.mean[:, index])
    _check_quantile_columns(run=run, name=name, gaps=gaps)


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
    stored = _stored(run, "outputs_contract.parquet")
    keys = ["time_series_id", "valid_time"]
    assert run.contract.select(keys).equals(run.matrix.rows.select(keys))
    scale = (
        run.matrix.rows.select("time_series_id")
        .join(
            run.bundle.farms.select("time_series_id", "power_scale_mw"),
            on="time_series_id",
            how="left",
            maintain_order="left",
        )["power_scale_mw"]
        .to_numpy()
    )
    gaps = {
        column: _gap(stored[column].to_numpy(), run.contract[column].to_numpy()) / scale
        for column in POWER_FCST_QUANTILE_COLUMNS
    }
    _check_quantile_columns(run=run, name="outputs_contract.parquet", gaps=gaps)
    assert run.contract["nwp_init_time"].equals(stored["nwp_init_time"], check_names=False)
