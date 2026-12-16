"""Golden tests: `wind_forecaster` against a research bundle's fixtures.

The tests read the bundle at `Settings().bundles_path / "wind_farm"`, where `BUNDLES_PATH` sets the
bundles directory, which otherwise defaults to `bundles` under the local artifacts folder. They
skip when that directory holds no fixtures. The fixtures are computed from NGED telemetry-trained
weights on real weather, so they are not committed and the tests run on the workstation only.

Each fixture origin is a directory `fixtures/wind_s/origin=<YYYY-MM-DD>[-<scenario>]/`:

- `scenario.json`: `scenario` (`full`, `cutoff_72h`, or `whole_run_missing`);
- `ens_native.parquet`: the native members of the run, one copy per farm, keyed by
  `time_series_id`;
- `input_matrix.parquet`: `raw__<column>` and `std__<column>` for each input column;
- `outputs_native.parquet`: each seed's quantiles after the clamp and sort, `after_<label>`;
- `outputs_contract.parquet`: the quantiles in megawatts, `<label>` for `p1` to `p99`.

The weather comes from each fixture's own `ens_native.parquet`, never from the `nwp` table, so the
tests need no `DATA_PATH_INTERNAL`. The `-whole-run-missing` folder still holds the whole run, so
its test passes no weather rows, and production's own rule must then mask every row. The fixtures
hold 672 rows per farm and production writes 671, so the origin row is dropped, and the rows are
aligned on `time_series_id` and `valid_time`.

A quantile-valued column passes by a bound, not by matching every row, because float32 rounding of
the network's output can move a quantile a long way where a mixture weight sits just below a
quantile level. For each seed's quantiles and for the contract rows, the gap is at most
`QUANTILE_BOUND` on every row, and at most `QUANTILE_TOLERANCE` on at least
`MIN_WITHIN_TOLERANCE_SHARE` of the rows, counted column by column. Gaps are in fractions of
`capacity_scale_mw`; contract gaps are in MW divided by `capacity_scale_mw`. The rows over
`QUANTILE_TOLERANCE` are printed, so run with `-s` to see them. The weather inputs are compared only
on unmasked rows, because production's summaries are Float32, and a masked row must carry the
bundle's `fill_values`. Each `std__` column must match the fixture's own `raw__` column standardised
by the bundle's means and standard deviations.
"""

import json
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
from wind_forecaster import MODEL_NAME
from wind_forecaster.bundle import WEATHER_INPUT_COLUMNS, WindFarmBundle, load_bundle
from wind_forecaster.forecast import SeedQuantiles, network_quantiles, standardise
from wind_forecaster.inputs import WEATHER_COLUMNS, InputMatrix, build_inputs
from wind_forecaster.serving import ServedWindFarms, run_forecast

from nged_substation_forecast.defs.forecasters import LIVE_FORECASTERS

_ENTRY = next(entry for entry in LIVE_FORECASTERS if entry.name == "wind_farm")
BUNDLE_PATH = Path(get_settings().bundles_path) / _ENTRY.name
LABELS = tuple(quantile_label(level) for level in DELIVERY_QUANTILES)
INPUT_TOLERANCE = 1e-9
"""Absolute, for the lead and farm columns and the `masked` indicator, which are exact."""
SUMMARY_TOLERANCE = 2e-5
"""Absolute, for a weather input on an unmasked row, of the larger of the value and 1."""
STANDARDISED_TOLERANCE = 1e-9
QUANTILE_TOLERANCE = 2e-5
"""In fractions of the farm's scale, or in megawatts over the scale for the contract rows."""
QUANTILE_BOUND = 5e-4
"""The largest gap a quantile-valued column may have on any row, in the same units."""
MIN_WITHIN_TOLERANCE_SHARE = 0.95
"""The share of the rows on which each quantile-valued column must be within
`QUANTILE_TOLERANCE`."""
UNITS = "gaps in fractions of capacity_scale_mw; contract gaps in MW divided by capacity_scale_mw"


def _fixture_dirs() -> list[Path]:
    return sorted((BUNDLE_PATH / "fixtures" / "wind_s").glob("origin=*"))


pytestmark = pytest.mark.skipif(
    not _fixture_dirs(),
    reason=f"{BUNDLE_PATH} holds no fixtures; set BUNDLES_PATH to a directory with {_ENTRY.name}",
)


@dataclass(frozen=True)
class Run:
    fixture: Path
    bundle: WindFarmBundle
    matrix: InputMatrix
    quantiles: SeedQuantiles
    contract: pl.DataFrame


@pytest.fixture(scope="module")
def bundle() -> WindFarmBundle:
    return load_bundle(BUNDLE_PATH)


def _native(fixture: Path) -> pl.DataFrame:
    """Return the fixture's native members as `read_native_nwp` returns them, one row per cell."""
    return (
        pl.read_parquet(fixture / "ens_native.parquet")
        .select("h3_index", "init_time", "ensemble_member", "valid_time", *WEATHER_COLUMNS)
        .unique()
    )


def _build(*, fixture: Path, bundle: WindFarmBundle) -> Run:
    day = datetime.fromisoformat(fixture.name.removeprefix("origin=")[:10]).replace(tzinfo=UTC)
    scenario = json.loads((fixture / "scenario.json").read_text())["scenario"]
    native = _native(fixture)
    if scenario == "whole_run_missing":
        native = native.clear()
    weather_init_time = choose_weather_run(native)
    served = ServedWindFarms(bundle)
    # The package functions, not the asset, so that an origin before the refit time is served.
    matrix = build_inputs(
        native=native, bundle=bundle, weather_init_time=weather_init_time, nwp_init_time=day
    )
    contract = delivery_rows(
        quantiles_mw=run_forecast(bundle=bundle, matrix=matrix).quantiles_mw,
        sites=served.sites,
        release=served.release,
        model_name=MODEL_NAME,
        experiment_name=_ENTRY.experiment_name,
        weather_init_time=weather_init_time,
        nwp_init_time=day,
    )
    return Run(
        fixture=fixture,
        bundle=bundle,
        matrix=matrix,
        quantiles=network_quantiles(bundle=bundle, matrix=matrix),
        contract=contract,
    )


_RUNS: dict[Path, Run] = {}


@pytest.fixture(params=_fixture_dirs(), ids=lambda path: path.name)
def run(request: pytest.FixtureRequest, bundle: WindFarmBundle) -> Run:
    fixture = request.param
    if fixture not in _RUNS:
        _RUNS[fixture] = _build(fixture=fixture, bundle=bundle)
    return _RUNS[fixture]


def _stored(run: Run, name: str, *, seed: int | None = None) -> pl.DataFrame:
    """Return a fixture file's rows in `run.matrix.rows` order, asserting the keys match.

    The origin row, which production does not write, is dropped.
    """
    keys = run.matrix.rows.select("time_series_id", "valid_time")
    origin = keys.select(pl.col("valid_time").min()).item() - timedelta(minutes=30)
    stored = (
        pl.read_parquet(run.fixture / name)
        .with_columns(pl.col("time_series_id").cast(pl.Int32))
        .filter(pl.col("valid_time") > origin)
    )
    if seed is not None:
        stored = stored.filter(pl.col("seed") == seed)
    joined = keys.join(
        stored, on=["time_series_id", "valid_time"], how="left", maintain_order="left"
    )
    assert stored.height == keys.height == joined.height, name
    return joined


def _check_quantile_columns(*, run: Run, name: str, gaps: dict[str, np.ndarray]) -> None:
    """Assert the bound on each quantile-valued column's gaps, and print the rows over tolerance."""
    keys = run.matrix.rows.select("time_series_id", "valid_time")
    over_rows, faults, shares = [], [], []
    for column, gap in gaps.items():
        assert not np.isnan(gap).any(), f"{name} {column} has NaN gaps"
        over = gap > QUANTILE_TOLERANCE
        over_rows += [(*keys.row(int(i)), column, float(gap[i])) for i in np.flatnonzero(over)]
        share = 1.0 - over.sum() / len(gap)
        shares.append(share)
        if gap.max() > QUANTILE_BOUND or share < MIN_WITHIN_TOLERANCE_SHARE:
            faults.append(f"{column}: largest gap {gap.max():.3g}, share within {share:.4f}")
    largest = max(float(gap.max()) for gap in gaps.values())
    print(
        f"{run.fixture.name} {name}: lowest share within {QUANTILE_TOLERANCE} {min(shares):.4f},"
        f" largest gap {largest:.3g}, {len(over_rows)} value(s) over ({UNITS})"
    )
    for row in over_rows:
        print(f"  {row}")
    assert not faults, f"{name} ({UNITS}): {faults}; values over {QUANTILE_TOLERANCE}: {over_rows}"


def test_the_masked_rows_are_the_fixtures(run: Run) -> None:
    stored = _stored(run, "input_matrix.parquet")
    np.testing.assert_array_equal(run.matrix.masked, stored["raw__masked"].to_numpy() == 1.0)


def test_the_lead_and_farm_inputs(run: Run) -> None:
    stored = _stored(run, "input_matrix.parquet")
    for column in run.bundle.columns:
        if column in WEATHER_INPUT_COLUMNS:
            continue
        np.testing.assert_allclose(
            run.matrix.rows[column].to_numpy(),
            stored[f"raw__{column}"].to_numpy(),
            rtol=0.0,
            atol=INPUT_TOLERANCE,
            err_msg=column,
        )


def test_the_weather_inputs_on_unmasked_rows_and_the_fill_values_on_masked_rows(run: Run) -> None:
    stored = _stored(run, "input_matrix.parquet")
    masked = run.matrix.masked
    standardised = standardise(bundle=run.bundle, matrix=run.matrix).numpy()
    for index, column in enumerate(WEATHER_INPUT_COLUMNS):
        want = stored[f"raw__{column}"].to_numpy()
        got = run.matrix.rows[column].to_numpy()
        gap = np.abs(got[~masked] - want[~masked]) / np.maximum(np.abs(want[~masked]), 1.0)
        assert gap.max(initial=0.0) <= SUMMARY_TOLERANCE, column
        fill = run.bundle.fill_values[index]
        assert (want[masked] == fill).all(), column
        position = run.bundle.columns.index(column)
        standardised_fill = np.float32(
            (fill - run.bundle.mean[position]) / run.bundle.std[position]
        )
        assert (standardised[masked, position] == standardised_fill).all(), column


def test_the_standardisers_reproduce_the_fixtures_standardised_inputs(run: Run) -> None:
    stored = _stored(run, "input_matrix.parquet")
    for index, column in enumerate(run.bundle.columns):
        own = (stored[f"raw__{column}"].to_numpy() - run.bundle.mean[index]) / run.bundle.std[index]
        np.testing.assert_allclose(
            own,
            stored[f"std__{column}"].to_numpy(),
            rtol=0.0,
            atol=STANDARDISED_TOLERANCE,
            err_msg=column,
        )


def test_each_seeds_quantiles(run: Run) -> None:
    gaps = {}
    for position, seed in enumerate(run.bundle.seeds):
        stored = _stored(run, "outputs_native.parquet", seed=seed)
        for index, label in enumerate(LABELS):
            gaps[f"seed{seed} after_{label}"] = np.abs(
                run.quantiles.per_seed[position, :, index] - stored[f"after_{label}"].to_numpy()
            )
    _check_quantile_columns(run=run, name="outputs_native.parquet", gaps=gaps)


def test_the_contract_rows(run: Run) -> None:
    stored = _stored(run, "outputs_contract.parquet")
    keys = ["time_series_id", "valid_time"]
    assert run.contract.select(keys).equals(run.matrix.rows.select(keys))
    scale = (
        run.matrix.rows.select("time_series_id")
        .join(
            run.bundle.farms.select("time_series_id", "capacity_scale_mw"),
            on="time_series_id",
            how="left",
            maintain_order="left",
        )["capacity_scale_mw"]
        .to_numpy()
    )
    gaps = {
        column: np.abs(run.contract[column].to_numpy() - stored[label].to_numpy()) / scale
        for column, label in zip(POWER_FCST_QUANTILE_COLUMNS, LABELS, strict=True)
    }
    _check_quantile_columns(run=run, name="outputs_contract.parquet", gaps=gaps)
