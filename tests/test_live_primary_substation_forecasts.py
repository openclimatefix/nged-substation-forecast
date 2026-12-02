"""Tests of the ``live_primary_substation_forecasts`` asset, on a synthetic bundle and tiny tables.

The bundle has two Primaries with random weights (``_step5_bundle_test_data``): Primary 101 is in
MVA and Primary 102 in MW. The ``nwp`` table holds two members of each daily 00Z run on the two
Primaries' cells, at the ENS lead schedule out to 360 hours.
"""

import logging
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Final, cast

import numpy as np
import polars as pl
import pytest
from _cleaned_power_test_data import write_cleaned_copy
from _nwp_test_data import nwp_records, write_test_nwp
from _step5_bundle_test_data import PRIMARIES, write_bundle
from contracts.power_schemas import POWER_FCST_QUANTILE_COLUMNS
from contracts.settings import Settings
from dagster import (
    AssetExecutionContext,
    AssetKey,
    AssetMaterialization,
    DagsterInstance,
    Failure,
    RetryRequested,
    RunRequest,
    SkipReason,
    build_asset_context,
    build_sensor_context,
    materialize,
)
from deltalake import write_deltalake
from deltalake.exceptions import (
    CommitFailedError,
    DeltaError,
    SchemaMismatchError,
    TableNotFoundError,
)
from substation_demand_forecaster.bundle import load_bundle
from substation_demand_forecaster.features import (
    INPUT_STEPS,
    STEPS_PER_DAY,
    grid_index,
    lag_indices,
    native_origin,
)

from nged_substation_forecast.definitions import defs
from nged_substation_forecast.defs import primary_substation_forecast_assets as module
from nged_substation_forecast.defs import schedules
from nged_substation_forecast.defs.primary_substation_forecast_assets import (
    HISTORY_DAYS,
    MAX_RETRIES,
    OLDEST_WEATHER_RUN_DAYS,
    contract_rows,
    describe_run_faults,
    live_primary_substation_forecasts,
)

pytestmark = pytest.mark.integration

_DAY = datetime(2026, 4, 17, tzinfo=UTC)
_PARTITION = "2026-04-17"
_INIT = _DAY + timedelta(hours=12)
_CELLS = tuple(primary["h3_res_5"] for primary in PRIMARIES)
_MEMBERS = (0, 1)
_OTHER_MODEL = "ICON_EU"


_WHOLE_RUN: Final[tuple[timedelta, ...]] = (timedelta(0), timedelta(hours=360))


def _run_records(
    init_time: datetime,
    cells: tuple[int, ...] = _CELLS,
    valid_times: tuple[timedelta, ...] = _WHOLE_RUN,
) -> list[dict]:
    """The rows of one run, at every native lead between the first and last of `valid_times`."""
    return [
        record
        for cell in cells
        for record in nwp_records(
            cell,
            init_time,
            _MEMBERS,
            init_time=init_time,
            valid_times=[init_time + lead for lead in valid_times],
        )
    ]


def _write_nwp(
    path: Path,
    *,
    days_back: Iterable[int],
    cells: Mapping[int, tuple[int, ...]] | None = None,
    valid_times: Mapping[int, tuple[timedelta, ...]] | None = None,
) -> None:
    """Write the runs `days_back` days before `_DAY`.

    `cells` and `valid_times` override, per number of days back, the H3 cells a run covers and the
    leads it reaches; every other run covers both Primaries' cells out to 360 hours. Each run is
    written again under a second weather model, 50 °C warmer, which the forecast must never read.
    """
    cells = cells or {}
    valid_times = valid_times or {}
    records = [
        record
        for back in days_back
        for record in _run_records(
            _DAY - timedelta(days=back),
            cells=cells.get(back, _CELLS),
            valid_times=valid_times.get(back, _WHOLE_RUN),
        )
    ]
    write_test_nwp(str(path), records)
    _write_other_model(path)


def _write_other_model(path: Path) -> None:
    """Append every run in the `nwp` table again under `_OTHER_MODEL`, 50 °C warmer."""
    other = pl.read_delta(str(path)).with_columns(
        nwp_model_id=pl.lit(_OTHER_MODEL), temperature_2m=pl.col("temperature_2m") + 50.0
    )
    write_deltalake(
        str(path), other.to_arrow(), mode="append", partition_by=["nwp_model_id", "init_time"]
    )


def _write_power(nged_path: Path) -> None:
    origin = native_origin(_DAY)
    times = pl.datetime_range(
        origin - timedelta(days=9), origin, interval="30m", time_zone="UTC", eager=True
    )
    raw = nged_path / "power_time_series.delta"
    pl.DataFrame(
        {
            "time_series_id": [p["time_series_id"] for p in PRIMARIES for _ in times],
            "time": [t for _ in PRIMARIES for t in times],
            "power": [0.5 * p["capacity_mw"] for p in PRIMARIES for _ in times],
        }
    ).cast(
        {"time_series_id": pl.Int32, "time": pl.Datetime("us", "UTC"), "power": pl.Float32}
    ).write_delta(str(raw), delta_write_options={"partition_by": "time_series_id"})
    write_cleaned_copy(raw)


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """Point every setting the asset reads at temporary tables and a synthetic bundle."""
    nged_path = tmp_path / "NGED"
    nged_path.mkdir()
    paths = {
        "nged": nged_path,
        "nwp": tmp_path / "NWP",
        "forecasts": tmp_path / "power_forecasts",
        "bundle": write_bundle(tmp_path / "bundle"),
    }
    monkeypatch.setenv("NGED_DATA_PATH", str(nged_path))
    monkeypatch.setenv("NWP_DATA_PATH", str(paths["nwp"]))
    monkeypatch.setenv("POWER_FORECASTS_DATA_PATH", str(paths["forecasts"]))
    monkeypatch.setenv("PRIMARY_SUBSTATION_BUNDLE_PATH", str(paths["bundle"]))
    _write_power(nged_path)
    return paths


@pytest.fixture
def degradations(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Record every `report_asset_degradation` call the asset makes."""
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(module, "report_asset_degradation", lambda **kw: calls.append(kw))
    return calls


@pytest.fixture
def today() -> datetime:
    """Today's 00Z run, recent enough for the asset to retry."""
    return datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)


def _us(stamp: datetime) -> np.ndarray:
    return np.array([int(stamp.timestamp() * 1_000_000)], dtype=np.int64)


def _materialize(instance: DagsterInstance, partition_key: str = _PARTITION) -> dict[str, Any]:
    """Materialise the partition and return its output metadata, as plain values."""
    result = materialize(
        [live_primary_substation_forecasts], partition_key=partition_key, instance=instance
    )
    assert result.success
    (materialization,) = result.asset_materializations_for_node("live_primary_substation_forecasts")
    return {key: value.value for key, value in materialization.metadata.items()}


def test_writes_671_rows_per_primary_from_12_30_to_11_30_14_days_later(
    env: dict[str, Path],
    dagster_instance: DagsterInstance,
    degradations: list[dict[str, Any]],
) -> None:
    _write_nwp(env["nwp"], days_back=list(range(14)))
    _materialize(dagster_instance)

    rows = pl.read_delta(str(env["forecasts"]))
    assert rows.height == 2 * 671
    assert rows.group_by("time_series_id").len()["len"].to_list() == [671, 671]
    assert rows["valid_time"].min() == _INIT + timedelta(minutes=30)
    assert rows["valid_time"].max() == _INIT + timedelta(days=14, minutes=-30)
    assert (rows["valid_time"] > rows["power_fcst_init_time"]).all()
    assert (rows["power_fcst_init_time"] == _INIT).all()
    assert (rows["nwp_init_time"] == _DAY).all()
    assert rows["experiment_name"].unique().to_list() == ["primary_substation_demand_forecaster"]
    assert rows["fold_id"].unique().to_list() == ["live"]
    # Two members per cell makes every run incomplete, and nothing else is missing.
    assert [call["fingerprint"][1] for call in degradations] == [
        "history_run_incomplete",
        "day_run_incomplete",
    ]


def test_a_second_run_of_the_partition_replaces_its_rows(
    env: dict[str, Path], dagster_instance: DagsterInstance, degradations: list[dict[str, Any]]
) -> None:
    _write_nwp(env["nwp"], days_back=list(range(14)))
    _materialize(dagster_instance)
    _materialize(dagster_instance)
    assert pl.read_delta(str(env["forecasts"])).height == 2 * 671


def test_a_rerun_replaces_only_its_own_init_time_and_experiment(
    env: dict[str, Path], dagster_instance: DagsterInstance, degradations: list[dict[str, Any]]
) -> None:
    _write_nwp(env["nwp"], days_back=list(range(-1, 14)))
    _materialize(dagster_instance)
    path = str(env["forecasts"])
    # Another live forecaster's rows at the init time the re-run replaces.
    other = pl.read_delta(path).with_columns(
        pl.col("power_fcst_init_time", "valid_time", "nwp_init_time") + timedelta(days=1),
        experiment_name=pl.lit("another_live_forecaster"),
    )
    other.write_delta(path, mode="append")
    next_day = (_DAY + timedelta(days=1)).date().isoformat()
    _materialize(dagster_instance, partition_key=next_day)
    _materialize(dagster_instance, partition_key=next_day)

    rows = pl.read_delta(path)
    ours = rows.filter(pl.col("experiment_name") == module.EXPERIMENT_NAME)
    assert ours.group_by("power_fcst_init_time").len().sort("power_fcst_init_time")[
        "len"
    ].to_list() == [2 * 671, 2 * 671]
    assert rows.filter(pl.col("experiment_name") == "another_live_forecaster").height == 2 * 671


class _Noon(datetime):
    """`datetime` whose `now` is 13:00 UTC on `_DAY`, so `_PARTITION` is today's partition."""

    @classmethod
    def now(cls, tz: Any = None) -> _Noon:
        return cls(2026, 4, 17, 13, tzinfo=UTC)


@pytest.fixture
def checkins(monkeypatch: pytest.MonkeyPatch, env: dict[str, Path]) -> list[bool]:
    """Record each check-in, as whether the forecasts table existed when it was sent."""
    calls: list[bool] = []
    monkeypatch.setattr(
        module,
        "send_primary_substation_forecast_checkin",
        lambda settings: calls.append(env["forecasts"].exists()),
    )
    return calls


def test_todays_partition_checks_in_after_the_write(
    env: dict[str, Path],
    dagster_instance: DagsterInstance,
    degradations: list[dict[str, Any]],
    checkins: list[bool],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "datetime", _Noon)
    _write_nwp(env["nwp"], days_back=list(range(14)))
    _materialize(dagster_instance)
    assert checkins == [True]


def test_a_past_partition_sends_no_checkin(
    env: dict[str, Path],
    dagster_instance: DagsterInstance,
    degradations: list[dict[str, Any]],
    checkins: list[bool],
) -> None:
    _write_nwp(env["nwp"], days_back=list(range(14)))
    _materialize(dagster_instance)
    assert env["forecasts"].exists()
    assert checkins == []


def test_a_missing_day_run_on_todays_partition_writes_and_checks_in_at_once(
    env: dict[str, Path],
    dagster_instance: DagsterInstance,
    degradations: list[dict[str, Any]],
    checkins: list[bool],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "datetime", _Noon)
    retries: list[Any] = []
    monkeypatch.setattr(module, "report_asset_retry", lambda **kw: retries.append(kw))
    _write_nwp(env["nwp"], days_back=range(1, 14))
    metadata = _materialize(dagster_instance)
    assert metadata["n_rows"] == 2 * 671
    assert checkins == [True]
    assert retries == []
    assert "day_run_missing" in [call["fingerprint"][1] for call in degradations]


def test_a_bundle_past_its_refit_month_is_reported_once(
    env: dict[str, Path], dagster_instance: DagsterInstance, degradations: list[dict[str, Any]]
) -> None:
    write_bundle(env["bundle"], manifest_overrides={"refit_month": "2026-02"})
    _write_nwp(env["nwp"], days_back=list(range(14)))
    _materialize(dagster_instance)
    stale = [call for call in degradations if call["fingerprint"][1] == "bundle_stale"]
    assert len(stale) == 1
    assert "2 month(s) after its refit month" in str(stale[0]["exc"])


def test_expected_weather_rows_no_run_covers_are_reported(
    env: dict[str, Path], dagster_instance: DagsterInstance, degradations: list[dict[str, Any]]
) -> None:
    # Only the day's run and the run 1 day back: no run covers the lags' earlier half-hours.
    _write_nwp(env["nwp"], days_back=[0, 1])
    _materialize(dagster_instance)
    kinds = [call["fingerprint"][1] for call in degradations]
    assert "expected_weather_uncovered" in kinds
    uncovered = degradations[kinds.index("expected_weather_uncovered")]
    assert "expected-weather row(s) that no ENS run covers" in str(uncovered["exc"])


def test_a_missing_history_run_is_reported_and_the_forecast_still_written(
    env: dict[str, Path], dagster_instance: DagsterInstance, degradations: list[dict[str, Any]]
) -> None:
    _write_nwp(env["nwp"], days_back=[back for back in range(14) if back != 5])
    _materialize(dagster_instance)

    assert pl.read_delta(str(env["forecasts"])).height == 2 * 671
    history = [call for call in degradations if call["fingerprint"][1] == "history_runs_missing"]
    assert len(history) == 1
    assert "2026-04-12" in str(history[0]["exc"])


def _day_run_missing(degradations: list[dict[str, Any]]) -> list[str]:
    return [
        str(call["exc"]) for call in degradations if call["fingerprint"][1] == "day_run_missing"
    ]


def test_an_absent_day_run_is_forecast_from_the_run_one_day_back(
    env: dict[str, Path], dagster_instance: DagsterInstance, degradations: list[dict[str, Any]]
) -> None:
    _write_nwp(env["nwp"], days_back=range(1, 14))
    metadata = _materialize(dagster_instance)

    rows = pl.read_delta(str(env["forecasts"]))
    assert rows.height == 2 * 671
    assert (rows["nwp_init_time"] == _DAY - timedelta(days=1)).all()
    assert (rows["power_fcst_init_time"] == _INIT).all()
    assert metadata["nwp_init_time"] == str(_DAY - timedelta(days=1))
    (message,) = _day_run_missing(degradations)
    assert "from the 2026-04-16 00Z ENS run, 1 missed run old" in message


@pytest.mark.parametrize("k", [2, 3, OLDEST_WEATHER_RUN_DAYS])
def test_the_freshest_usable_run_is_used_however_old(
    env: dict[str, Path],
    dagster_instance: DagsterInstance,
    degradations: list[dict[str, Any]],
    k: int,
) -> None:
    _write_nwp(env["nwp"], days_back=range(k, 16))
    _materialize(dagster_instance)

    rows = pl.read_delta(str(env["forecasts"]))
    assert rows.height == 2 * 671
    assert (rows["nwp_init_time"] == _DAY - timedelta(days=k)).all()
    (message,) = _day_run_missing(degradations)
    assert f"{k} missed runs old" in message


def test_with_no_usable_run_the_forecast_is_made_from_average_weather(
    env: dict[str, Path], dagster_instance: DagsterInstance, degradations: list[dict[str, Any]]
) -> None:
    # The run 15 days back is the only run, and it is older than the read reaches.
    _write_nwp(env["nwp"], days_back=[OLDEST_WEATHER_RUN_DAYS + 1])
    metadata = _materialize(dagster_instance)

    rows = pl.read_delta(str(env["forecasts"]))
    assert rows.height == 2 * 671
    assert rows["nwp_init_time"].is_null().all()
    assert metadata["nwp_init_time"] == "none"
    (message,) = _day_run_missing(degradations)
    assert (
        "from average weather: no usable run in the runs read, from 2026-04-03 to 2026-04-17"
        in (message)
    )
    assert "expected_weather_uncovered" in [call["fingerprint"][1] for call in degradations]


@pytest.mark.parametrize(
    ("cells", "valid_times"),
    [(_CELLS, (timedelta(0),)), ((_CELLS[0] + 1,), _WHOLE_RUN)],
    ids=["lead-0-only", "no-primarys-cell"],
)
def test_an_unusable_day_run_is_forecast_from_the_run_one_day_back(
    env: dict[str, Path],
    dagster_instance: DagsterInstance,
    degradations: list[dict[str, Any]],
    cells: tuple[int, ...],
    valid_times: tuple[timedelta, ...],
) -> None:
    _write_nwp(env["nwp"], days_back=range(14), cells={0: cells}, valid_times={0: valid_times})
    _materialize(dagster_instance)

    rows = pl.read_delta(str(env["forecasts"]))
    assert rows.height == 2 * 671
    assert (rows["nwp_init_time"] == _DAY - timedelta(days=1)).all()
    (message,) = _day_run_missing(degradations)
    assert "1 missed run old" in message


def test_a_fallback_runs_faults_are_reported_as_a_history_runs_faults(
    env: dict[str, Path], dagster_instance: DagsterInstance, degradations: list[dict[str, Any]]
) -> None:
    _write_nwp(env["nwp"], days_back=range(1, 14), cells={1: _CELLS[:1]})
    _materialize(dagster_instance)

    kinds = [call["fingerprint"][1] for call in degradations]
    assert "day_run_incomplete" not in kinds
    (history,) = [
        str(call["exc"])
        for call in degradations
        if call["fingerprint"][1] == "history_run_incomplete"
    ]
    assert f"2026-04-16: no rows in H3 cell(s) [{_CELLS[1]}]" in history


def _fake_context(retry_number: int) -> AssetExecutionContext:
    """The two attributes `_retry_transient_io` reads from a Dagster context."""
    namespace = SimpleNamespace(retry_number=retry_number, log=logging.getLogger(__name__))
    return cast(AssetExecutionContext, namespace)


def test_a_backfill_reads_no_run_newer_than_its_own(env: dict[str, Path]) -> None:
    _write_nwp(env["nwp"], days_back=[-2, -1, 0, 1])
    native = module._read_native_nwp(
        settings=Settings(), bundle=load_bundle(env["bundle"]), nwp_init_time=_DAY
    )
    assert native["init_time"].max() == _DAY
    assert native["init_time"].n_unique() == 2


def _fractions(values: Callable[[int], float], rows: int) -> pl.DataFrame:
    return pl.DataFrame(
        {
            column: [values(k) + 0.01 * j for j in range(rows)]
            for k, column in enumerate(POWER_FCST_QUANTILE_COLUMNS)
        }
    )


def test_contract_rows_scale_by_capacity_and_clamp_only_the_mva_primary(
    tmp_path: Path,
) -> None:
    bundle = load_bundle(write_bundle(tmp_path / "bundle"))
    valid = [_INIT + timedelta(minutes=30 * k) for k in (-1, 0, 1, 2)]
    keys = pl.DataFrame(
        {
            "primary_index": [0, 0, 0, 0, 1, 1, 1, 1],
            "time_series_id": [101, 101, 101, 101, 102, 102, 102, 102],
            "valid_time": valid + valid,
        }
    ).cast({"time_series_id": pl.Int32, "valid_time": pl.Datetime("us", "UTC")})
    # Quantile k holds the fraction -0.3 + 0.05 k, so the low quantiles are negative.
    quantiles = _fractions(lambda k: -0.3 + 0.05 * k, rows=8)
    rows = contract_rows(
        keys=keys, quantiles=quantiles, bundle=bundle, nwp_init_time=_DAY, weather_init_time=_DAY
    )

    # The rows at and before 12:00 UTC are dropped.
    assert rows.height == 4
    assert (rows["valid_time"] > _INIT).all()
    mw = rows.filter(pl.col("time_series_id") == 102)
    # The megawatts come from `capacity_mw`, never from `effective_capacity_mw`.
    expected_p1 = [(-0.3 + 0.01 * j) * PRIMARIES[1]["capacity_mw"] for j in (6, 7)]
    assert mw["power_fcst_p1"].to_list() == pytest.approx(expected_p1, rel=1e-6)
    mva = rows.filter(pl.col("time_series_id") == 101)
    assert mva["power_fcst_p1"].to_list() == [0.0, 0.0]
    assert mva["power_fcst_p99"].to_list() == pytest.approx(
        [(-0.3 + 0.05 * 12 + 0.01 * j) * PRIMARIES[0]["capacity_mw"] for j in (2, 3)], rel=1e-6
    )
    assert bundle.model_release != 0
    assert (rows["power_fcst_model_version"] == bundle.model_release).all()


def _day_run(cells: tuple[int, ...] = _CELLS) -> pl.DataFrame:
    frame = pl.DataFrame(_run_records(_DAY, cells=cells))
    return frame.with_columns(pl.col("init_time", "valid_time").cast(pl.Datetime("us", "UTC")))


def test_describe_run_faults_names_each_shortfall(tmp_path: Path) -> None:
    bundle = load_bundle(write_bundle(tmp_path / "bundle"))
    whole = pl.concat(
        [_day_run().with_columns(ensemble_member=pl.lit(member)) for member in range(51)]
    )
    assert describe_run_faults(native=whole, init_time=_DAY, bundle=bundle) == []

    lead_6 = _DAY + timedelta(hours=6)
    faulty = whole.filter(
        pl.col("h3_index") == _CELLS[0],
        pl.col("valid_time") != lead_6,
        pl.col("valid_time") <= _DAY + timedelta(hours=300),
    ).with_columns(
        downward_short_wave_radiation_flux_surface=pl.when(pl.col("ensemble_member") == 3)
        .then(None)
        .otherwise(pl.col("downward_short_wave_radiation_flux_surface"))
    )
    faulty = faulty.filter(pl.col("ensemble_member") != 50)
    faults = describe_run_faults(native=faulty, init_time=_DAY, bundle=bundle)
    assert len(faults) == 5
    assert str(_CELLS[1]) in faults[0]
    assert "fewer than 51 members at some lead" in faults[1]
    assert faults[2] == f"missing lead time(s) in hours, by H3 cell: {{{_CELLS[0]}: [6]}}"
    assert faults[3] == f"the run stops short of 360 h, by H3 cell: {{{_CELLS[0]}: 300}}"
    assert "null or non-finite downward_short_wave_radiation_flux_surface" in faults[4]


def test_describe_run_faults_finds_a_lead_missing_from_one_cell_only(tmp_path: Path) -> None:
    bundle = load_bundle(write_bundle(tmp_path / "bundle"))
    whole = pl.concat(
        [_day_run().with_columns(ensemble_member=pl.lit(member)) for member in range(51)]
    )
    lead_6 = _DAY + timedelta(hours=6)
    faulty = whole.filter((pl.col("h3_index") != _CELLS[1]) | (pl.col("valid_time") != lead_6))
    faults = describe_run_faults(native=faulty, init_time=_DAY, bundle=bundle)
    assert faults == [f"missing lead time(s) in hours, by H3 cell: {{{_CELLS[1]}: [6]}}"]


def test_the_cleaned_power_read_reaches_every_week_lag(env: dict[str, Path]) -> None:
    bundle = load_bundle(env["bundle"])
    power = module._read_cleaned_power(settings=Settings(), bundle=bundle, nwp_init_time=_DAY)
    origin = grid_index(_us(native_origin(_DAY)))[0]
    target = origin + 1 + np.arange(INPUT_STEPS)
    _, week = lag_indices(
        target_index=target, origin_index=np.full(INPUT_STEPS, origin), lags=bundle.lags
    )
    read = set(grid_index(power["time"].dt.epoch("us").to_numpy()).tolist())
    # The earliest week lag is about 8 days before the origin.
    assert origin - week.min() > 7 * STEPS_PER_DAY
    assert set(week.tolist()) <= read


def test_the_written_quantiles_are_the_seed_mean(
    env: dict[str, Path],
    dagster_instance: DagsterInstance,
    degradations: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    forecasts: list[Any] = []
    written: list[pl.DataFrame] = []
    original_forecast, original_rows = module.forecast, module.contract_rows

    def record_forecast(**kwargs: Any) -> Any:
        forecasts.append(original_forecast(**kwargs))
        return forecasts[-1]

    def record_rows(**kwargs: Any) -> Any:
        written.append(kwargs["quantiles"])
        return original_rows(**kwargs)

    monkeypatch.setattr(module, "forecast", record_forecast)
    monkeypatch.setattr(module, "contract_rows", record_rows)
    _write_nwp(env["nwp"], days_back=list(range(14)))
    _materialize(dagster_instance)

    (out,) = forecasts
    assert out.per_seed.shape[0] == 2
    assert not np.allclose(out.per_seed[0], out.mean)
    np.testing.assert_array_equal(written[0].to_numpy(), out.mean)


def test_a_missing_run_one_day_back_is_named(
    env: dict[str, Path], dagster_instance: DagsterInstance, degradations: list[dict[str, Any]]
) -> None:
    _write_nwp(env["nwp"], days_back=[back for back in range(14) if back != 1])
    _materialize(dagster_instance)
    history = [call for call in degradations if call["fingerprint"][1] == "history_runs_missing"]
    assert len(history) == 1
    assert "missing 1 of the 13 history run(s) (2026-04-16)" in str(history[0]["exc"])


@pytest.mark.parametrize(
    ("refit_month", "day", "months"),
    [
        ("2026-12", datetime(2027, 1, 5, tzinfo=UTC), 1),
        ("2024-03", datetime(2026, 3, 31, tzinfo=UTC), 24),
        ("2026-04", datetime(2026, 4, 30, tzinfo=UTC), 0),
    ],
)
def test_months_past_refit_counts_calendar_months(
    refit_month: str, day: datetime, months: int
) -> None:
    bundle = cast("Any", SimpleNamespace(refit_month=refit_month))
    assert module.months_past_refit(bundle=bundle, nwp_init_time=day) == months


@pytest.mark.parametrize(
    ("refit_month", "refit_time_utc"),
    [
        # A bundle of the next month, so the partition is before its refit month.
        ("2026-05", "2026-05-01T00:00:00+00:00"),
        # A refit time 1 second after the partition's 12:00 UTC origin.
        ("2026-04", "2026-04-17T12:00:01+00:00"),
    ],
)
def test_a_partition_before_the_bundles_refit_time_is_refused(
    env: dict[str, Path],
    dagster_instance: DagsterInstance,
    degradations: list[dict[str, Any]],
    checkins: list[bool],
    monkeypatch: pytest.MonkeyPatch,
    refit_month: str,
    refit_time_utc: str,
) -> None:
    monkeypatch.setattr(module, "datetime", _Noon)
    write_bundle(
        env["bundle"],
        manifest_overrides={"refit_month": refit_month, "refit_time_utc": refit_time_utc},
    )
    _write_nwp(env["nwp"], days_back=list(range(14)))
    with pytest.raises(Failure, match=rf"partition 2026-04-17.*refit month {refit_month}"):
        live_primary_substation_forecasts(build_asset_context(partition_key=_PARTITION))
    assert not env["forecasts"].exists()
    assert checkins == []
    assert degradations == []


@pytest.mark.parametrize(
    ("refit_month", "day", "stale"),
    [
        ("2026-03", datetime(2026, 4, 7, tzinfo=UTC), False),
        ("2026-03", datetime(2026, 4, 8, tzinfo=UTC), True),
        ("2026-02", datetime(2026, 4, 1, tzinfo=UTC), True),
        ("2026-04", datetime(2026, 4, 30, tzinfo=UTC), False),
    ],
)
def test_the_bundle_is_stale_a_week_into_the_month_after_its_refit_month(
    refit_month: str, day: datetime, stale: bool, degradations: list[dict[str, Any]]
) -> None:
    bundle = cast("Any", SimpleNamespace(refit_month=refit_month))
    module._report_stale_bundle(settings=Settings(), bundle=bundle, nwp_init_time=day)
    assert [call["fingerprint"][1] for call in degradations] == (["bundle_stale"] if stale else [])


def test_a_day_run_missing_one_primarys_cell_is_forecast_and_reported(
    env: dict[str, Path], dagster_instance: DagsterInstance, degradations: list[dict[str, Any]]
) -> None:
    _write_nwp(env["nwp"], days_back=range(14), cells={0: _CELLS[:1]})
    assert _materialize(dagster_instance)["n_rows"] == 2 * 671
    incomplete = [call for call in degradations if call["fingerprint"][1] == "day_run_incomplete"]
    assert len(incomplete) == 1
    assert f"no rows in H3 cell(s) [{_CELLS[1]}]" in str(incomplete[0]["exc"])


def test_the_metadata_counts_missing_lags_and_primaries_without_readings(
    env: dict[str, Path], dagster_instance: DagsterInstance, degradations: list[dict[str, Any]]
) -> None:
    _write_nwp(env["nwp"], days_back=list(range(14)))
    metadata = _materialize(dagster_instance)
    assert metadata["n_primaries_without_readings"] == 0
    assert metadata["day_lag_missing_fraction"] == 0.0
    assert metadata["week_lag_missing_fraction"] == 0.0
    assert "primaries_without_readings" not in [call["fingerprint"][1] for call in degradations]

    # Flag every reading of Primary 102, so the cleaned read holds none of its readings.
    silent = PRIMARIES[1]["time_series_id"]
    write_cleaned_copy(
        env["nged"] / "power_time_series.delta", flag_where=pl.col("time_series_id") == silent
    )
    degradations.clear()
    metadata = _materialize(dagster_instance)
    assert metadata["n_primaries_without_readings"] == 1
    # Each Primary has the same number of input rows, so one silent Primary is half of them.
    assert metadata["day_lag_missing_fraction"] == pytest.approx(0.5)
    assert metadata["week_lag_missing_fraction"] == pytest.approx(0.5)
    without = [
        call for call in degradations if call["fingerprint"][1] == "primaries_without_readings"
    ]
    assert len(without) == 1
    assert f"[{silent}]" in str(without[0]["exc"])

    # Flag Primary 102's readings from more than 3 days before the origin: its day lag, at most 2
    # days back, is present, and its week lag is missing wherever the week lag reaches further.
    write_cleaned_copy(
        env["nged"] / "power_time_series.delta",
        flag_where=(pl.col("time_series_id") == silent)
        & (pl.col("time") < native_origin(_DAY) - timedelta(days=3)),
    )
    degradations.clear()
    metadata = _materialize(dagster_instance)
    assert metadata["n_primaries_without_readings"] == 0
    assert metadata["day_lag_missing_fraction"] == 0.0
    assert 0.0 < metadata["week_lag_missing_fraction"] < 0.5


def test_a_member_missing_from_the_later_leads_in_every_cell_is_reported(tmp_path: Path) -> None:
    bundle = load_bundle(write_bundle(tmp_path / "bundle"))
    whole = pl.concat(
        [_day_run().with_columns(ensemble_member=pl.lit(member)) for member in range(51)]
    )
    lead_144 = _DAY + timedelta(hours=144)
    faulty = whole.filter((pl.col("ensemble_member") != 7) | (pl.col("valid_time") < lead_144))
    n_late_leads = whole.filter(pl.col("valid_time") >= lead_144)["valid_time"].n_unique()
    faults = describe_run_faults(native=faulty, init_time=_DAY, bundle=bundle)
    assert faults == [
        (
            f"fewer than 51 members at some lead in H3 cell(s) {sorted(_CELLS)} (fewest 50, at up"
            f" to {n_late_leads} lead(s) in a cell)"
        )
    ]


def test_an_origin_exactly_at_the_refit_time_is_served(
    env: dict[str, Path], dagster_instance: DagsterInstance, degradations: list[dict[str, Any]]
) -> None:
    write_bundle(env["bundle"], manifest_overrides={"refit_time_utc": "2026-04-17T12:00:00+00:00"})
    _write_nwp(env["nwp"], days_back=list(range(14)))
    assert _materialize(dagster_instance)["n_rows"] == 2 * 671


def test_primaries_whose_readings_miss_the_lag_window_are_reported(
    env: dict[str, Path], dagster_instance: DagsterInstance, degradations: list[dict[str, Any]]
) -> None:
    origin = native_origin(_DAY)
    early, late = (primary["time_series_id"] for primary in PRIMARIES)
    # Primary 101's telemetry stops 8.5 days before the origin, and Primary 102 has readings only
    # in the last 23 hours. Both have readings in the 9-day read, and none in the lag window.
    write_cleaned_copy(
        env["nged"] / "power_time_series.delta",
        flag_where=(
            (pl.col("time_series_id") == early) & (pl.col("time") > origin - timedelta(days=8.5))
        )
        | ((pl.col("time_series_id") == late) & (pl.col("time") < origin - timedelta(hours=23))),
    )
    power = module._read_cleaned_power(
        settings=Settings(), bundle=load_bundle(env["bundle"]), nwp_init_time=_DAY
    )
    assert set(power["time_series_id"].to_list()) == {early, late}
    _write_nwp(env["nwp"], days_back=list(range(14)))
    assert _materialize(dagster_instance)["n_primaries_without_readings"] == 2
    without = [
        call for call in degradations if call["fingerprint"][1] == "primaries_without_readings"
    ]
    assert len(without) == 1
    assert f"[{early}, {late}]" in str(without[0]["exc"])


def test_a_report_that_raises_still_lets_the_forecast_write_and_check_in(
    env: dict[str, Path],
    dagster_instance: DagsterInstance,
    degradations: list[dict[str, Any]],
    checkins: list[bool],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "datetime", _Noon)
    reported: list[str] = []

    def broken_report(*, kind: str, message: str, settings: Settings) -> None:
        reported.append(kind)
        raise RuntimeError(kind)

    monkeypatch.setattr(module, "_report_degradation", broken_report)
    # Each of the six guarded reports has a degradation to send: a stale bundle, missing history
    # runs, an incomplete history run and an incomplete day's run (two members, not 51),
    # expected-weather rows no run covers, and a Primary without readings.
    write_bundle(env["bundle"], manifest_overrides={"refit_month": "2026-02"})
    write_cleaned_copy(
        env["nged"] / "power_time_series.delta",
        flag_where=pl.col("time_series_id") == PRIMARIES[1]["time_series_id"],
    )
    _write_nwp(env["nwp"], days_back=[0, 1])
    metadata = _materialize(dagster_instance)
    assert metadata["n_rows"] == 2 * 671
    assert checkins == [True]
    # A raising report neither silences the reports after it nor empties the metadata.
    assert metadata["missing_history_runs"].count(",") == HISTORY_DAYS - 2
    assert metadata["incomplete_history_runs"] == "2026-04-16"
    assert sorted(reported) == sorted(
        [
            "bundle_stale",
            "history_runs_missing",
            "history_run_incomplete",
            "day_run_incomplete",
            "expected_weather_uncovered",
            "primaries_without_readings",
        ]
    )
    # Each caught exception reaches Sentry with its stack trace, once per guarded report.
    assert len(degradations) == 6


def test_a_primary_with_readings_in_part_of_the_lag_window_is_not_reported(
    env: dict[str, Path], dagster_instance: DagsterInstance, degradations: list[dict[str, Any]]
) -> None:
    # Primary 102 has no reading in the last 3 days, so every day lag and some week lags are
    # missing, but the older 5 of the lag window's 7 days still have readings.
    partial = PRIMARIES[1]["time_series_id"]
    write_cleaned_copy(
        env["nged"] / "power_time_series.delta",
        flag_where=(pl.col("time_series_id") == partial)
        & (pl.col("time") > native_origin(_DAY) - timedelta(days=3)),
    )
    _write_nwp(env["nwp"], days_back=list(range(14)))
    metadata = _materialize(dagster_instance)
    assert metadata["day_lag_missing_fraction"] == pytest.approx(0.5)
    assert metadata["n_primaries_without_readings"] == 0
    assert "primaries_without_readings" not in [call["fingerprint"][1] for call in degradations]


def test_a_history_run_missing_a_lead_is_reported_once_and_named(
    env: dict[str, Path], dagster_instance: DagsterInstance, degradations: list[dict[str, Any]]
) -> None:
    records = [
        record
        for back in range(14)
        for record in _run_records(_DAY - timedelta(days=back))
        if not (back == 5 and record["valid_time"] == _DAY - timedelta(days=5, hours=-6))
    ]
    write_test_nwp(str(env["nwp"]), records)
    metadata = _materialize(dagster_instance)
    incomplete = [
        call for call in degradations if call["fingerprint"][1] == "history_run_incomplete"
    ]
    assert len(incomplete) == 1
    message = str(incomplete[0]["exc"])
    assert "2026-04-12: " in message
    assert "missing lead time(s) in hours" in message
    assert "2026-04-12" in metadata["incomplete_history_runs"]


def test_describe_run_faults_reports_a_null_temperature_at_one_lead(tmp_path: Path) -> None:
    bundle = load_bundle(write_bundle(tmp_path / "bundle"))
    whole = pl.concat(
        [_day_run().with_columns(ensemble_member=pl.lit(member)) for member in range(51)]
    )
    lead_6 = _DAY + timedelta(hours=6)
    faulty = whole.with_columns(
        temperature_2m=pl.when(pl.col("valid_time") == lead_6)
        .then(None)
        .otherwise(pl.col("temperature_2m"))
    )
    faults = describe_run_faults(native=faulty, init_time=_DAY, bundle=bundle)
    n_null = faulty.filter(pl.col("valid_time") == lead_6).height
    assert faults == [f"{n_null} null or non-finite temperature_2m value(s)"]


def test_describe_run_faults_reports_nan_and_infinite_values(tmp_path: Path) -> None:
    bundle = load_bundle(write_bundle(tmp_path / "bundle"))
    whole = pl.concat(
        [_day_run().with_columns(ensemble_member=pl.lit(member)) for member in range(51)]
    )
    lead_6 = _DAY + timedelta(hours=6)
    at_lead_6 = pl.col("valid_time") == lead_6
    faulty = whole.with_columns(
        temperature_2m=pl.when(at_lead_6).then(float("nan")).otherwise(pl.col("temperature_2m")),
        wind_u_10m=pl.when(at_lead_6).then(float("inf")).otherwise(pl.col("wind_u_10m")),
    )
    faults = describe_run_faults(native=faulty, init_time=_DAY, bundle=bundle)
    n_rows = faulty.filter(at_lead_6).height
    assert faults == [
        f"{n_rows} null or non-finite temperature_2m value(s)",
        f"{n_rows} null or non-finite wind_u_10m value(s)",
    ]


@pytest.mark.parametrize(
    ("error", "retried"),
    [
        (OSError("Generic S3 error: connection reset"), True),
        (DeltaError("Failed to read delta log object"), True),
        (TableNotFoundError("no log files"), True),
        (SchemaMismatchError("Cannot cast schema"), False),
        (ValueError("a bug of ours"), False),
    ],
    ids=["os", "delta", "table-not-found", "schema-mismatch", "value"],
)
def test_a_transient_read_error_requests_a_retry_and_warns_once(
    monkeypatch: pytest.MonkeyPatch, today: datetime, error: Exception, retried: bool
) -> None:
    warnings: list[BaseException] = []
    monkeypatch.setattr(module, "report_asset_retry", lambda **kw: warnings.append(kw["exc"]))

    def read() -> None:
        raise error

    for retry_number in (0, 1):
        with pytest.raises(RetryRequested if retried else type(error)):
            module._retry_transient_io(
                context=_fake_context(retry_number),
                nwp_init_time=today,
                what="read the nwp table",
                retried=module.TRANSIENT_READ_ERRORS,
                call=read,
            )
    assert warnings == ([error] if retried else [])


def test_a_transient_read_error_on_the_last_attempt_fails_the_run(today: datetime) -> None:
    def read() -> None:
        raise OSError("Generic S3 error: connection reset")

    with pytest.raises(OSError, match="connection reset"):
        module._retry_transient_io(
            context=_fake_context(MAX_RETRIES),
            nwp_init_time=today,
            what="read the nwp table",
            retried=module.TRANSIENT_READ_ERRORS,
            call=read,
        )


def test_a_transient_read_error_of_an_old_run_fails_at_once() -> None:
    def read() -> None:
        raise OSError("Generic S3 error: connection reset")

    with pytest.raises(OSError, match="connection reset"):
        module._retry_transient_io(
            context=_fake_context(0),
            nwp_init_time=_DAY,
            what="read the nwp table",
            retried=module.TRANSIENT_READ_ERRORS,
            call=read,
        )


@pytest.mark.parametrize(
    ("error", "retried"),
    [
        (OSError("Generic S3 error: connection reset"), True),
        (CommitFailedError("a concurrent transaction"), True),
        (DeltaError("Invalid data found: 1 rows failed validation check"), False),
        (SchemaMismatchError("Cannot cast schema"), False),
    ],
    ids=["os", "commit-failed", "invalid-data", "schema-mismatch"],
)
def test_only_a_transient_write_error_is_retried(
    today: datetime, error: Exception, retried: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(module, "report_asset_retry", lambda **kw: None)

    def write() -> None:
        raise error

    with pytest.raises(RetryRequested if retried else type(error)):
        module._retry_transient_io(
            context=_fake_context(0),
            nwp_init_time=today,
            what="write the forecast",
            retried=module.TRANSIENT_WRITE_ERRORS,
            call=write,
        )


@pytest.mark.parametrize(
    "flaky", ["_read_native_nwp", "_read_cleaned_power", "write_power_forecasts"]
)
def test_a_flaky_read_or_write_is_retried_and_the_forecast_written(
    env: dict[str, Path],
    dagster_instance: DagsterInstance,
    degradations: list[dict[str, Any]],
    checkins: list[bool],
    monkeypatch: pytest.MonkeyPatch,
    flaky: str,
) -> None:
    monkeypatch.setattr(module, "datetime", _Noon)
    monkeypatch.setattr(module, "RETRY_DELAY_SECONDS", 0)
    warnings: list[str] = []
    monkeypatch.setattr(
        module, "report_asset_retry", lambda **kw: warnings.append(kw["asset_name"])
    )
    real = getattr(module, flaky)
    calls: list[int] = []

    def once_failing(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        if len(calls) == 1:
            raise OSError("Generic S3 error: connection reset")
        return real(*args, **kwargs)

    monkeypatch.setattr(module, flaky, once_failing)
    _write_nwp(env["nwp"], days_back=list(range(14)))
    assert _materialize(dagster_instance)["n_rows"] == 2 * 671
    assert len(calls) == 2
    assert warnings == ["live_primary_substation_forecasts"]
    assert checkins == [True]


def test_the_nwp_read_takes_only_the_ens_rows(env: dict[str, Path]) -> None:
    _write_nwp(env["nwp"], days_back=[0, 1])
    native = module._read_native_nwp(
        settings=Settings(), bundle=load_bundle(env["bundle"]), nwp_init_time=_DAY
    )
    ens = pl.read_delta(str(env["nwp"])).filter(pl.col("nwp_model_id") == "ECMWF_ENS_0_25_degree")
    assert native.height == ens.height
    assert native["temperature_2m"].max() == ens["temperature_2m"].max()


def test_a_bundle_trained_on_cams_values_is_refused(
    env: dict[str, Path], dagster_instance: DagsterInstance
) -> None:
    write_bundle(env["bundle"], cams_columns_source="arm replay")
    _write_nwp(env["nwp"], days_back=list(range(14)))
    result = materialize(
        [live_primary_substation_forecasts],
        partition_key=_PARTITION,
        instance=dagster_instance,
        raise_on_error=False,
    )
    assert not result.success
    (failure,) = result.get_step_failure_events()
    assert "cams_columns_source" in str(failure.step_failure_data.error)
    assert not env["forecasts"].exists()


def test_contract_rows_write_the_weather_run_and_keep_the_days_origin(tmp_path: Path) -> None:
    bundle = load_bundle(write_bundle(tmp_path / "bundle"))
    valid = [_INIT + timedelta(minutes=30 * k) for k in (1, 2)]
    keys = pl.DataFrame(
        {"primary_index": [0, 0], "time_series_id": [101, 101], "valid_time": valid}
    ).cast({"time_series_id": pl.Int32, "valid_time": pl.Datetime("us", "UTC")})
    quantiles = _fractions(lambda k: 0.05 * k, rows=2)
    for weather_init_time in (None, _DAY - timedelta(days=3)):
        rows = contract_rows(
            keys=keys,
            quantiles=quantiles,
            bundle=bundle,
            nwp_init_time=_DAY,
            weather_init_time=weather_init_time,
        )
        assert rows["nwp_init_time"].to_list() == [weather_init_time] * 2
        assert (rows["power_fcst_init_time"] == _INIT).all()


# --- the rerun sensor -----------------------------------------------------------------------

_SENSOR = schedules.rerun_live_primary_substation_forecasts_on_the_day_run


@pytest.fixture
def noon(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make `_PARTITION` today's partition for the asset and the sensor."""
    monkeypatch.setattr(module, "datetime", _Noon)
    monkeypatch.setattr(schedules, "datetime", _Noon)


def _record_ecmwf_ens(instance: DagsterInstance, partition_key: str = _PARTITION) -> int:
    """Record an `ecmwf_ens` materialisation of the partition and return its storage id."""
    instance.report_runless_asset_event(
        AssetMaterialization(asset_key="ecmwf_ens", partition=partition_key)
    )
    return instance.fetch_materializations(AssetKey("ecmwf_ens"), limit=1).records[0].storage_id


def _evaluate(instance: DagsterInstance) -> RunRequest | SkipReason:
    result = _SENSOR(build_sensor_context(instance=instance))
    assert isinstance(result, RunRequest | SkipReason)
    return result


@pytest.mark.parametrize("days_back", [range(1, 14), [OLDEST_WEATHER_RUN_DAYS + 1]])
def test_the_sensor_reruns_a_forecast_written_without_the_day_run(
    env: dict[str, Path],
    dagster_instance: DagsterInstance,
    degradations: list[dict[str, Any]],
    checkins: list[bool],
    noon: None,
    days_back: Iterable[int],
) -> None:
    _write_nwp(env["nwp"], days_back=days_back)
    _materialize(dagster_instance)
    storage_id = _record_ecmwf_ens(dagster_instance)

    request = _evaluate(dagster_instance)
    assert isinstance(request, RunRequest)
    assert request.partition_key == _PARTITION
    assert request.run_key == f"rerun-{_PARTITION}-{storage_id}"
    # A second tick repeats the run key, which Dagster launches only once.
    again = _evaluate(dagster_instance)
    assert isinstance(again, RunRequest)
    assert again.run_key == request.run_key
    # A repaired download is a new materialisation, so it gets a new run key.
    repaired_id = _record_ecmwf_ens(dagster_instance)
    repaired = _evaluate(dagster_instance)
    assert isinstance(repaired, RunRequest)
    assert repaired.run_key == f"rerun-{_PARTITION}-{repaired_id}"
    assert repaired_id != storage_id


def test_the_sensor_skips_a_forecast_made_from_the_day_run(
    env: dict[str, Path],
    dagster_instance: DagsterInstance,
    degradations: list[dict[str, Any]],
    checkins: list[bool],
    noon: None,
) -> None:
    _write_nwp(env["nwp"], days_back=range(14))
    _materialize(dagster_instance)
    _record_ecmwf_ens(dagster_instance)
    assert isinstance(_evaluate(dagster_instance), SkipReason)


def test_the_sensor_skips_without_a_forecast_or_without_the_download(
    env: dict[str, Path],
    dagster_instance: DagsterInstance,
    degradations: list[dict[str, Any]],
    checkins: list[bool],
    noon: None,
) -> None:
    assert isinstance(_evaluate(dagster_instance), SkipReason)
    _write_nwp(env["nwp"], days_back=range(1, 14))
    _materialize(dagster_instance)
    assert isinstance(_evaluate(dagster_instance), SkipReason)


def test_the_sensor_looks_only_at_todays_partition(
    env: dict[str, Path],
    dagster_instance: DagsterInstance,
    degradations: list[dict[str, Any]],
    checkins: list[bool],
    noon: None,
) -> None:
    yesterday = (_DAY - timedelta(days=1)).date().isoformat()
    _write_nwp(env["nwp"], days_back=range(2, 15))
    # Yesterday's forecast, written without yesterday's run, and yesterday's download.
    _materialize(dagster_instance, partition_key=yesterday)
    _record_ecmwf_ens(dagster_instance, partition_key=yesterday)
    assert isinstance(_evaluate(dagster_instance), SkipReason)
    # Today's stale forecast, with the download recorded only for yesterday.
    _materialize(dagster_instance)
    assert isinstance(_evaluate(dagster_instance), SkipReason)


def test_the_sensor_is_registered() -> None:
    assert defs.get_repository_def().has_sensor_def(_SENSOR.name)
