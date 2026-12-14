"""Tests of the ``live_solar_forecasts`` asset, on a synthetic bundle and tiny tables.

The bundle has two farms with random weights (``_solar_farm_nn_v1_bundle_test_data``): time series
21 at 10 MW and time series 22 at 4 MW. The ``nwp`` table holds two members of each daily 00Z run
on the two farms' cells, at the ENS lead schedule out to 360 hours.
"""

from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final

import polars as pl
import pytest
from _nwp_test_data import nwp_records, write_test_nwp
from _solar_farm_nn_v1_bundle_test_data import FARMS, native_frame, run_records, write_solar_bundle
from contracts.power_schemas import POWER_FCST_QUANTILE_COLUMNS
from dagster import (
    AssetKey,
    AssetMaterialization,
    DagsterInstance,
    RunRequest,
    SkipReason,
    build_sensor_context,
    materialize,
)
from solar_forecaster import inputs
from solar_forecaster.bundle import load_bundle
from solar_forecaster.forecast import assemble, calibrate, weather_to_power_quantiles
from solar_forecaster.inputs import build_inputs

from nged_substation_forecast._sentry import (
    SOLAR_FORECAST_DEGRADED_FINGERPRINT,
    SOLAR_FORECAST_MONITOR_SLUG,
)
from nged_substation_forecast.definitions import defs
from nged_substation_forecast.defs import _live_forecast as live
from nged_substation_forecast.defs import schedules
from nged_substation_forecast.defs import solar_forecast_assets as module
from nged_substation_forecast.defs.solar_forecast_assets import (
    climatology_rows_beyond_the_trained_lead,
    climatology_rows_within_the_trained_lead,
    live_solar_forecasts,
)

pytestmark = pytest.mark.integration

_DAY: Final[datetime] = datetime(2026, 4, 17, tzinfo=UTC)
_PARTITION: Final[str] = "2026-04-17"
_INIT: Final[datetime] = _DAY + timedelta(hours=12)
_CELLS: Final[tuple[int, ...]] = tuple(farm["h3_cell"] for farm in FARMS)
_SENSOR = schedules.rerun_live_solar_forecasts_on_the_day_run


def _write_nwp(path: Path, *, days_back: Iterable[int], records: list[dict] | None = None) -> None:
    """Write the whole runs `days_back` days before `_DAY`, plus any extra `records`."""
    write_test_nwp(
        str(path),
        [
            record
            for back in days_back
            for record in run_records(_DAY - timedelta(days=back), cells=_CELLS)
        ]
        + (records or []),
    )


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """Point every setting the asset reads at temporary tables and a synthetic bundle."""
    paths = {
        "nwp": tmp_path / "NWP",
        "forecasts": tmp_path / "power_forecasts",
        "bundle": write_solar_bundle(tmp_path / "solar_bundle"),
    }
    monkeypatch.setenv("NWP_DATA_PATH", str(paths["nwp"]))
    monkeypatch.setenv("POWER_FORECASTS_DATA_PATH", str(paths["forecasts"]))
    monkeypatch.setenv("SOLAR_BUNDLE_PATH", str(paths["bundle"]))
    return paths


@pytest.fixture
def degradations(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Record every `report_asset_degradation` call the asset makes, and the shared helpers make."""
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(module, "report_asset_degradation", lambda **kw: calls.append(kw))
    monkeypatch.setattr(live, "report_asset_degradation", lambda **kw: calls.append(kw))
    return calls


def _kinds(degradations: list[dict[str, Any]]) -> list[str]:
    return [call["fingerprint"][1] for call in degradations]


def _message(degradations: list[dict[str, Any]], kind: str) -> str:
    (call,) = [call for call in degradations if call["fingerprint"][1] == kind]
    return str(call["exc"])


def _materialize(instance: DagsterInstance, partition_key: str = _PARTITION) -> dict[str, Any]:
    """Materialise the partition and return its output metadata, as plain values."""
    result = materialize([live_solar_forecasts], partition_key=partition_key, instance=instance)
    assert result.success
    (materialization,) = result.asset_materializations_for_node("live_solar_forecasts")
    return {key: value.value for key, value in materialization.metadata.items()}


def test_writes_671_rows_per_farm_from_the_day_run(
    env: dict[str, Path], dagster_instance: DagsterInstance, degradations: list[dict[str, Any]]
) -> None:
    _write_nwp(env["nwp"], days_back=range(14))
    metadata = _materialize(dagster_instance)

    rows = pl.read_delta(str(env["forecasts"]))
    assert rows.group_by("time_series_id").len().sort("time_series_id").rows() == [
        (21, 671),
        (22, 671),
    ]
    assert rows["valid_time"].min() == _INIT + timedelta(minutes=30)
    assert rows["valid_time"].max() == _INIT + timedelta(days=14, minutes=-30)
    assert (rows["power_fcst_init_time"] == _INIT).all()
    assert (rows["nwp_init_time"] == _DAY).all()
    assert rows["experiment_name"].unique().to_list() == ["solar_farm_forecaster"]
    assert rows["power_fcst_model_name"].unique().to_list() == ["solar_forecaster"]
    assert rows["power_fcst_model_version"].unique().to_list() == [2]
    assert rows["fold_id"].unique().to_list() == ["live"]
    # The quantiles are sorted, never negative, and never above the farm's cap.
    quantiles = rows.select(POWER_FCST_QUANTILE_COLUMNS).to_numpy()
    assert (quantiles >= 0).all()
    assert (quantiles[:, 1:] >= quantiles[:, :-1]).all()
    scale = rows["time_series_id"].replace_strict({21: 10.0, 22: 4.0}).to_numpy()
    assert (quantiles <= 1.025 * scale[:, None] + 1e-4).all()
    # Night is zero; some daylight half-hour has power.
    assert (quantiles.max(axis=1) == 0).any()
    assert (quantiles.max(axis=1) > 0).any()
    assert metadata["nwp_init_time"] == str(_DAY)
    assert metadata["n_time_series"] == 2
    # The day's run covers every half-hour, whose leads run to the trained lead of 347.5 hours.
    assert metadata["n_climatology_rows"] == 0
    assert metadata["n_daylight_rows"] > 0
    # Two members per cell makes the day's run incomplete, and nothing else is wrong.
    assert _kinds(degradations) == ["day_run_incomplete"]


def test_every_report_carries_the_solar_asset_and_fingerprint(
    env: dict[str, Path], dagster_instance: DagsterInstance, degradations: list[dict[str, Any]]
) -> None:
    _write_nwp(env["nwp"], days_back=range(2, 14))
    _materialize(dagster_instance)
    assert set(_kinds(degradations)) == {"day_run_missing", "day_run_incomplete"}
    for call in degradations:
        assert call["asset_name"] == "live_solar_forecasts"
        assert call["fingerprint"][0] == SOLAR_FORECAST_DEGRADED_FINGERPRINT


@pytest.mark.parametrize("k", [2, module.OLDEST_WEATHER_RUN_DAYS])
def test_the_freshest_usable_older_run_is_used_and_reported(
    env: dict[str, Path],
    dagster_instance: DagsterInstance,
    degradations: list[dict[str, Any]],
    k: int,
) -> None:
    _write_nwp(env["nwp"], days_back=range(k, 15))
    metadata = _materialize(dagster_instance)

    run = _DAY - timedelta(days=k)
    rows = pl.read_delta(str(env["forecasts"]))
    assert (rows["nwp_init_time"] == run).all()
    assert metadata["nwp_init_time"] == str(run)
    message = _message(degradations, "day_run_missing")
    assert f"from the {run.date().isoformat()} 00Z ENS run, {k} missed runs old" in message
    assert f"The {metadata['n_climatology_rows']} daylight half-hours" in message
    # An older run reaches less of the forecast, so more daylight half-hours take climatology.
    assert metadata["n_climatology_rows"] > 0


def test_with_no_usable_run_the_forecast_is_written_from_climatology(
    env: dict[str, Path], dagster_instance: DagsterInstance, degradations: list[dict[str, Any]]
) -> None:
    # The day's run stops at 06:00 UTC, before its 09:00 UTC native origin, so it is unusable; the
    # run 14 days back is outside the read.
    short_day_run = [
        record
        for cell in _CELLS
        for record in nwp_records(cell, _DAY, (0, 1), valid_times=[_DAY, _DAY + timedelta(hours=6)])
    ]
    _write_nwp(env["nwp"], days_back=[module.OLDEST_WEATHER_RUN_DAYS + 1], records=short_day_run)
    metadata = _materialize(dagster_instance)

    rows = pl.read_delta(str(env["forecasts"]))
    assert rows.height == 2 * 671
    assert rows["nwp_init_time"].is_null().all()
    assert metadata["nwp_init_time"] == "none"
    assert metadata["n_climatology_rows"] == metadata["n_daylight_rows"] > 0
    assert "from the climatology table alone" in _message(degradations, "day_run_missing")
    assert "day_run_incomplete" not in _kinds(degradations)


@pytest.mark.parametrize(("partition_key", "served"), [("2026-03-31", False), ("2026-04-01", True)])
def test_a_partition_whose_origin_is_before_the_refit_time_is_refused(
    env: dict[str, Path],
    dagster_instance: DagsterInstance,
    degradations: list[dict[str, Any]],
    partition_key: str,
    served: bool,
) -> None:
    day = datetime.fromisoformat(partition_key).replace(tzinfo=UTC)
    write_test_nwp(str(env["nwp"]), run_records(day, cells=_CELLS))
    result = materialize(
        [live_solar_forecasts],
        partition_key=partition_key,
        instance=dagster_instance,
        raise_on_error=False,
    )
    assert result.success is served


def test_a_bundle_past_its_refit_month_is_reported(
    env: dict[str, Path], dagster_instance: DagsterInstance, degradations: list[dict[str, Any]]
) -> None:
    write_test_nwp(str(env["nwp"]), run_records(datetime(2026, 6, 1, tzinfo=UTC), cells=_CELLS))
    _materialize(dagster_instance, partition_key="2026-06-01")
    assert "2026-04 bundle, 2 month(s) after" in _message(degradations, "bundle_stale")


def test_a_nan_input_within_the_trained_lead_is_counted_per_farm(tmp_path: Path) -> None:
    bundle = load_bundle(write_solar_bundle(tmp_path / "solar_bundle"))
    noon = _DAY + timedelta(days=2, hours=12)
    native = native_frame(run_records(_DAY, cells=_CELLS)).with_columns(
        temperature_2m=pl.when(
            (pl.col("h3_index") == _CELLS[0]) & (pl.col("valid_time") == noon)
        ).then(float("nan")).otherwise(pl.col("temperature_2m"))
    )  # fmt: skip
    matrix = build_inputs(native=native, bundle=bundle, weather_init_time=_DAY, nwp_init_time=_DAY)
    weather_to_power = weather_to_power_quantiles(bundle=bundle, matrix=matrix)
    calibrated = calibrate(bundle=bundle, matrix=matrix, weather_to_power=weather_to_power.mean)
    assembled = assemble(bundle=bundle, matrix=matrix, quantiles=calibrated.mean)

    unexplained = climatology_rows_within_the_trained_lead(
        matrix=matrix, assembled=assembled, bundle=bundle
    )
    assert unexplained["time_series_id"].to_list() == [21]
    assert unexplained["n"].item() > 0
    # The day's run reaches every half-hour, so none of those rows is blamed on the run's age.
    beyond = climatology_rows_beyond_the_trained_lead(
        matrix=matrix, assembled=assembled, bundle=bundle
    )
    assert beyond == 0
    assert int(assembled["from_climatology"].sum()) == unexplained["n"].item()


def test_the_forecast_origin_hour_has_one_value() -> None:
    assert inputs.FORECAST_INIT_HOUR_UTC == live.FORECAST_INIT_HOUR_UTC


class _Noon(datetime):
    """`datetime` whose `now` is 13:00 UTC on `_DAY`, so `_PARTITION` is today's partition."""

    @classmethod
    def now(cls, tz: Any = None) -> _Noon:
        return cls(2026, 4, 17, 13, tzinfo=UTC)


@pytest.fixture
def checkins(monkeypatch: pytest.MonkeyPatch, env: dict[str, Path]) -> list[str]:
    """Record the monitor slug of each check-in."""
    calls: list[str] = []
    monkeypatch.setattr(
        live,
        "send_forecast_checkin",
        lambda settings, monitor_slug: calls.append(monitor_slug),
    )
    return calls


@pytest.fixture
def noon(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make `_PARTITION` today's partition for the asset and the sensor."""
    monkeypatch.setattr(live, "datetime", _Noon)
    monkeypatch.setattr(schedules, "datetime", _Noon)


def test_todays_partition_checks_in_to_the_solar_monitor(
    env: dict[str, Path],
    dagster_instance: DagsterInstance,
    degradations: list[dict[str, Any]],
    checkins: list[str],
    noon: None,
) -> None:
    _write_nwp(env["nwp"], days_back=range(14))
    _materialize(dagster_instance)
    assert checkins == [SOLAR_FORECAST_MONITOR_SLUG]


def _record_ecmwf_ens(instance: DagsterInstance) -> int:
    """Record an `ecmwf_ens` materialisation of `_PARTITION` and return its storage id."""
    instance.report_runless_asset_event(
        AssetMaterialization(asset_key="ecmwf_ens", partition=_PARTITION)
    )
    return instance.fetch_materializations(AssetKey("ecmwf_ens"), limit=1).records[0].storage_id


def _evaluate(instance: DagsterInstance) -> RunRequest | SkipReason:
    result = _SENSOR(build_sensor_context(instance=instance))
    assert isinstance(result, RunRequest | SkipReason)
    return result


def test_the_sensor_reruns_a_forecast_written_without_the_day_run(
    env: dict[str, Path],
    dagster_instance: DagsterInstance,
    degradations: list[dict[str, Any]],
    checkins: list[str],
    noon: None,
) -> None:
    assert isinstance(_evaluate(dagster_instance), SkipReason)
    _write_nwp(env["nwp"], days_back=range(1, 14))
    _materialize(dagster_instance)
    assert isinstance(_evaluate(dagster_instance), SkipReason)
    storage_id = _record_ecmwf_ens(dagster_instance)

    request = _evaluate(dagster_instance)
    assert isinstance(request, RunRequest)
    assert request.partition_key == _PARTITION
    assert request.run_key == f"rerun-{_PARTITION}-{storage_id}"


def test_the_sensor_skips_a_forecast_made_from_the_day_run(
    env: dict[str, Path],
    dagster_instance: DagsterInstance,
    degradations: list[dict[str, Any]],
    checkins: list[str],
    noon: None,
) -> None:
    _write_nwp(env["nwp"], days_back=range(14))
    _materialize(dagster_instance)
    _record_ecmwf_ens(dagster_instance)
    assert isinstance(_evaluate(dagster_instance), SkipReason)


def test_the_solar_schedule_and_sensor_are_registered() -> None:
    repository = defs.get_repository_def()
    assert repository.has_sensor_def(_SENSOR.name)
    assert repository.has_schedule_def(schedules.live_solar_forecasts_schedule.name)
    assert _SENSOR.default_status.value == "STOPPED"
