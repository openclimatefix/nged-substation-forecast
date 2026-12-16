"""Tests of the ``live_wind_forecasts`` asset, on a synthetic bundle and tiny tables.

The bundle has three farms with random weights (``_wind_farm_nn_v2_bundle_test_data``): time series
31 at 10 MW, 32 at 4 MW, and 33 at 20 MW. The ``nwp`` table holds whole 00Z runs of all 51 members
on the three farms' cells, at the ENS lead schedule out to 360 hours.
"""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final

import polars as pl
import pytest
from _nwp_test_data import nwp_records, write_test_nwp
from _wind_farm_nn_v2_bundle_test_data import CELLS, wind_run_records, write_wind_bundle
from contracts.power_schemas import POWER_FCST_QUANTILE_COLUMNS
from dagster import (
    AssetMaterialization,
    DagsterInstance,
    RunRequest,
    build_sensor_context,
    materialize,
)
from wind_forecaster.inputs import FORECAST_HALF_HOURS
from wind_forecaster.serving import DAY_RUN_INCOMPLETE_SENTENCE, DAY_RUN_MISSING_SENTENCE

from nged_substation_forecast.defs import _live_forecast as live
from nged_substation_forecast.defs import schedules
from nged_substation_forecast.defs.live_forecast_assets import LIVE_FORECAST_ASSETS

pytestmark = pytest.mark.integration

_DAY: Final[datetime] = datetime(2026, 4, 17, tzinfo=UTC)
_PARTITION: Final[str] = "2026-04-17"
_INIT: Final[datetime] = _DAY + timedelta(hours=12)
_ASSET_NAME: Final[str] = "live_wind_forecasts"
_CAPACITY_MW: Final[dict[int, float]] = {31: 10.0, 32: 4.0, 33: 20.0}
(live_wind_forecasts,) = (
    asset for asset in LIVE_FORECAST_ASSETS if asset.key.path == [_ASSET_NAME]
)


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """Point every setting the asset reads at temporary tables and a synthetic bundle."""
    paths = {
        "nwp": tmp_path / "NWP",
        "forecasts": tmp_path / "power_forecasts",
        "bundle": write_wind_bundle(tmp_path / "bundles" / "wind_farm"),
    }
    monkeypatch.setenv("NWP_DATA_PATH", str(paths["nwp"]))
    monkeypatch.setenv("POWER_FORECASTS_DATA_PATH", str(paths["forecasts"]))
    monkeypatch.setenv("BUNDLES_PATH", str(tmp_path / "bundles"))
    return paths


@pytest.fixture
def degradations(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Record every `report_asset_degradation` call the asset makes."""
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(live, "report_asset_degradation", lambda **kw: calls.append(kw))
    return calls


@pytest.fixture
def checkins(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record the monitor slug of each check-in, which only today's partition sends."""
    calls: list[str] = []
    monkeypatch.setattr(
        live, "send_forecast_checkin", lambda settings, monitor_slug: calls.append(monitor_slug)
    )
    return calls


def _kinds(degradations: list[dict[str, Any]]) -> list[str]:
    return [call["fingerprint"][1] for call in degradations]


def _message(degradations: list[dict[str, Any]], kind: str) -> str:
    (call,) = [call for call in degradations if call["fingerprint"][1] == kind]
    return str(call["exc"])


def _materialize(instance: DagsterInstance, partition_key: str = _PARTITION) -> dict[str, Any]:
    """Materialise the partition and return its output metadata, as plain values."""
    result = materialize([live_wind_forecasts], partition_key=partition_key, instance=instance)
    assert result.success
    (materialization,) = result.asset_materializations_for_node(_ASSET_NAME)
    return {key: value.value for key, value in materialization.metadata.items()}


def _assert_valid_quantiles(rows: pl.DataFrame) -> None:
    """The quantiles are sorted, never negative, and never above the farm's cap."""
    quantiles = rows.select(POWER_FCST_QUANTILE_COLUMNS).to_numpy()
    assert (quantiles >= 0).all()
    assert (quantiles[:, 1:] >= quantiles[:, :-1]).all()
    scale = rows["time_series_id"].replace_strict(_CAPACITY_MW).to_numpy()
    assert (quantiles <= 1.025 * scale[:, None] + 1e-4).all()


def test_the_whole_day_run_writes_671_unmasked_rows_per_farm(
    env: dict[str, Path], dagster_instance: DagsterInstance, degradations: list[dict[str, Any]]
) -> None:
    write_test_nwp(str(env["nwp"]), wind_run_records(_DAY))
    metadata = _materialize(dagster_instance)

    rows = pl.read_delta(str(env["forecasts"]))
    assert rows.group_by("time_series_id").len().sort("time_series_id").rows() == [
        (31, FORECAST_HALF_HOURS),
        (32, FORECAST_HALF_HOURS),
        (33, FORECAST_HALF_HOURS),
    ]
    assert rows["valid_time"].min() == _INIT + timedelta(minutes=30)
    assert rows["valid_time"].max() == _INIT + timedelta(days=14, minutes=-30)
    assert (rows["power_fcst_init_time"] == _INIT).all()
    assert (rows["nwp_init_time"] == _DAY).all()
    assert rows["experiment_name"].unique().to_list() == ["wind_farm_forecaster"]
    assert rows["power_fcst_model_name"].unique().to_list() == ["wind_forecaster"]
    assert rows["power_fcst_model_version"].unique().to_list() == [0]
    assert rows["fold_id"].unique().to_list() == ["live"]
    _assert_valid_quantiles(rows)
    assert metadata["nwp_init_time"] == str(_DAY)
    assert metadata["n_time_series"] == 3
    assert metadata["n_masked_rows"] == 0
    assert degradations == []


@pytest.mark.parametrize("k", [1, 3])
def test_a_run_k_days_old_masks_the_last_k_days_and_is_reported(
    env: dict[str, Path],
    dagster_instance: DagsterInstance,
    degradations: list[dict[str, Any]],
    k: int,
) -> None:
    run = _DAY - timedelta(days=k)
    write_test_nwp(str(env["nwp"]), wind_run_records(run))
    metadata = _materialize(dagster_instance)

    rows = pl.read_delta(str(env["forecasts"]))
    assert rows.height == 3 * FORECAST_HALF_HOURS
    assert (rows["nwp_init_time"] == run).all()
    _assert_valid_quantiles(rows)
    # A row more than 347.5 hours after the run is masked: 48 half-hours per farm per day of age.
    assert metadata["n_masked_rows"] == 3 * 48 * k
    assert _kinds(degradations) == ["day_run_missing"]
    message = _message(degradations, "day_run_missing")
    age = "1 missed run old" if k == 1 else f"{k} missed runs old"
    assert f"from the {run.date().isoformat()} 00Z ENS run, {age}" in message
    assert message.endswith(DAY_RUN_MISSING_SENTENCE)


def test_with_no_usable_run_every_row_is_masked(
    env: dict[str, Path], dagster_instance: DagsterInstance, degradations: list[dict[str, Any]]
) -> None:
    # The day's run stops at 06:00 UTC, before its 09:00 UTC native origin, so it is unusable.
    short_day_run = [
        record
        for cell in CELLS
        for record in nwp_records(cell, _DAY, (0, 1), valid_times=[_DAY, _DAY + timedelta(hours=6)])
    ]
    write_test_nwp(str(env["nwp"]), short_day_run)
    metadata = _materialize(dagster_instance)

    rows = pl.read_delta(str(env["forecasts"]))
    assert rows.height == 3 * FORECAST_HALF_HOURS
    assert rows["nwp_init_time"].is_null().all()
    _assert_valid_quantiles(rows)
    assert metadata["nwp_init_time"] == "none"
    assert metadata["n_masked_rows"] == 3 * FORECAST_HALF_HOURS
    assert _message(degradations, "day_run_missing").endswith(
        "without an ENS run: no usable run in the runs read, from 2026-04-04 to 2026-04-17. "
        + DAY_RUN_MISSING_SENTENCE
    )
    assert "day_run_incomplete" not in _kinds(degradations)


def test_a_missing_member_masks_every_row_and_stamps_no_run(
    env: dict[str, Path], dagster_instance: DagsterInstance, degradations: list[dict[str, Any]]
) -> None:
    write_test_nwp(str(env["nwp"]), wind_run_records(_DAY, members=tuple(range(50))))
    metadata = _materialize(dagster_instance)

    rows = pl.read_delta(str(env["forecasts"]))
    assert rows["nwp_init_time"].is_null().all()
    assert metadata["nwp_init_time"] == "none"
    assert metadata["n_masked_rows"] == 3 * FORECAST_HALF_HOURS
    assert _kinds(degradations) == ["day_run_incomplete"]
    message = _message(degradations, "day_run_incomplete")
    assert message.endswith(DAY_RUN_INCOMPLETE_SENTENCE)


def _without_one_member_at_3_hours(records: list[dict]) -> list[dict]:
    """Drop member 0's row at the run's 3-hour step in the first farm's cell."""
    return [
        record
        for record in records
        if not (
            record["valid_time"] - record["init_time"] == timedelta(hours=3)
            and record["h3_index"] == CELLS[0]
            and record["ensemble_member"] == 0
        )
    ]


def test_one_member_missing_at_the_3_hour_step_stamps_no_run_and_the_sensor_reruns(
    env: dict[str, Path],
    dagster_instance: DagsterInstance,
    degradations: list[dict[str, Any]],
    checkins: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(live, "datetime", _Noon)
    monkeypatch.setattr(schedules, "datetime", _Noon)
    write_test_nwp(str(env["nwp"]), _without_one_member_at_3_hours(wind_run_records(_DAY)))
    metadata = _materialize(dagster_instance)

    rows = pl.read_delta(str(env["forecasts"]))
    assert rows.height == 3 * FORECAST_HALF_HOURS
    assert rows["nwp_init_time"].is_null().all()
    _assert_valid_quantiles(rows)
    assert metadata["nwp_init_time"] == "none"
    assert metadata["n_masked_rows"] == 3 * FORECAST_HALF_HOURS
    assert _kinds(degradations) == ["day_run_incomplete"]

    dagster_instance.report_runless_asset_event(
        AssetMaterialization(asset_key="ecmwf_ens", partition=_PARTITION)
    )
    wiring = schedules.LIVE_FORECAST_WIRING[_ASSET_NAME]
    assert wiring.rerun_sensor is not None
    request = wiring.rerun_sensor(build_sensor_context(instance=dagster_instance))
    assert isinstance(request, RunRequest)
    assert request.partition_key == _PARTITION


@pytest.mark.parametrize(("partition_key", "served"), [("2026-03-31", False), ("2026-04-01", True)])
def test_a_partition_whose_origin_is_before_the_refit_time_is_refused(
    env: dict[str, Path],
    dagster_instance: DagsterInstance,
    degradations: list[dict[str, Any]],
    partition_key: str,
    served: bool,
) -> None:
    day = datetime.fromisoformat(partition_key).replace(tzinfo=UTC)
    write_test_nwp(str(env["nwp"]), wind_run_records(day))
    result = materialize(
        [live_wind_forecasts],
        partition_key=partition_key,
        instance=dagster_instance,
        raise_on_error=False,
    )
    assert result.success is served


class _Noon(datetime):
    """`datetime` whose `now` is 13:00 UTC on `_DAY`, so `_PARTITION` is today's partition."""

    @classmethod
    def now(cls, tz: Any = None) -> _Noon:
        return cls(2026, 4, 17, 13, tzinfo=UTC)


def test_todays_partition_checks_in_to_the_wind_monitor(
    env: dict[str, Path],
    dagster_instance: DagsterInstance,
    degradations: list[dict[str, Any]],
    checkins: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(live, "datetime", _Noon)
    write_test_nwp(str(env["nwp"]), wind_run_records(_DAY))
    _materialize(dagster_instance)
    assert checkins == ["live-wind-forecasts"]
