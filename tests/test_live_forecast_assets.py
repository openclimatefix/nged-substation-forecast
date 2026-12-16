"""Tests of the generic live forecast asset, driven by a stub forecaster.

The stub satisfies `ServedForecaster` and does nothing else, so each test sees the asset's own
behaviour: the order of its steps, and that no check, metadata callable, or missing input can stop
a forecast from being written.
"""

from collections.abc import Callable
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import patito as pt
import polars as pl
import pytest
from contracts.power_schemas import POWER_FCST_QUANTILE_COLUMNS
from forecaster_common.bundle import BundleRelease
from forecaster_common.served import (
    Checks,
    Metadata,
    PreparedForecast,
    ServedForecast,
    ServedSites,
    WeatherNeeds,
)

from nged_substation_forecast.defs import live_forecast_assets as module
from nged_substation_forecast.defs.forecasters import LiveForecaster

_PARTITION = "2026-06-01"
_DAY = datetime(2026, 6, 1, tzinfo=UTC)
_RELEASE = BundleRelease(
    model_release=3,
    research_commit="abc",
    refit_month="2026-01",
    refit_time_utc=datetime(2026, 2, 1, tzinfo=UTC),
)
_NEEDS = WeatherNeeds(
    columns=("temperature_2m",),
    cells=frozenset({1}),
    oldest_run_days=3,
    day_run_missing_sentence="The missing-run sentence.",
    day_run_incomplete_sentence="The incomplete-run sentence.",
)


def _sites() -> pt.DataFrame[ServedSites]:
    return ServedSites.validate(
        pl.DataFrame(
            {
                "time_series_id": pl.Series([1], dtype=pl.Int32),
                "capacity_mw": [10.0],
                "unit": ["MW"],
                "max_fraction_of_capacity": pl.Series([None], dtype=pl.Float64),
            }
        )
    )


def _quantiles() -> pl.DataFrame:
    times = [_DAY.replace(hour=12), _DAY.replace(hour=13)]
    return pl.DataFrame(
        {
            "time_series_id": pl.Series([1, 1], dtype=pl.Int32),
            "valid_time": pl.Series(times, dtype=pl.Datetime("us", "UTC")),
            **{
                column: pl.Series([float(position)] * 2, dtype=pl.Float64)
                for position, column in enumerate(POWER_FCST_QUANTILE_COLUMNS)
            },
        }
    )


def _native(*, init_time: datetime = _DAY) -> pl.DataFrame:
    return pl.DataFrame({"init_time": [init_time], "valid_time": [init_time]})


class _Stub:
    """A forecaster whose `prepare` and `run` the test supplies."""

    def __init__(
        self,
        *,
        weather: WeatherNeeds | None = _NEEDS,
        checks: Checks | None = None,
        metadata: Metadata | None = None,
        served_checks: Checks | None = None,
        run_error: Exception | None = None,
        prepare_error: Exception | None = None,
        returned_init_time: datetime | None = None,
    ) -> None:
        self._weather = weather
        self.checks = checks or {}
        self.metadata = metadata or {}
        self.served_checks = served_checks or {}
        self.run_error = run_error
        self.prepare_error = prepare_error
        self.returned_init_time = returned_init_time
        self.prepared_with: dict[str, Any] = {}

    @property
    def release(self) -> BundleRelease:
        return _RELEASE

    @property
    def weather(self) -> WeatherNeeds | None:
        return self._weather

    @property
    def sites(self) -> pt.DataFrame[ServedSites]:
        return _sites()

    def power_window(self, nwp_init_time: datetime) -> None:
        return None

    def prepare(self, **kwargs: Any) -> PreparedForecast:
        self.prepared_with = kwargs
        if self.prepare_error is not None:
            raise self.prepare_error

        def run() -> ServedForecast:
            if self.run_error is not None:
                raise self.run_error
            return ServedForecast(
                quantiles_mw=_quantiles(), checks=self.served_checks, metadata={"from_run": 1}
            )

        return PreparedForecast(
            checks=self.checks,
            metadata=self.metadata,
            weather_init_time=self.returned_init_time or kwargs["weather_init_time"],
            run=run,
        )


class _Harness:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.degradations: list[dict[str, Any]] = []
        self.written: list[dict[str, Any]] = []
        self.nwp_reads = 0
        self.native = _native()
        monkeypatch.setattr(
            module, "Settings", lambda: SimpleNamespace(sentry_environment="test", bundles_path="")
        )
        monkeypatch.setattr(module, "read_native_nwp", self._read_native)
        monkeypatch.setattr(module, "report_degradation", lambda **kw: self.degradations.append(kw))
        monkeypatch.setattr(module, "write_forecast", lambda **kw: self.written.append(kw))
        self._real_delivery_rows = module.delivery_rows
        monkeypatch.setattr(module, "delivery_rows", self._delivery_rows)
        self.delivery_calls: list[dict[str, Any]] = []

    def _read_native(self, **_: Any) -> pl.DataFrame:
        self.nwp_reads += 1
        return self.native

    def _delivery_rows(self, **kwargs: Any) -> Any:
        self.delivery_calls.append(kwargs)
        return self._real_delivery_rows(**kwargs)

    def kinds(self) -> list[str]:
        return [call["kind"] for call in self.degradations]

    def run(self, stub: _Stub) -> Any:
        entry = LiveForecaster(
            name="stub",
            asset_name="live_stub_forecasts",
            experiment_name="stub_experiment",
            model_name="stub_model",
            load_served=lambda _path: stub,
            deps=("ecmwf_ens",),
            description="A stub.",
        )
        self.context = MagicMock()
        self.context.partition_key = _PARTITION
        self.context.retry_number = 0
        return module.forecast_partition(context=self.context, entry=entry)


@pytest.fixture
def harness(monkeypatch: pytest.MonkeyPatch) -> _Harness:
    return _Harness(monkeypatch)


def _raise(message: str) -> Callable[[], str | None]:
    def check() -> str | None:
        raise RuntimeError(message)

    return check


def test_a_raising_check_is_caught_and_the_forecast_is_still_written(harness: _Harness) -> None:
    stub = _Stub(checks={"broken": _raise("bug"), "fine": lambda: "something degraded"})
    harness.run(stub)
    assert len(harness.written) == 1
    assert harness.kinds().count("fine") == 1
    assert "broken" not in harness.kinds()


def test_a_run_that_raises_leaves_the_input_check_events(harness: _Harness) -> None:
    stub = _Stub(checks={"input": lambda: "input degraded"}, run_error=ValueError("boom"))
    with pytest.raises(ValueError, match="boom"):
        harness.run(stub)
    assert "input" in harness.kinds()
    assert harness.written == []


def test_a_prepare_that_raises_leaves_the_weather_check_events(harness: _Harness) -> None:
    harness.native = _native().clear()
    stub = _Stub(prepare_error=ValueError("boom"))
    with pytest.raises(ValueError, match="boom"):
        harness.run(stub)
    assert "day_run_missing" in harness.kinds()


def test_a_forecaster_without_weather_runs_without_reading_the_nwp_table(
    harness: _Harness,
) -> None:
    stub = _Stub(weather=None)
    result = harness.run(stub)
    assert harness.nwp_reads == 0
    assert stub.prepared_with["weather"] is None
    assert stub.prepared_with["weather_init_time"] is None
    assert result.metadata["nwp_init_time"] == "none"
    assert len(harness.written) == 1


def test_a_raising_metadata_callable_leaves_out_only_its_key(harness: _Harness) -> None:
    def broken() -> int:
        raise RuntimeError("bug")

    stub = _Stub(metadata={"broken": broken, "fine": lambda: 7, "plain": "text"})
    result = harness.run(stub)
    assert "broken" not in result.metadata
    assert result.metadata["fine"] == 7
    assert result.metadata["plain"] == "text"
    assert result.metadata["from_run"] == 1
    assert len(harness.written) == 1


def test_the_run_the_forecaster_returns_is_the_run_that_is_delivered_and_reported(
    harness: _Harness,
) -> None:
    earlier = datetime(2026, 5, 31, tzinfo=UTC)
    stub = _Stub(returned_init_time=earlier)
    result = harness.run(stub)
    assert harness.delivery_calls[0]["weather_init_time"] == earlier
    assert result.metadata["nwp_init_time"] == str(earlier)


def test_the_asset_names_each_degradation_with_its_asset_and_kind(harness: _Harness) -> None:
    harness.run(_Stub(checks={"input": lambda: "input degraded"}))
    (call,) = [call for call in harness.degradations if call["kind"] == "input"]
    assert call["message"] == "live_stub_forecasts input degraded"
    harness.context.log.warning.assert_any_call("live_stub_forecasts input degraded")


def test_a_check_on_the_forecasters_output_runs_after_run_and_is_reported(
    harness: _Harness,
) -> None:
    harness.run(_Stub(served_checks={"output": lambda: "output degraded"}))
    (call,) = [call for call in harness.degradations if call["kind"] == "output"]
    assert call["message"] == "live_stub_forecasts output degraded"
    assert len(harness.written) == 1
