"""Tests for the temporary ``power_sign_repair_matches_expected_readings`` asset check.

The pure ``_differing_readings`` cases need neither Dagster nor Delta. The end-to-end cases drive
the real ``@asset_check`` against a temp raw power Delta table, so the Settings plumbing, the Delta
scan, and the ``AssetCheckResult`` mapping are exercised together. The S3 read is tested in
``tests/test_s3_data_paths.py``, beside the moto server it needs.
"""

from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest
from contracts.common import UTC_DATETIME_DTYPE
from contracts.settings import Settings
from dagster import (
    AssetCheckResult,
    AssetCheckSeverity,
    DagsterExecutionInterruptedError,
    DagsterInstance,
    build_asset_check_context,
)

from nged_substation_forecast.defs import sign_repair_check

_EXPECTED = sign_repair_check._SERIES_28_EXPECTED_POWER_MW
_TIMES = sorted(_EXPECTED)


class _FakePanic(BaseException):
    """Stands in for pyo3's ``PanicException``, which also derives from ``BaseException``."""


def _panic_inside_the_check(**_kwargs: object) -> list[str]:
    """Stand in for ``_differing_readings`` to simulate a Rust panic inside the check."""
    raise _FakePanic("simulated rust panic inside the check")


def _never_called(check_name: str, exc: BaseException) -> None:
    """Stand in for ``report_check_degradation`` on a path that must not report to Sentry."""
    raise AssertionError(
        f"report_check_degradation({check_name!r}, {exc!r}) should not have been called"
    )


def _negated(times: list[datetime]) -> dict[datetime, float]:
    """The expected readings, with the readings at ``times`` negated."""
    return {time: -power if time in times else power for time, power in _EXPECTED.items()}


def _differing(stored: dict[datetime, float]) -> list[str]:
    return sign_repair_check._differing_readings(stored=stored, expected=_EXPECTED, tolerance=0.01)


def test_matching_readings_differ_nowhere() -> None:
    assert _differing(dict(_EXPECTED)) == []


def test_the_unrepaired_sign_names_the_four_readings_before_the_sign_change() -> None:
    assert _differing(_negated(_TIMES[:4])) == [
        "06:30 stored -73.191 MW, expected +73.191 MW",
        "07:00 stored -77.437 MW, expected +77.437 MW",
        "07:30 stored -83.715 MW, expected +83.715 MW",
        "08:00 stored -91.483 MW, expected +91.483 MW",
    ]


def test_a_wrong_sign_from_the_sign_change_onwards_is_caught_too() -> None:
    """The check compares every reading in its window, not only those the repair negates."""
    assert [phrase[:5] for phrase in _differing(_negated(_TIMES[4:]))] == [
        "08:30",
        "09:00",
        "09:30",
        "10:00",
    ]


def test_the_readings_from_the_sign_change_onwards_are_pinned() -> None:
    """Pins the 08:30, 09:30 and 10:00 values, which no other test states as a literal.

    The other tests build their data from the table itself, so a mistyped value there would pass.
    """
    by_clock_time = {f"{time:%H:%M}": power for time, power in _EXPECTED.items()}

    assert [by_clock_time[clock] for clock in ("08:30", "09:30", "10:00")] == [
        89.436,
        72.371,
        64.205,
    ]


def test_a_missing_reading_differs() -> None:
    stored = dict(_EXPECTED)
    del stored[_TIMES[5]]

    assert _differing(stored) == ["09:00 missing, expected +84.788 MW"]


def test_a_reading_outside_the_tolerance_differs() -> None:
    stored = dict(_EXPECTED)
    stored[_TIMES[3]] += 0.02

    assert _differing(stored) == ["08:00 stored +91.503 MW, expected +91.483 MW"]


@pytest.mark.parametrize(("stored_power", "n_differing"), [(1.25, 0), (1.375, 1)])
def test_a_reading_exactly_at_the_tolerance_matches(stored_power: float, n_differing: int) -> None:
    """Values exact in binary, so the boundary is not blurred by rounding."""
    time = _TIMES[0]
    differing = sign_repair_check._differing_readings(
        stored={time: stored_power}, expected={time: 1.0}, tolerance=0.25
    )

    assert len(differing) == n_differing


@pytest.fixture
def sign_repair_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    """Point ``Settings`` at a temp data root, and record each ``report_check_warning`` call, as
    its keyword arguments."""
    for name in ("DATA_PATH_INTERNAL", "DATA_PATH_DELIVERY", "LOCAL_ARTIFACTS_PATH"):
        monkeypatch.setenv(name, str(tmp_path))
    warnings: list[dict[str, object]] = []
    monkeypatch.setattr(
        sign_repair_check, "report_check_warning", lambda **kwargs: warnings.append(kwargs)
    )
    return warnings


def _write_raw_power(series_28: dict[datetime, float]) -> None:
    """Write ``series_28`` to the raw power table as stored, with distractors the read must skip.

    Series 29 holds the negated readings at the same times, and series 28 holds a negated reading
    half an hour after the window.
    """
    after_window = _TIMES[-1] + timedelta(minutes=30)
    rows = (
        [(28, time, power) for time, power in series_28.items()]
        + [(29, time, -power) for time, power in _EXPECTED.items()]
        + [(28, after_window, -60.0)]
    )
    ids, times, powers = zip(*rows, strict=True)
    pl.DataFrame(
        {
            "time_series_id": pl.Series(ids, dtype=pl.Int32),
            "time": pl.Series(times).cast(UTC_DATETIME_DTYPE),
            "power": pl.Series(powers, dtype=pl.Float32),
        }
    ).write_delta(Settings().power_time_series_data_path)


def _run_sign_check() -> AssetCheckResult:
    with DagsterInstance.ephemeral() as instance:
        result = sign_repair_check.power_sign_repair_matches_expected_readings(
            build_asset_check_context(instance=instance)
        )
    assert isinstance(result, AssetCheckResult)
    return result


def test_power_sign_check_passes_on_correctly_signed_data(
    sign_repair_env: list[dict[str, object]],
) -> None:
    """Also pins that the tolerance covers the ``Float32`` rounding of the stored values."""
    _write_raw_power(dict(_EXPECTED))

    result = _run_sign_check()

    assert result.passed
    assert sign_repair_env == []


def test_power_sign_check_warns_on_the_unrepaired_sign_and_tells_sentry(
    sign_repair_env: list[dict[str, object]],
) -> None:
    _write_raw_power(_negated(_TIMES[:4]))

    result = _run_sign_check()

    assert not result.passed
    assert result.severity == AssetCheckSeverity.WARN
    assert "06:30 stored -73.191 MW, expected +73.191 MW" in str(result.description)
    assert "ask NGED which cause applies" in str(result.description)
    (warning,) = sign_repair_env
    assert warning["check_name"] == "power_sign_repair_matches_expected_readings"
    assert warning["message"] == result.description


def test_power_sign_check_passes_when_the_raw_table_is_absent(
    sign_repair_env: list[dict[str, object]],
) -> None:
    result = _run_sign_check()

    assert result.passed
    assert str(result.description).startswith("Nothing stored yet")


def test_power_sign_check_passes_when_series_28_is_not_stored(
    sign_repair_env: list[dict[str, object]],
) -> None:
    _write_raw_power({})

    result = _run_sign_check()

    assert result.passed
    assert str(result.description).startswith("No reading of series 28 in the window")
    assert sign_repair_env == []


def test_power_sign_check_spec_never_blocks_and_has_a_description() -> None:
    """Only the spec's description reaches the Checks view before any run has happened."""
    (spec,) = sign_repair_check.power_sign_repair_matches_expected_readings.check_specs

    assert spec.blocking is False
    assert spec.description


def test_power_sign_check_degrades_when_the_read_fails(
    sign_repair_env: list[dict[str, object]], monkeypatch: pytest.MonkeyPatch
) -> None:
    def _unreadable(**_kwargs: object) -> dict[datetime, float]:
        raise OSError("simulated unreadable table")

    _write_raw_power(dict(_EXPECTED))
    monkeypatch.setattr(sign_repair_check, "_read_series_28_readings", _unreadable)
    reported: list[str] = []
    monkeypatch.setattr(
        sign_repair_check,
        "report_check_degradation",
        lambda check_name, exc: reported.append(check_name),
    )

    result = _run_sign_check()

    assert not result.passed
    assert result.severity == AssetCheckSeverity.WARN
    assert "simulated unreadable table" in str(result.description)
    assert reported == ["power_sign_repair_matches_expected_readings"]


def test_power_sign_check_degrades_on_a_rust_panic(
    sign_repair_env: list[dict[str, object]], monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_raw_power(dict(_EXPECTED))
    monkeypatch.setattr(sign_repair_check, "_differing_readings", _panic_inside_the_check)
    reported: list[str] = []
    monkeypatch.setattr(
        sign_repair_check,
        "report_check_degradation",
        lambda check_name, exc: reported.append(check_name),
    )

    result = _run_sign_check()

    assert not result.passed
    assert "simulated rust panic inside the check" in str(result.description)
    assert reported == ["power_sign_repair_matches_expected_readings"]


def test_power_sign_check_re_raises_a_cancelled_run(
    sign_repair_env: list[dict[str, object]], monkeypatch: pytest.MonkeyPatch
) -> None:
    def _cancel(**_kwargs: object) -> dict[datetime, float]:
        raise DagsterExecutionInterruptedError

    _write_raw_power(dict(_EXPECTED))
    monkeypatch.setattr(sign_repair_check, "_read_series_28_readings", _cancel)
    monkeypatch.setattr(sign_repair_check, "report_check_degradation", _never_called)

    with pytest.raises(DagsterExecutionInterruptedError):
        _run_sign_check()
