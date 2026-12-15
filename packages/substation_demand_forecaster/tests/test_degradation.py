"""Tests of the Primary forecast's degradation messages: exact, or `None` for a whole input."""

from datetime import UTC, datetime, timedelta
from typing import Final

import numpy as np
import polars as pl
from substation_demand_forecaster.bundle import PrimarySubstationBundle
from substation_demand_forecaster.degradation import (
    DAY_LAG_MISSING,
    HISTORY_DAYS,
    WEEK_LAG_MISSING,
    expected_weather_uncovered_message,
    history_init_times,
    history_run_incomplete_message,
    history_runs_missing_message,
    missing_history_runs,
    primaries_without_readings,
    primaries_without_readings_message,
    weather_run_not_summarised_message,
)
from substation_demand_forecaster.features import PRIMARY_SUBSTATION_NN_V1_COLUMNS, InputMatrix

_DAY: Final[datetime] = datetime(2026, 4, 17, tzinfo=UTC)


def test_the_history_runs_are_the_13_days_before_the_day_oldest_first() -> None:
    runs = history_init_times(_DAY)
    assert len(runs) == HISTORY_DAYS == 13
    assert runs[0] == _DAY - timedelta(days=13)
    assert runs[-1] == _DAY - timedelta(days=1)


def test_a_history_run_with_no_rows_is_missing() -> None:
    present = [run for run in history_init_times(_DAY) if run != _DAY - timedelta(days=5)]
    native = pl.DataFrame({"init_time": [*present, _DAY]})
    assert missing_history_runs(native=native, nwp_init_time=_DAY) == [_DAY - timedelta(days=5)]


def test_the_missing_history_runs_are_named() -> None:
    missing = [_DAY - timedelta(days=5), _DAY - timedelta(days=1)]
    assert history_runs_missing_message(missing=missing, nwp_init_time=_DAY) == (
        "for the 2026-04-17 00Z ENS run is missing 2 of the 13 history run(s) (2026-04-12,"
        " 2026-04-16). The thermal-lag and solar-gain columns were computed from the history that"
        " remains, and the lags' expected-weather rows fell back to the next-freshest run."
    )
    assert history_runs_missing_message(missing=[], nwp_init_time=_DAY) is None


def test_the_incomplete_history_runs_are_named_with_their_faults() -> None:
    faults = {
        _DAY - timedelta(days=5): ["a fault", "another fault"],
        _DAY - timedelta(days=1): ["a third fault"],
    }
    assert history_run_incomplete_message(faults=faults, nwp_init_time=_DAY) == (
        "for the 2026-04-17 00Z ENS run read 2 incomplete history run(s). 2026-04-12: a fault;"
        " another fault. 2026-04-16: a third fault. The thermal-lag and solar-gain columns and the"
        " lags' expected-weather rows used what is present, and an input still missing takes its"
        " training mean."
    )
    assert history_run_incomplete_message(faults={}, nwp_init_time=_DAY) is None


def test_the_primaries_without_readings_are_named() -> None:
    assert primaries_without_readings_message(silent=[101, 102], nwp_init_time=_DAY) == (
        "for the 2026-04-17 00Z ENS run found no cleaned reading for 2 Primary time series"
        " [101, 102] in the 7 days the lags read, which end 1 day before the native origin. Their"
        " day and week lags read the missing-lag encoding, so their forecasts carry no recent"
        " level."
    )
    assert primaries_without_readings_message(silent=[], nwp_init_time=_DAY) is None


def test_a_primary_is_without_readings_when_every_lag_of_every_row_is_missing(
    bundle: PrimarySubstationBundle,
) -> None:
    n_rows = 3
    raw = np.zeros((2 * n_rows, len(PRIMARY_SUBSTATION_NN_V1_COLUMNS)), dtype=np.float32)
    raw[:n_rows, [DAY_LAG_MISSING, WEEK_LAG_MISSING]] = 1.0
    # The second Primary misses both lags on its first row and its week lag on every row, which
    # is a partial gap and is not reported.
    raw[n_rows:, WEEK_LAG_MISSING] = 1.0
    raw[n_rows, DAY_LAG_MISSING] = 1.0
    keys = pl.DataFrame({"primary_index": [0] * n_rows + [1] * n_rows})
    matrix = InputMatrix(keys=keys, raw=raw, standardised=raw)
    silent = primaries_without_readings(bundle=bundle, matrix=matrix)
    assert silent == [bundle.primaries["time_series_id"][0]]


def test_the_uncovered_expected_weather_rows_are_counted() -> None:
    assert expected_weather_uncovered_message(n_uncovered=3, nwp_init_time=_DAY) == (
        "for the 2026-04-17 00Z ENS run has 3 expected-weather row(s) that no ENS run covers. A lag"
        " that reads one of those rows reads zeros."
    )
    assert expected_weather_uncovered_message(n_uncovered=0, nwp_init_time=_DAY) is None


def test_a_chosen_run_the_summary_does_not_hold_is_reported() -> None:
    chosen, older = _DAY, _DAY - timedelta(days=1)
    assert weather_run_not_summarised_message(chosen=chosen, used=older, nwp_init_time=_DAY) == (
        "chose the 2026-04-17 00Z ENS run for the 2026-04-17 partition, but that run has no valid"
        " time after its native origin in the ENS summary, so the forecast used the 2026-04-16 00Z"
        " ENS run instead."
    )
    assert weather_run_not_summarised_message(chosen=chosen, used=None, nwp_init_time=_DAY) == (
        "chose the 2026-04-17 00Z ENS run for the 2026-04-17 partition, but that run has no valid"
        " time after its native origin in the ENS summary, so the forecast took training-mean"
        " weather instead."
    )


def test_a_run_the_summary_holds_or_no_chosen_run_reports_nothing() -> None:
    assert weather_run_not_summarised_message(chosen=_DAY, used=_DAY, nwp_init_time=_DAY) is None
    assert weather_run_not_summarised_message(chosen=None, used=None, nwp_init_time=_DAY) is None
