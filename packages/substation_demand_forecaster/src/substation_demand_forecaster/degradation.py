"""The degradation messages of the Primary forecast's inputs, each `None` when nothing is degraded.

The weather run's own checks are shared by every forecaster and live in
`forecaster_common.weather_run`. The checks here are the ones only the Primaries have: the 13
history runs that feed the thermal-lag and solar-gain columns, the Primaries without a recent
reading, and the lags' expected-weather rows. Each `*_message` function returns a sentence that
the generic asset prefixes with its name, or `None`.
"""

from datetime import datetime, timedelta
from typing import Final

import numpy as np
import polars as pl
from forecaster_common.served import WeatherNeeds
from forecaster_common.weather_run import describe_run_faults

from substation_demand_forecaster.bundle import PrimarySubstationBundle
from substation_demand_forecaster.features import (
    PRIMARY_SUBSTATION_NN_V1_COLUMNS,
    ExpectedRows,
    InputMatrix,
)

HISTORY_DAYS: Final[int] = 13
"""How many daily 00Z runs before the day's run the forecast checks and reports on as history runs
(`history_runs_missing`, `history_run_incomplete`): 13, enough to reach back 12 days before the
09:00 UTC native origin, which is how far the cold-snap column looks back."""

FALLBACK: Final[str] = "training-mean weather"
"""What replaces weather that is missing, completing "took ..." in the degradation messages."""

DAY_LAG_MISSING: Final[int] = PRIMARY_SUBSTATION_NN_V1_COLUMNS.index("day_lag_missing")
WEEK_LAG_MISSING: Final[int] = PRIMARY_SUBSTATION_NN_V1_COLUMNS.index("week_lag_missing")


def history_init_times(nwp_init_time: datetime) -> list[datetime]:
    """Return the 00Z runs of the `HISTORY_DAYS` days before `nwp_init_time`, oldest first."""
    return [nwp_init_time - timedelta(days=days) for days in range(HISTORY_DAYS, 0, -1)]


def missing_history_runs(*, native: pl.DataFrame, nwp_init_time: datetime) -> list[datetime]:
    """Return the history runs of the day's run that have no rows in the Primaries' cells."""
    present = set(native["init_time"].unique().to_list())
    return [init for init in history_init_times(nwp_init_time) if init not in present]


def history_runs_missing_message(*, missing: list[datetime], nwp_init_time: datetime) -> str | None:
    """Return the message naming the missing history runs, or `None` when none is missing."""
    if not missing:
        return None
    names = ", ".join(init.date().isoformat() for init in missing)
    return (
        f"for the {nwp_init_time.date().isoformat()} 00Z ENS run is missing {len(missing)} of the"
        f" {HISTORY_DAYS} history run(s) ({names}). The thermal-lag and solar-gain columns were"
        " computed from the history that remains, and the lags' expected-weather rows fell back"
        " to the next-freshest run."
    )


def describe_history_run_faults(
    *, native: pl.DataFrame, nwp_init_time: datetime, weather: WeatherNeeds
) -> dict[datetime, list[str]]:
    """Return the faults of each present history run that falls short of a whole run.

    A history run feeds the thermal-lag and solar-gain columns and the lags' expected-weather rows,
    so a missing lead or a null value there degrades the forecast as silently as in the day's run.

    Args:
        native: The native ENS rows of the Primaries' cells.
        nwp_init_time: The day's 00Z run.
        weather: The Primaries' cells and weather columns.

    Returns:
        `describe_run_faults`' sentences for each incomplete history run, oldest run first.
    """
    present = set(native["init_time"].unique().to_list())
    faults = {
        init: describe_run_faults(
            native=native, init_time=init, cells=weather.cells, weather_columns=weather.columns
        )
        for init in history_init_times(nwp_init_time)
        if init in present
    }
    return {init: run_faults for init, run_faults in faults.items() if run_faults}


def history_run_incomplete_message(
    *, faults: dict[datetime, list[str]], nwp_init_time: datetime
) -> str | None:
    """Return the message naming the incomplete history runs and their faults, or `None`."""
    if not faults:
        return None
    runs = " ".join(
        f"{init.date().isoformat()}: {'; '.join(run_faults)}."
        for init, run_faults in faults.items()
    )
    return (
        f"for the {nwp_init_time.date().isoformat()} 00Z ENS run read {len(faults)} incomplete"
        f" history run(s). {runs} The thermal-lag and solar-gain columns and the lags'"
        " expected-weather rows used what is present, and an input still missing takes its"
        " training mean."
    )


def primaries_without_readings(
    *, bundle: PrimarySubstationBundle, matrix: InputMatrix
) -> list[int]:
    """Return the `time_series_id` of each Primary whose every day and week lag is missing.

    The targets' week lags cover every half-hour of the 7 days the lags read, which end 1 day
    before the native origin, so a Primary has every lag missing exactly when it has no cleaned
    reading in those 7 days.
    """
    missing = matrix.raw[:, [DAY_LAG_MISSING, WEEK_LAG_MISSING]].astype(bool).all(axis=1)
    silent = (
        pl.DataFrame({"primary_index": matrix.keys["primary_index"], "missing": missing})
        .group_by("primary_index")
        .agg(pl.col("missing").all())
        .filter(pl.col("missing"))
    )
    return sorted(
        bundle.primaries.filter(pl.col("primary_index").is_in(silent["primary_index"].implode()))[
            "time_series_id"
        ].to_list()
    )


def primaries_without_readings_message(*, silent: list[int], nwp_init_time: datetime) -> str | None:
    """Return the message naming the Primaries with no recent reading, or `None`."""
    if not silent:
        return None
    return (
        f"for the {nwp_init_time.date().isoformat()} 00Z ENS run found no cleaned reading for"
        f" {len(silent)} Primary time series {silent} in the 7 days the lags read, which end 1 day"
        " before the native origin. Their day and week lags read the missing-lag encoding, so"
        " their forecasts carry no recent level."
    )


def n_uncovered_expected_weather_rows(expected_rows: ExpectedRows) -> int:
    """Return the number of expected-weather rows that no ENS run covers."""
    return int(np.isnat(expected_rows.run_init_time).sum())


def expected_weather_uncovered_message(*, n_uncovered: int, nwp_init_time: datetime) -> str | None:
    """Return the message counting the uncovered expected-weather rows, or `None` for none."""
    if not n_uncovered:
        return None
    return (
        f"for the {nwp_init_time.date().isoformat()} 00Z ENS run has {n_uncovered}"
        " expected-weather row(s) that no ENS run covers. A lag that reads one of those rows reads"
        " zeros."
    )


def weather_run_not_summarised_message(
    *, chosen: datetime | None, used: datetime | None, nwp_init_time: datetime
) -> str | None:
    """Return the message for a run the asset chose that the ENS summary does not hold, or `None`.

    A run can have a row more than 9 hours after its initialisation and still contribute no valid
    time to the summary, which keeps only the valid times from the run's native origin, 9 hours
    after initialisation, to 351 hours after that origin. So the summary misses a chosen run only
    when every row more than 9 hours after its initialisation lies more than 360 hours after it.
    """
    if chosen is None or chosen == used:
        return None
    day = nwp_init_time.date().isoformat()
    instead = (
        f"took {FALLBACK}" if used is None else f"used the {used.date().isoformat()} 00Z ENS run"
    )
    return (
        f"chose the {chosen.date().isoformat()} 00Z ENS run for the {day} partition, but that run"
        " has no valid time after its native origin in the ENS summary, so the forecast"
        f" {instead} instead."
    )
