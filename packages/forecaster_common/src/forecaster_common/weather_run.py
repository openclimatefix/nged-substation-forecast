"""Choosing the ECMWF ensemble (ENS) run a live forecast uses, and judging whether the run is whole.

Every live forecaster reads the freshest usable 00Z ENS run, normally the day's own run. These
functions hold the rule for which run that is and the checks that report a missing or incomplete
run, so that each forecaster package does not repeat them. None of them reads a table or imports
Dagster.
"""

from collections.abc import Collection, Sequence
from datetime import datetime, timedelta
from typing import Final

import polars as pl
from contracts.weather_schemas import (
    ECMWF_ENS_ENSEMBLE_MEMBERS,
    ECMWF_ENS_LEAD_TIME_HOURS,
    Nwp,
)

from forecaster_common.served import Checks, WeatherNeeds

USABLE_AFTER: Final[timedelta] = timedelta(hours=9)
"""A run is usable when it has a row later than this after its initialisation.

The research code treats the 00Z run as available from 09:00 UTC, its native origin."""


def choose_weather_run(native: pl.DataFrame) -> datetime | None:
    """Return the freshest usable run in `native`, or `None` when no run is usable.

    Args:
        native: The native ENS rows, with `init_time` and `valid_time`.

    Returns:
        The latest `init_time` with a row later than `USABLE_AFTER` after it.
    """
    usable = native.filter(pl.col("valid_time") > pl.col("init_time") + USABLE_AFTER)
    return max(usable["init_time"].unique().to_list(), default=None)


def describe_run_faults(
    *,
    native: pl.DataFrame,
    init_time: datetime,
    cells: Collection[int],
    weather_columns: Sequence[str],
) -> list[str]:
    """Return one sentence per way one run falls short of a whole run in the sites' cells.

    The forecast is still made from the members and values present, so these faults degrade the
    forecast silently unless they are reported. The five cases, in the order they are returned,
    are a cell with no rows, a cell with fewer than 51 members at some lead, a lead missing inside
    the run, a run that stops short of 360 hours, and a null, NaN, or infinite value of a column
    the forecast reads. A de-accumulated column is null at lead 0 in every whole run, so its bad
    values are counted after lead 0 only.

    Args:
        native: `read_native_nwp`'s rows; only the run initialised at `init_time` is read.
        init_time: The run to judge.
        cells: The H3 cells of the asset's sites.
        weather_columns: The weather columns the forecast reads.

    Returns:
        One sentence per case that occurs; empty for a whole run.
    """
    run = native.filter(pl.col("init_time") == init_time)
    faults = []
    missing_cells = sorted(set(cells) - set(run["h3_index"].unique().to_list()))
    if missing_cells:
        faults.append(f"no rows in H3 cell(s) {missing_cells}")
    # Counted per lead, because a member that stops part-way through the run is still present in
    # the cell as a whole.
    short_cells = (
        run.group_by("h3_index", "valid_time")
        .agg(n=pl.col("ensemble_member").n_unique())
        .filter(pl.col("n") < len(ECMWF_ENS_ENSEMBLE_MEMBERS))
        .group_by("h3_index")
        .agg(pl.col("n").min(), n_leads=pl.len())
        .sort("h3_index")
    )
    if short_cells.height:
        faults.append(
            f"fewer than {len(ECMWF_ENS_ENSEMBLE_MEMBERS)} members at some lead in H3 cell(s) "
            f"{short_cells['h3_index'].to_list()} (fewest {short_cells['n'].min()}, at up to"
            f" {short_cells['n_leads'].max()} lead(s) in a cell)"
        )
    missing_leads: dict[int, list[int]] = {}
    short: dict[int, int] = {}
    for cell, valid_times in (
        run.group_by("h3_index").agg(pl.col("valid_time").unique()).sort("h3_index").iter_rows()
    ):
        leads = {int((valid_time - init_time) / timedelta(hours=1)) for valid_time in valid_times}
        last = max(leads)
        gaps = [lead for lead in ECMWF_ENS_LEAD_TIME_HOURS if lead < last and lead not in leads]
        if gaps:
            missing_leads[cell] = gaps
        if last < ECMWF_ENS_LEAD_TIME_HOURS[-1]:
            short[cell] = last
    if missing_leads:
        faults.append(f"missing lead time(s) in hours, by H3 cell: {missing_leads}")
    if short:
        faults.append(
            f"the run stops short of {ECMWF_ENS_LEAD_TIME_HOURS[-1]} h, by H3 cell: {short}"
        )
    after_lead_0 = run.filter(pl.col("valid_time") > init_time)
    for column in weather_columns:
        if column in Nwp.deaccumulated_var_names:
            values, where = after_lead_0[column], " after lead 0"
        else:
            values, where = run[column], ""
        bad = values.is_null()
        if values.dtype.is_float():
            bad = bad | ~values.is_finite().fill_null(value=True)
        n_bad = int(bad.sum())
        if n_bad:
            faults.append(f"{n_bad} null or non-finite {column} value(s){where}")
    return faults


def _day_run_missing(
    *, nwp_init_time: datetime, weather_init_time: datetime | None, needs: WeatherNeeds
) -> str | None:
    """Return the message for a forecast whose weather did not come from the day's run."""
    if weather_init_time == nwp_init_time:
        return None
    day = nwp_init_time.date().isoformat()
    if weather_init_time is None:
        oldest = (nwp_init_time - timedelta(days=needs.oldest_run_days)).date().isoformat()
        return (
            f"forecast the {day} partition from {needs.fallback} alone: no usable run in the runs"
            f" read, from {oldest} to {day}."
        )
    missed = (nwp_init_time - weather_init_time).days
    return (
        f"forecast the {day} partition from the {weather_init_time.date().isoformat()} 00Z ENS"
        f" run, {missed} missed run{'' if missed == 1 else 's'} old, because the day's run has no"
        " rows after its 09:00 UTC native origin in the sites' H3 cells. Where that run lacks a"
        f" weather input, the forecast used {needs.fallback}."
    )


def _day_run_incomplete(
    *, native: pl.DataFrame, weather_init_time: datetime | None, needs: WeatherNeeds
) -> str | None:
    """Return the message for a run that falls short of a whole run, or `None`."""
    if weather_init_time is None:
        return None
    faults = describe_run_faults(
        native=native,
        init_time=weather_init_time,
        cells=needs.cells,
        weather_columns=needs.columns,
    )
    if not faults:
        return None
    return (
        f"forecast from an incomplete {weather_init_time.date().isoformat()} 00Z ENS run:"
        f" {'; '.join(faults)}. The forecast used what is present: the ensemble mean and spread"
        " are those of the members with a finite value, and where an input is still missing the"
        f" forecast used {needs.fallback}."
    )


def weather_checks(
    *,
    native: pl.DataFrame,
    nwp_init_time: datetime,
    weather_init_time: datetime | None,
    needs: WeatherNeeds,
) -> Checks:
    """Return the `day_run_missing` and `day_run_incomplete` checks of one forecast.

    Args:
        native: The native ENS rows that `needs` names.
        nwp_init_time: The day's 00Z run.
        weather_init_time: The run the asset chose with `choose_weather_run`, or `None` when no run
            was usable. The incomplete-run check judges this run, whatever its age. The forecast may
            use a different run when the package's ENS summary does not hold the chosen run.
        needs: What the forecaster reads, whose `fallback` the messages name.

    Returns:
        The two checks, keyed by their kind.
    """
    return {
        "day_run_missing": lambda: _day_run_missing(
            nwp_init_time=nwp_init_time, weather_init_time=weather_init_time, needs=needs
        ),
        "day_run_incomplete": lambda: _day_run_incomplete(
            native=native, weather_init_time=weather_init_time, needs=needs
        ),
    }
