"""The daily production forecast for the 16 Primaries, from the Primary substation neural net v1.

`live_primary_substation_forecasts` runs `substation_demand_forecaster` on the freshest usable 00Z
ECMWF ENS run, normally the day's own run, and writes one row per Primary and half-hour to the
`power_forecasts` Delta table.
"""

import math
from datetime import datetime, timedelta
from pathlib import Path
from typing import Final

import numpy as np
import patito as pt
import polars as pl
from contracts.common import DELIVERY_QUANTILES
from contracts.power_schemas import POWER_FCST_QUANTILE_COLUMNS, PowerForecast
from contracts.settings import Settings
from contracts.weather_schemas import ECMWF_ENS_LEAD_TIME_HOURS
from dagster import AssetExecutionContext, MaterializeResult, asset
from nged_data.storage import scan_cleaned_power
from substation_demand_forecaster import MODEL_NAME
from substation_demand_forecaster.bundle import (
    PUBLICATION_DELAY,
    Bundle,
    load_bundle,
    require_servable_bundle,
)
from substation_demand_forecaster.ens_summary import (
    SOURCE_COLUMNS,
    WIND_COMPONENTS,
    summarise_runs,
)
from substation_demand_forecaster.features import (
    PRIMARY_SUBSTATION_NN_V1_COLUMNS,
    ExpectedRows,
    InputMatrix,
    build_expected_rows,
    build_input_matrix,
    native_origin,
)
from substation_demand_forecaster.neural_network import forecast

from nged_substation_forecast._sentry import (
    PRIMARY_SUBSTATION_FORECAST_DEGRADED_FINGERPRINT,
    PRIMARY_SUBSTATION_FORECAST_MONITOR_SLUG,
    report_asset_degradation,
)
from nged_substation_forecast.defs._live_forecast import (
    FORECAST_HORIZON,
    FORECAST_INIT_HOUR_UTC,
    TRANSIENT_READ_ERRORS,
    bundle_is_stale,
    describe_run_faults,
    guarded,
    months_past_refit,
    partition_nwp_init_time,
    read_native_nwp,
    refuse_a_forecast_before_the_refit_time,
    retry_transient_io,
    write_forecast,
)
from nged_substation_forecast.defs._tags import PRODUCTION_LAYER_TAGS
from nged_substation_forecast.defs.assets import ecmwf_ens_partitions

ASSET_NAME: Final[str] = "live_primary_substation_forecasts"

EXPERIMENT_NAME: Final[str] = "primary_substation_demand_forecaster"
"""The `experiment_name` of every row this asset writes, naming the family of forecasts."""

HISTORY_DAYS: Final[int] = 13
"""How many daily 00Z runs before the day's run the forecast checks and reports on as history runs
(`history_runs_missing`, `history_run_incomplete`): 13, enough to reach back 12 days before the
09:00 UTC native origin, which is how far the cold-snap column looks back."""

OLDEST_WEATHER_RUN_DAYS: Final[int] = (
    math.ceil(
        (timedelta(hours=ECMWF_ENS_LEAD_TIME_HOURS[-1]) - PUBLICATION_DELAY) / timedelta(days=1)
    )
    - 1
)
"""How many days before the day's run the `nwp` read reaches: 14.

A run is worth reading when its last lead falls after the day's 09:00 UTC native origin, because
only then can it fill an input row when the day's run is missing. A 00Z run reaches 360 hours, 351
hours after its own native origin, so the run 14 days back reaches 00:00 UTC on the day after the
partition's day, and the run 15 days back stops 9 hours before the day's native origin."""

POWER_HISTORY: Final[timedelta] = timedelta(days=9)
"""How far before the native origin the cleaned-power read reaches; the week lag reaches 8 days
back at most."""

_DAY_LAG_MISSING: Final[int] = PRIMARY_SUBSTATION_NN_V1_COLUMNS.index("day_lag_missing")
_WEEK_LAG_MISSING: Final[int] = PRIMARY_SUBSTATION_NN_V1_COLUMNS.index("week_lag_missing")

_WEATHER_COLUMNS: Final[tuple[str, ...]] = (*SOURCE_COLUMNS.values(), *WIND_COMPONENTS)
"""Every `nwp` column the forecast reads."""


def history_init_times(nwp_init_time: datetime) -> list[datetime]:
    """Return the 00Z runs of the `HISTORY_DAYS` days before `nwp_init_time`, oldest first."""
    return [nwp_init_time - timedelta(days=days) for days in range(HISTORY_DAYS, 0, -1)]


def _read_native_nwp(
    *, settings: Settings, bundle: Bundle, nwp_init_time: datetime
) -> pl.DataFrame:
    """Return the native ENS rows of the day's run and the 14 before it, in the Primaries' cells.

    Args:
        settings: The settings naming the `nwp` table.
        bundle: The bundle's Primaries and their H3 cells.
        nwp_init_time: The day's 00Z run.

    Returns:
        `read_native_nwp`'s rows of the `_WEATHER_COLUMNS`, for runs initialised from
        `OLDEST_WEATHER_RUN_DAYS` days before `nwp_init_time` up to it.
    """
    return read_native_nwp(
        settings=settings,
        cells=bundle.primaries["h3_index"].unique().to_list(),
        columns=_WEATHER_COLUMNS,
        oldest_init_time=nwp_init_time - timedelta(days=OLDEST_WEATHER_RUN_DAYS),
        nwp_init_time=nwp_init_time,
    )


def _describe_run_faults(*, native: pl.DataFrame, init_time: datetime, bundle: Bundle) -> list[str]:
    """Return `describe_run_faults`' sentences for one run in the Primaries' cells."""
    return describe_run_faults(
        native=native,
        init_time=init_time,
        cells=bundle.primaries["h3_index"].to_list(),
        weather_columns=_WEATHER_COLUMNS,
    )


def _read_cleaned_power(
    *, settings: Settings, bundle: Bundle, nwp_init_time: datetime
) -> pl.DataFrame:
    """Return the Primaries' cleaned readings in the `POWER_HISTORY` before the native origin.

    Args:
        settings: The settings naming the `cleaned_power_time_series` table.
        bundle: The bundle's Primaries.
        nwp_init_time: The day's 00Z run.

    Returns:
        `time_series_id` (Int32), `time` (Datetime, UTC), and `power` (Float32).
    """
    origin = native_origin(nwp_init_time)
    return (
        scan_cleaned_power(
            delta_path=settings.cleaned_power_time_series_data_path,
            storage_options=settings.storage_options,
        )
        .filter(
            pl.col("time_series_id").is_in(bundle.primaries["time_series_id"].to_list()),
            pl.col("time") > origin - POWER_HISTORY,
            pl.col("time") <= origin,
        )
        .collect()
    )


def contract_rows(
    *,
    keys: pl.DataFrame,
    quantiles: pl.DataFrame,
    bundle: Bundle,
    nwp_init_time: datetime,
    weather_init_time: datetime | None,
) -> pt.DataFrame[PowerForecast]:
    """Return the `PowerForecast` rows of one forecast: megawatts, at the 12:00 UTC origin.

    Keeps the valid times strictly after `power_fcst_init_time` and strictly before
    `FORECAST_HORIZON` after it, multiplies each fraction of capacity by the Primary's
    `capacity_mw`, and clamps every quantile of an `MVA` Primary at zero, because apparent power
    cannot be negative. The clamp keeps each row's quantiles in non-decreasing order.

    Args:
        keys: `InputMatrix.keys`.
        quantiles: One column per `POWER_FCST_QUANTILE_COLUMNS` entry, as fractions of capacity,
            row for row with `keys`.
        bundle: The bundle's Primaries, capacities, units, and release number.
        nwp_init_time: The day's 00Z run, which sets `power_fcst_init_time`.
        weather_init_time: The ENS run the forecast's weather came from, written as each row's
            `nwp_init_time`; `None` for a forecast from the training mean, written as null.

    Returns:
        Validated rows, `fold_id` `"live"`.
    """
    init = nwp_init_time + timedelta(hours=FORECAST_INIT_HOUR_UTC)
    is_mva = pl.col("unit") == "MVA"
    megawatts = [
        pl.when(is_mva)
        .then((pl.col(column) * pl.col("capacity_mw")).clip(lower_bound=0.0))
        .otherwise(pl.col(column) * pl.col("capacity_mw"))
        .cast(pl.Float32)
        .alias(column)
        for column in POWER_FCST_QUANTILE_COLUMNS
    ]
    rows = (
        pl.concat(
            [keys.select("primary_index", "time_series_id", "valid_time"), quantiles],
            how="horizontal",
        )
        .join(
            bundle.primaries.select("primary_index", "capacity_mw", "unit"),
            on="primary_index",
            how="left",
            maintain_order="left",
        )
        .filter(pl.col("valid_time") > init, pl.col("valid_time") < init + FORECAST_HORIZON)
        .select(
            "valid_time",
            "time_series_id",
            *megawatts,
            ml_flow_experiment_id=pl.lit(None, dtype=pl.Int32),
            nwp_init_time=pl.lit(weather_init_time, dtype=pl.Datetime("us", "UTC")),
            power_fcst_model_name=pl.lit(MODEL_NAME),
            experiment_name=pl.lit(EXPERIMENT_NAME),
            power_fcst_model_version=pl.lit(bundle.model_release, dtype=pl.Int16),
            power_fcst_init_time=pl.lit(init, dtype=pl.Datetime("us", "UTC")),
            fold_id=pl.lit("live"),
        )
    )
    return PowerForecast.validate(rows)


def _report_degradation(*, kind: str, message: str, settings: Settings) -> None:
    """Send one synthesised degradation to Sentry, grouped per kind and per environment."""
    report_asset_degradation(
        asset_name=ASSET_NAME,
        exc=RuntimeError(message),
        fingerprint=[
            PRIMARY_SUBSTATION_FORECAST_DEGRADED_FINGERPRINT,
            kind,
            settings.sentry_environment,
        ],
    )


def missing_history_runs(*, native: pl.DataFrame, nwp_init_time: datetime) -> list[datetime]:
    """Return the history runs of the day's run that have no rows in the Primaries' cells."""
    present = set(native["init_time"].unique().to_list())
    return [init for init in history_init_times(nwp_init_time) if init not in present]


def _report_missing_history_runs(
    *,
    context: AssetExecutionContext,
    settings: Settings,
    missing: list[datetime],
    nwp_init_time: datetime,
) -> None:
    if not missing:
        return
    names = ", ".join(init.date().isoformat() for init in missing)
    message = (
        f"{ASSET_NAME} for the {nwp_init_time.date().isoformat()} 00Z ENS run is missing"
        f" {len(missing)} of the {HISTORY_DAYS} history run(s) ({names}). The thermal-lag and"
        " solar-gain columns were computed from the history that remains, and the lags'"
        " expected-weather rows fell back to the next-freshest run."
    )
    context.log.warning(message)
    _report_degradation(kind="history_runs_missing", message=message, settings=settings)


def describe_history_run_faults(
    *, native: pl.DataFrame, nwp_init_time: datetime, bundle: Bundle
) -> dict[datetime, list[str]]:
    """Return the faults of each present history run that falls short of a whole run.

    A history run feeds the thermal-lag and solar-gain columns and the lags' expected-weather rows,
    so a missing lead or a null value there degrades the forecast as silently as in the day's run.

    Args:
        native: `_read_native_nwp`'s rows.
        nwp_init_time: The day's 00Z run.
        bundle: The bundle's Primaries and their H3 cells.

    Returns:
        `_describe_run_faults`' sentences for each incomplete history run, oldest run first.
    """
    present = set(native["init_time"].unique().to_list())
    faults = {
        init: _describe_run_faults(native=native, init_time=init, bundle=bundle)
        for init in history_init_times(nwp_init_time)
        if init in present
    }
    return {init: run_faults for init, run_faults in faults.items() if run_faults}


def _report_incomplete_history_runs(
    *,
    context: AssetExecutionContext,
    settings: Settings,
    faults: dict[datetime, list[str]],
    nwp_init_time: datetime,
) -> None:
    if not faults:
        return
    runs = " ".join(
        f"{init.date().isoformat()}: {'; '.join(run_faults)}."
        for init, run_faults in faults.items()
    )
    message = (
        f"{ASSET_NAME} for the {nwp_init_time.date().isoformat()} 00Z ENS run read"
        f" {len(faults)} incomplete history run(s). {runs} The thermal-lag and solar-gain columns"
        " and the lags' expected-weather rows used what is present, and an input still missing"
        " takes its training mean."
    )
    context.log.warning(message)
    _report_degradation(kind="history_run_incomplete", message=message, settings=settings)


def _check_history_runs(
    *,
    context: AssetExecutionContext,
    settings: Settings,
    native: pl.DataFrame,
    nwp_init_time: datetime,
    bundle: Bundle,
    faults: dict[datetime, list[str]],
) -> None:
    """Fill `faults` with the incomplete history runs' faults, then report them.

    `faults` is filled before the report is sent, so the output metadata names the incomplete runs
    even when the report raises.
    """
    faults.update(
        describe_history_run_faults(native=native, nwp_init_time=nwp_init_time, bundle=bundle)
    )
    _report_incomplete_history_runs(
        context=context, settings=settings, faults=faults, nwp_init_time=nwp_init_time
    )


def _report_incomplete_day_run(
    *,
    context: AssetExecutionContext,
    settings: Settings,
    faults: list[str],
    nwp_init_time: datetime,
) -> None:
    if not faults:
        return
    message = (
        f"{ASSET_NAME} forecast from an incomplete {nwp_init_time.date().isoformat()} 00Z ENS run:"
        f" {'; '.join(faults)}. The forecast used what is present: a missing lead is interpolated"
        " from its neighbours, fewer members give the ensemble mean and spread of the members"
        " present, and an input still missing takes its training mean."
    )
    context.log.warning(message)
    _report_degradation(kind="day_run_incomplete", message=message, settings=settings)


def _report_stale_bundle(*, settings: Settings, bundle: Bundle, nwp_init_time: datetime) -> None:
    if bundle_is_stale(refit_month=bundle.refit_month, nwp_init_time=nwp_init_time):
        months = months_past_refit(refit_month=bundle.refit_month, nwp_init_time=nwp_init_time)
        _report_degradation(
            kind="bundle_stale",
            message=(
                f"{ASSET_NAME} forecast the {nwp_init_time.date().isoformat()} 00Z ENS run with the"
                f" {bundle.refit_month} bundle, {months} month(s) after its refit month, by when"
                " the next monthly bundle should exist. The offset is held at the last knot's"
                " value; deploy the current month's bundle."
            ),
            settings=settings,
        )


def _report_day_run_missing(
    *,
    context: AssetExecutionContext,
    settings: Settings,
    nwp_init_time: datetime,
    weather_init_time: datetime | None,
) -> None:
    """Report a forecast whose weather did not come from the day's run, as `day_run_missing`.

    When an older run was used, the message names that run and its age in missed runs, which
    equals its age in days because `ecmwf_ens` ingests one run a day. When no run was usable, the
    message says that every weather input took the training mean. Sends nothing when the weather
    came from the day's run.

    Args:
        context: The asset's context, for its log.
        settings: The settings naming the Sentry environment.
        nwp_init_time: The day's 00Z run.
        weather_init_time: The run the forecast's weather came from, or `None`.
    """
    if weather_init_time == nwp_init_time:
        return
    day = nwp_init_time.date().isoformat()
    if weather_init_time is None:
        oldest = (nwp_init_time - timedelta(days=OLDEST_WEATHER_RUN_DAYS)).date().isoformat()
        message = (
            f"{ASSET_NAME} forecast the {day} partition from average weather: no usable run in the"
            f" runs read, from {oldest} to {day}. Every weather input took its training mean."
        )
    else:
        missed = (nwp_init_time - weather_init_time).days
        message = (
            f"{ASSET_NAME} forecast the {day} partition from the"
            f" {weather_init_time.date().isoformat()} 00Z ENS run, {missed} missed"
            f" run{'' if missed == 1 else 's'} old, because the day's run has no rows after its"
            " 09:00 UTC native origin in the Primaries' H3 cells. The input rows after that run's"
            " last lead, and any input that run lacks, took the training mean."
        )
    context.log.warning(message)
    _report_degradation(kind="day_run_missing", message=message, settings=settings)


def primaries_without_readings(*, bundle: Bundle, matrix: InputMatrix) -> list[int]:
    """Return the `time_series_id` of each Primary whose every day and week lag is missing.

    The targets' week lags cover every half-hour of the 7 days the lags read, which end 1 day
    before the native origin, so a Primary has every lag missing exactly when it has no cleaned
    reading in those 7 days.
    """
    missing = matrix.raw[:, [_DAY_LAG_MISSING, _WEEK_LAG_MISSING]].astype(bool).all(axis=1)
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


def _report_primaries_without_readings(
    *,
    context: AssetExecutionContext,
    settings: Settings,
    silent: list[int],
    nwp_init_time: datetime,
) -> None:
    if silent:
        message = (
            f"{ASSET_NAME} for the {nwp_init_time.date().isoformat()} 00Z ENS run found no cleaned"
            f" reading for {len(silent)} Primary time series {silent} in the 7 days the lags read,"
            " which end 1 day before the native origin. Their day and week lags read the"
            " missing-lag encoding, so their forecasts carry no recent level."
        )
        context.log.warning(message)
        _report_degradation(kind="primaries_without_readings", message=message, settings=settings)


def _report_uncovered_expected_weather(
    *,
    context: AssetExecutionContext,
    settings: Settings,
    n_uncovered: int,
    nwp_init_time: datetime,
) -> None:
    if n_uncovered:
        message = (
            f"{ASSET_NAME} for the {nwp_init_time.date().isoformat()} 00Z ENS run has"
            f" {n_uncovered} expected-weather row(s) that no ENS run covers. A lag that reads one"
            " of those rows reads zeros."
        )
        context.log.warning(message)
        _report_degradation(kind="expected_weather_uncovered", message=message, settings=settings)


def _read_inputs(
    *, context: AssetExecutionContext, settings: Settings, bundle: Bundle, nwp_init_time: datetime
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return the native ENS rows and the Primaries' cleaned power, each read retried.

    Both reads come before any report, so a run that retries a read sends each report once.
    """
    native = retry_transient_io(
        context=context,
        asset_name=ASSET_NAME,
        nwp_init_time=nwp_init_time,
        what="read the nwp table",
        retried=TRANSIENT_READ_ERRORS,
        call=lambda: _read_native_nwp(
            settings=settings, bundle=bundle, nwp_init_time=nwp_init_time
        ),
    )
    cleaned_power = retry_transient_io(
        context=context,
        asset_name=ASSET_NAME,
        nwp_init_time=nwp_init_time,
        what="read the cleaned_power_time_series table",
        retried=TRANSIENT_READ_ERRORS,
        call=lambda: _read_cleaned_power(
            settings=settings, bundle=bundle, nwp_init_time=nwp_init_time
        ),
    )
    return native, cleaned_power


def _report_weather_degradation(
    *,
    context: AssetExecutionContext,
    settings: Settings,
    bundle: Bundle,
    native: pl.DataFrame,
    nwp_init_time: datetime,
    weather_init_time: datetime | None,
) -> tuple[list[datetime], dict[datetime, list[str]]]:
    """Send the weather and bundle degradation reports, and return what the metadata needs.

    Each report is guarded, so a failing report is logged and never stops the forecast.

    Args:
        context: The asset's execution context, used for logging and the Sentry tags.
        settings: The settings naming the tables and thresholds the reports read.
        bundle: The bundle's Primaries and their H3 cells.
        native: `_read_native_nwp`'s rows.
        nwp_init_time: The day's 00Z run.
        weather_init_time: The run that supplies the weather, or `None` when no run does.

    Returns:
        The missing history runs, and each incomplete history run with its faults.
    """
    guarded(
        context=context,
        asset_name=ASSET_NAME,
        what="report the missing day's run",
        report=lambda: _report_day_run_missing(
            context=context,
            settings=settings,
            nwp_init_time=nwp_init_time,
            weather_init_time=weather_init_time,
        ),
    )
    guarded(
        context=context,
        asset_name=ASSET_NAME,
        what="check the bundle's age",
        report=lambda: _report_stale_bundle(
            settings=settings, bundle=bundle, nwp_init_time=nwp_init_time
        ),
    )
    missing_runs = missing_history_runs(native=native, nwp_init_time=nwp_init_time)
    guarded(
        context=context,
        asset_name=ASSET_NAME,
        what="report the missing history runs",
        report=lambda: _report_missing_history_runs(
            context=context, settings=settings, missing=missing_runs, nwp_init_time=nwp_init_time
        ),
    )
    history_faults: dict[datetime, list[str]] = {}
    guarded(
        context=context,
        asset_name=ASSET_NAME,
        what="report the incomplete history runs",
        report=lambda: _check_history_runs(
            context=context,
            settings=settings,
            native=native,
            nwp_init_time=nwp_init_time,
            bundle=bundle,
            faults=history_faults,
        ),
    )
    # Only the day's run is described here: a fallback run 1 to 13 days old is a history run,
    # whose faults `history_run_incomplete` already names; a run 14 days old goes unchecked.
    if weather_init_time == nwp_init_time:
        guarded(
            context=context,
            asset_name=ASSET_NAME,
            what="report the incomplete day's run",
            report=lambda: _report_incomplete_day_run(
                context=context,
                settings=settings,
                faults=_describe_run_faults(native=native, init_time=nwp_init_time, bundle=bundle),
                nwp_init_time=nwp_init_time,
            ),
        )
    return missing_runs, history_faults


def _report_input_gaps(
    *,
    context: AssetExecutionContext,
    settings: Settings,
    bundle: Bundle,
    matrix: InputMatrix,
    expected_rows: ExpectedRows,
    nwp_init_time: datetime,
) -> tuple[list[int], int]:
    """Send the reports that need the built inputs, and return what the metadata needs.

    Args:
        context: The asset's execution context, used for logging and the Sentry tags.
        settings: The settings naming the tables and thresholds the reports read.
        bundle: The bundle's Primaries and their H3 cells.
        matrix: The built input matrix.
        expected_rows: The expected-weather rows, with the run that covers each.
        nwp_init_time: The day's 00Z run.

    Returns:
        The `time_series_id` of each Primary without readings, and the number of
        expected-weather rows that no ENS run covers.
    """
    silent = primaries_without_readings(bundle=bundle, matrix=matrix)
    guarded(
        context=context,
        asset_name=ASSET_NAME,
        what="report the Primaries without readings",
        report=lambda: _report_primaries_without_readings(
            context=context, settings=settings, silent=silent, nwp_init_time=nwp_init_time
        ),
    )
    n_uncovered = int(np.isnat(expected_rows.run_init_time).sum())
    guarded(
        context=context,
        asset_name=ASSET_NAME,
        what="report the uncovered expected-weather rows",
        report=lambda: _report_uncovered_expected_weather(
            context=context, settings=settings, n_uncovered=n_uncovered, nwp_init_time=nwp_init_time
        ),
    )
    return silent, n_uncovered


@asset(
    tags=PRODUCTION_LAYER_TAGS,
    partitions_def=ecmwf_ens_partitions,
    deps=["ecmwf_ens", "clean_nged_power_data"],
)
def live_primary_substation_forecasts(context: AssetExecutionContext) -> MaterializeResult:
    """Forecast the 16 Primaries' demand for 14 days from the freshest usable 00Z ECMWF ENS run.

    **What it reads and writes.** The partition is a day of ``ecmwf_ens_partitions``. The asset
    reads that day's 00Z ENS run and the 14 daily runs before it from the ``nwp`` Delta table
    that ``ecmwf_ens`` writes, and the Primaries' cleaned readings from the
    ``cleaned_power_time_series`` table that ``clean_nged_power_data`` writes. It loads the
    Primary substation neural net v1's bundle. The Primaries and their capacities come from the
    bundle, never from the ``TimeSeriesMetadata`` table. It writes to ``power_forecasts``, under
    ``experiment_name`` ``primary_substation_demand_forecaster`` and ``fold_id`` ``"live"``, with
    ``power_fcst_init_time`` at 12:00 UTC on the partition's day. Each row's ``nwp_init_time``
    names the ENS run the weather came from, and is null for a forecast from average weather. A
    re-run replaces that ``power_fcst_init_time``'s rows.

    The weather comes from the freshest usable run initialised at or before the day's run. A run
    is usable when it has at least one row in the Primaries' H3 cells after its own 09:00 UTC
    native origin. The usable run is normally the day's own run.

    **When it runs.** ``live_primary_substation_forecasts_schedule`` fires it at 12:00 UTC, after
    ``ecmwf_ens_schedule`` (10:30 UTC) has normally written the day's run. The asset never waits
    for the day's run: it forecasts from whatever the ``nwp`` table holds. The sensor
    ``rerun_live_primary_substation_forecasts_on_the_day_run`` reruns today's partition once
    ``ecmwf_ens`` has materialised today's partition and the latest forecast was written without
    the day's run. On success for today's partition, the asset sends a check-in to the Sentry cron
    monitor ``live-primary-substation-forecasts``, which alarms if no check-in arrives by 17:00
    UTC.

    **What a degraded run looks like.** Each of these reaches Sentry tagged
    ``degraded_asset=live_primary_substation_forecasts``:

    - The day's run is absent, or has no rows after its native origin in the Primaries' H3 cells:
      the asset forecasts at once from the freshest usable older run and reports
      ``day_run_missing``, naming that run and its age in missed runs. The input rows after the
      older run's last lead, and any input the older run lacks, take the training mean. With no
      usable run in the 15 runs read, the forecast is made from average weather: every weather
      input takes its training mean, the rows' ``nwp_init_time`` is null, and ``day_run_missing``
      says so. Either way the forecast is written, and today's partition checks in.
    - A history run is missing: the thermal-lag and solar-gain columns are computed from the
      history that remains, as research computes them, the lags' expected-weather rows fall back
      to the next-freshest run, and the asset names the missing runs.
    - A history run is incomplete, by the same five tests as the day's run below: the thermal-lag
      and solar-gain columns and the expected-weather rows use the values present, and the asset
      names the runs and their faults in one report.
    - The day's run is incomplete (fewer members, a missing lead, a short run, a missing cell, or
      a null, NaN, or infinite weather value), judged cell by cell: the forecast uses the values
      present and the asset names the faults. An older run used in place of the day's run is
      reported as a history run's faults when it is one of the 13 history runs; a run 14 days old
      is not checked.
    - No ENS run covers some of the lags' expected-weather rows: those rows read zeros, and the
      asset counts them.
    - The day's run falls two or more months after the bundle's refit month, or one month after
      it and past the 7th of the month: the offset is held at the last knot's value, and the
      asset names the bundle.
    - A Primary has no cleaned reading in the 7 days the lags read, which end 1 day before the
      native origin: its day and week lags read the missing encoding, and the asset names the
      Primary.

    A day or week lag with no cleaned reading makes the neural network read the missing encoding,
    which it was trained with, and the forecast degrades towards the lag-free forecast. A single
    missing lag is not reported, because stale telemetry has its own check,
    ``power_data_is_fresh``; ``day_lag_missing_fraction`` and ``week_lag_missing_fraction`` in
    the output metadata give the share of input rows whose lag is missing.

    A passing storage fault in a read of the ``nwp`` or ``cleaned_power_time_series`` table, or in
    the write, is retried every 30 minutes, up to ``MAX_RETRIES`` (8) times in all, with a Sentry
    warning on the first retry; ``TRANSIENT_READ_ERRORS`` and ``TRANSIENT_WRITE_ERRORS`` name the
    errors retried. A backfill of a partition whose 00Z run is more than 36 hours old does not
    retry.

    A bundle that is missing, has an unknown format version, or was trained on CAMS values the
    service cannot reproduce raises, because that is a deployment fault of ours. So does a partition
    whose 12:00 UTC origin is before the bundle's ``refit_time_utc``, because the bundle was trained
    on the readings that forecast would cover. A backfill reads the ENS runs initialised up to its
    own day, so it sees the weather the live forecast saw, unless a run that was missing on the day
    has landed since. The backfill's lags can differ from the live run's lags, because late
    telemetry is now on disk.
    """
    settings = Settings()
    nwp_init_time = partition_nwp_init_time(context.partition_key)
    bundle = load_bundle(Path(settings.primary_substation_bundle_path))
    require_servable_bundle(bundle)
    refuse_a_forecast_before_the_refit_time(
        asset_name=ASSET_NAME,
        refit_month=bundle.refit_month,
        refit_time_utc=bundle.refit_time_utc,
        partition_key=context.partition_key,
    )
    native, cleaned_power = _read_inputs(
        context=context, settings=settings, bundle=bundle, nwp_init_time=nwp_init_time
    )
    # The summary holds a run exactly when the run has a row in the Primaries' cells after its own
    # native origin, so the freshest run in it is the freshest usable run, and `None` means there
    # is no usable run.
    summary = summarise_runs(native.lazy(), bundle.primaries).collect()
    weather_init_time: datetime | None = max(
        summary["nwp_init_time"].unique().to_list(), default=None
    )
    missing_runs, history_faults = _report_weather_degradation(
        context=context,
        settings=settings,
        bundle=bundle,
        native=native,
        nwp_init_time=nwp_init_time,
        weather_init_time=weather_init_time,
    )
    matrix = build_input_matrix(
        bundle=bundle,
        summary=summary,
        cleaned_power=cleaned_power,
        nwp_init_time=nwp_init_time,
        weather_init_time=weather_init_time,
    )
    expected_rows = build_expected_rows(bundle=bundle, summary=summary, nwp_init_time=nwp_init_time)
    silent, n_uncovered = _report_input_gaps(
        context=context,
        settings=settings,
        bundle=bundle,
        matrix=matrix,
        expected_rows=expected_rows,
        nwp_init_time=nwp_init_time,
    )
    quantiles = forecast(
        bundle=bundle,
        matrix=matrix.standardised,
        primary_index=matrix.keys["primary_index"].to_numpy(),
        expected_rows=expected_rows,
        levels=DELIVERY_QUANTILES,
    )
    rows = contract_rows(
        keys=matrix.keys,
        quantiles=pl.DataFrame(
            dict(zip(POWER_FCST_QUANTILE_COLUMNS, quantiles.mean.T, strict=True))
        ),
        bundle=bundle,
        nwp_init_time=nwp_init_time,
        weather_init_time=weather_init_time,
    )
    write_forecast(
        context=context,
        settings=settings,
        asset_name=ASSET_NAME,
        experiment_name=EXPERIMENT_NAME,
        monitor_slug=PRIMARY_SUBSTATION_FORECAST_MONITOR_SLUG,
        rows=rows,
        nwp_init_time=nwp_init_time,
    )
    power_fcst_init_time = rows["power_fcst_init_time"][0]

    return MaterializeResult(
        metadata={
            "nwp_init_time": "none" if weather_init_time is None else str(weather_init_time),
            "power_fcst_init_time": str(power_fcst_init_time),
            "n_rows": rows.height,
            "n_time_series": rows["time_series_id"].n_unique(),
            "model_release": bundle.model_release,
            "research_commit": bundle.research_commit,
            "refit_month": bundle.refit_month,
            "missing_history_runs": ", ".join(init.date().isoformat() for init in missing_runs),
            "incomplete_history_runs": ", ".join(
                init.date().isoformat() for init in history_faults
            ),
            "n_uncovered_expected_weather_rows": n_uncovered,
            "day_lag_missing_fraction": float(matrix.raw[:, _DAY_LAG_MISSING].mean()),
            "week_lag_missing_fraction": float(matrix.raw[:, _WEEK_LAG_MISSING].mean()),
            "n_primaries_without_readings": len(silent),
        }
    )
