"""The daily production forecast for the metered solar farms, from Solar farm neural net v1.

`live_solar_forecasts` runs `solar_forecaster` on the freshest usable 00Z ECMWF ENS run, normally
the day's own run, and writes one row per farm and half-hour to the `power_forecasts` Delta table.
The asset serves hypothesis H1, [a service that mostly runs
itself](https://openclimatefix.github.io/nged-substation-forecast/design-philosophy/engineering-hypotheses/#h1-a-service-that-mostly-runs-itself),
for the solar farms: it writes a forecast every day whatever its weather input does.
"""

from datetime import datetime, timedelta
from pathlib import Path
from typing import Final

import patito as pt
import polars as pl
from contracts.power_schemas import POWER_FCST_QUANTILE_COLUMNS, PowerForecast
from contracts.settings import Settings
from dagster import AssetExecutionContext, MaterializeResult, asset
from solar_forecaster import MODEL_NAME
from solar_forecaster.bundle import SolarBundle, load_bundle
from solar_forecaster.forecast import assemble, calibrate, weather_to_power_quantiles
from solar_forecaster.inputs import WEATHER_COLUMNS, InputMatrix, build_inputs

from nged_substation_forecast._sentry import (
    SOLAR_FORECAST_DEGRADED_FINGERPRINT,
    SOLAR_FORECAST_MONITOR_SLUG,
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

ASSET_NAME: Final[str] = "live_solar_forecasts"

EXPERIMENT_NAME: Final[str] = "solar_farm_forecaster"
"""The `experiment_name` of every row this asset writes, naming the family of forecasts."""

OLDEST_WEATHER_RUN_DAYS: Final[int] = 13
"""How many days before the day's run the `nwp` read reaches.

The model trained on leads up to 347.5 hours, so a run 13 days old still covers the first day of
the forecast, and a run 14 days old covers no half-hour of it."""

USABLE_AFTER: Final[timedelta] = timedelta(hours=9)
"""A run is usable when it has a row in the farms' cells later than this after its initialisation.

09:00 UTC is the time at which research treats the 00Z run as available."""


def _read_native_nwp(
    *, settings: Settings, bundle: SolarBundle, nwp_init_time: datetime
) -> pl.DataFrame:
    """Return the native ENS rows of the day's run and the 13 runs before it, in the farm cells."""
    return read_native_nwp(
        settings=settings,
        cells=bundle.farms["h3_index"].unique().to_list(),
        columns=WEATHER_COLUMNS,
        oldest_init_time=nwp_init_time - timedelta(days=OLDEST_WEATHER_RUN_DAYS),
        nwp_init_time=nwp_init_time,
    )


def choose_weather_run(native: pl.DataFrame) -> datetime | None:
    """Return the freshest usable run in `native`, or `None` when no run is usable.

    Args:
        native: `_read_native_nwp`'s rows.

    Returns:
        The latest `init_time` with a row later than `USABLE_AFTER` after it.
    """
    usable = native.filter(pl.col("valid_time") > pl.col("init_time") + USABLE_AFTER)
    return max(usable["init_time"].unique().to_list(), default=None)


def contract_rows(
    *,
    assembled: pl.DataFrame,
    bundle: SolarBundle,
    nwp_init_time: datetime,
    weather_init_time: datetime | None,
) -> pt.DataFrame[PowerForecast]:
    """Return the `PowerForecast` rows of one forecast, at the 12:00 UTC origin.

    Keeps the valid times strictly after `power_fcst_init_time` and strictly before
    `FORECAST_HORIZON` after it.

    Args:
        assembled: `solar_forecaster.forecast.assemble`'s output, in megawatts.
        bundle: The bundle's release number.
        nwp_init_time: The day's 00Z run, which sets `power_fcst_init_time`.
        weather_init_time: The ENS run the forecast's weather came from, written as each row's
            `nwp_init_time`; `None` for a forecast wholly from the climatology table, written as
            null.

    Returns:
        Validated rows, `fold_id` `"live"`.
    """
    init = nwp_init_time + timedelta(hours=FORECAST_INIT_HOUR_UTC)
    rows = assembled.filter(
        pl.col("valid_time") > init, pl.col("valid_time") < init + FORECAST_HORIZON
    ).select(
        "valid_time",
        "time_series_id",
        *(pl.col(column).cast(pl.Float32) for column in POWER_FCST_QUANTILE_COLUMNS),
        ml_flow_experiment_id=pl.lit(None, dtype=pl.Int32),
        nwp_init_time=pl.lit(weather_init_time, dtype=pl.Datetime("us", "UTC")),
        power_fcst_model_name=pl.lit(MODEL_NAME),
        experiment_name=pl.lit(EXPERIMENT_NAME),
        power_fcst_model_version=pl.lit(bundle.model_release, dtype=pl.Int16),
        power_fcst_init_time=pl.lit(init, dtype=pl.Datetime("us", "UTC")),
        fold_id=pl.lit("live"),
    )
    return PowerForecast.validate(rows)


def _report_degradation(*, kind: str, message: str, settings: Settings) -> None:
    """Send one synthesised degradation to Sentry, grouped per kind and per environment."""
    report_asset_degradation(
        asset_name=ASSET_NAME,
        exc=RuntimeError(message),
        fingerprint=[SOLAR_FORECAST_DEGRADED_FINGERPRINT, kind, settings.sentry_environment],
    )


def _report_day_run_missing(
    *,
    context: AssetExecutionContext,
    settings: Settings,
    nwp_init_time: datetime,
    weather_init_time: datetime | None,
    n_beyond_the_run: int,
) -> None:
    """Report a forecast whose weather did not come from the day's run, as `day_run_missing`.

    The message names the run used and its age in missed runs, which equals its age in days because
    `ecmwf_ens` ingests one run a day, or says that no run was usable. It counts the daylight
    half-hours that took climatology because the run used does not reach them,
    `n_beyond_the_run`; `climatology_rows` counts the rest. Sends nothing when the weather came
    from the day's run.
    """
    if weather_init_time == nwp_init_time:
        return
    day = nwp_init_time.date().isoformat()
    if weather_init_time is None:
        oldest = (nwp_init_time - timedelta(days=OLDEST_WEATHER_RUN_DAYS)).date().isoformat()
        message = (
            f"{ASSET_NAME} forecast the {day} partition from the climatology table alone: no"
            f" usable run in the runs read, from {oldest} to {day}. All {n_beyond_the_run}"
            " daylight half-hours took the farms' climatology quantiles."
        )
    else:
        missed = (nwp_init_time - weather_init_time).days
        message = (
            f"{ASSET_NAME} forecast the {day} partition from the"
            f" {weather_init_time.date().isoformat()} 00Z ENS run, {missed} missed"
            f" run{'' if missed == 1 else 's'} old, because the day's run has no rows after its"
            " 09:00 UTC native origin in the farms' H3 cells. The"
            f" {n_beyond_the_run} daylight half-hours that run does not cover within the model's"
            " trained lead took the farms' climatology quantiles."
        )
    context.log.warning(message)
    _report_degradation(kind="day_run_missing", message=message, settings=settings)


def _report_incomplete_run(
    *,
    context: AssetExecutionContext,
    settings: Settings,
    bundle: SolarBundle,
    native: pl.DataFrame,
    weather_init_time: datetime | None,
) -> None:
    """Report the faults of the run the forecast used, as `day_run_incomplete`."""
    if weather_init_time is None:
        return
    faults = describe_run_faults(
        native=native,
        init_time=weather_init_time,
        cells=bundle.farms["h3_index"].to_list(),
        weather_columns=WEATHER_COLUMNS,
    )
    if not faults:
        return
    message = (
        f"{ASSET_NAME} forecast from an incomplete {weather_init_time.date().isoformat()} 00Z ENS"
        f" run: {'; '.join(faults)}. The forecast used what is present: a missing lead is"
        " interpolated from its neighbours, fewer members give the ensemble mean and spread of"
        " the members present, and a daylight half-hour with an input still missing took the"
        " farm's climatology quantiles."
    )
    context.log.warning(message)
    _report_degradation(kind="day_run_incomplete", message=message, settings=settings)


def _report_stale_bundle(
    *, settings: Settings, bundle: SolarBundle, nwp_init_time: datetime
) -> None:
    """Report a bundle past its refit month, as `bundle_stale`."""
    if bundle_is_stale(refit_month=bundle.refit_month, nwp_init_time=nwp_init_time):
        months = months_past_refit(refit_month=bundle.refit_month, nwp_init_time=nwp_init_time)
        _report_degradation(
            kind="bundle_stale",
            message=(
                f"{ASSET_NAME} forecast the {nwp_init_time.date().isoformat()} 00Z ENS run with the"
                f" {bundle.refit_month} bundle, {months} month(s) after its refit month, by when"
                " the next monthly bundle should exist; deploy the current month's bundle."
            ),
            settings=settings,
        )


def _within_the_trained_lead(*, matrix: InputMatrix, bundle: SolarBundle) -> pl.Series:
    """Return whether each row's lead is within the trained lead of the run used; null is not."""
    return (matrix.rows["lead_hours"] <= bundle.trained_lead_hours).fill_null(value=False)


def climatology_rows_beyond_the_trained_lead(
    *, matrix: InputMatrix, assembled: pl.DataFrame, bundle: SolarBundle
) -> int:
    """Return how many climatology rows the run's age explains.

    A daylight half-hour whose lead is beyond the trained lead, or which no run covers at all,
    takes climatology because no usable weather reaches it.

    Args:
        matrix: The forecast's inputs, whose `lead_hours` places each row.
        assembled: `solar_forecaster.forecast.assemble`'s output, row for row with `matrix.rows`.
        bundle: The bundle's trained lead.

    Returns:
        The number of such half-hours, across every farm.
    """
    beyond = ~_within_the_trained_lead(matrix=matrix, bundle=bundle)
    return int((assembled["from_climatology"] & beyond).sum())


def climatology_rows_within_the_trained_lead(
    *, matrix: InputMatrix, assembled: pl.DataFrame, bundle: SolarBundle
) -> pl.DataFrame:
    """Return the climatology rows that the run's age does not explain.

    A daylight half-hour within the run's trained lead takes climatology only because an input of
    the run is null or non-finite there.

    Args:
        matrix: The forecast's inputs, whose `lead_hours` places each row.
        assembled: `solar_forecaster.forecast.assemble`'s output, row for row with `matrix.rows`.
        bundle: The bundle's trained lead.

    Returns:
        One row per farm with such half-hours: `time_series_id` (Int32) and `n` (UInt32).
    """
    within_lead = _within_the_trained_lead(matrix=matrix, bundle=bundle)
    return (
        assembled.filter(pl.col("from_climatology") & within_lead)
        .group_by("time_series_id")
        .agg(n=pl.len())
        .sort("time_series_id")
    )


def _report_climatology_rows(
    *,
    context: AssetExecutionContext,
    settings: Settings,
    unexplained: pl.DataFrame,
    nwp_init_time: datetime,
    weather_init_time: datetime | None,
) -> None:
    """Report the climatology rows within the run's trained lead, as `climatology_rows`."""
    if unexplained.is_empty() or weather_init_time is None:
        return
    by_series = ", ".join(f"{series}: {n}" for series, n in unexplained.iter_rows())
    message = (
        f"{ASSET_NAME} for the {nwp_init_time.date().isoformat()} partition filled"
        f" {unexplained['n'].sum()} daylight half-hour(s) within the trained lead of the"
        f" {weather_init_time.date().isoformat()} 00Z ENS run from the climatology table, because"
        f" an input of that run is null or non-finite there. Half-hours by time series:"
        f" {by_series}."
    )
    context.log.warning(message)
    _report_degradation(kind="climatology_rows", message=message, settings=settings)


@asset(tags=PRODUCTION_LAYER_TAGS, partitions_def=ecmwf_ens_partitions, deps=["ecmwf_ens"])
def live_solar_forecasts(context: AssetExecutionContext) -> MaterializeResult:
    """Forecast the metered solar farms for 14 days from the freshest usable 00Z ECMWF ENS run.

    **What it reads and writes.** The partition is a day of ``ecmwf_ens_partitions``. The asset
    reads that day's 00Z ENS run and the 13 daily runs before it from the ``nwp`` Delta table that
    ``ecmwf_ens`` writes, in the farms' H3 cells. It loads the bundle of Solar farm neural net v1,
    which names the farms, and reads no power data, because the model has no power input. It writes
    to ``power_forecasts``, under ``experiment_name`` ``solar_farm_forecaster`` and ``fold_id``
    ``"live"``, with ``power_fcst_init_time`` at 12:00 UTC on the partition's day: 671 half-hours
    per farm. Each row's ``nwp_init_time`` names the ENS run the weather came from, and is null for
    a forecast wholly from the climatology table. A re-run replaces that ``power_fcst_init_time``'s
    rows.

    **How it forecasts.** The weather comes from the freshest usable run initialised at or before
    the day's run, where a run is usable when it has at least one row in the farms' H3 cells after
    its own 09:00 UTC native origin. Every daylight half-hour that run covers within the model's
    trained lead of 347.5 hours passes through both stages of the model: ``weather_to_power``, then
    the calibrator. A daylight half-hour no run covers takes the farm's climatology quantiles from
    the bundle, for that month and half-hour of day. A night half-hour, with the sun at or below the
    horizon at its midpoint, is zero.

    **When it runs.** ``live_solar_forecasts_schedule`` fires it at 12:00 UTC, after
    ``ecmwf_ens_schedule`` (10:30 UTC) has normally written the day's run. The asset never waits
    for the day's run. The sensor ``rerun_live_solar_forecasts_on_the_day_run`` reruns today's
    partition once ``ecmwf_ens`` has materialised today's partition and the latest forecast was
    written without the day's run. On success for today's partition, the asset sends a check-in to
    the Sentry cron monitor ``live-solar-forecasts``, which alarms if no check-in arrives by 17:00
    UTC.

    **What a degraded run looks like.** Each of these reaches Sentry tagged
    ``degraded_asset=live_solar_forecasts``:

    - The day's run is absent, or has no rows after its native origin in the farms' H3 cells: the
      asset forecasts at once from the freshest usable older run and reports ``day_run_missing``,
      naming that run and its age in missed runs. A run k days old does not reach the last k days
      of the forecast within the trained lead, so their daylight half-hours take the climatology
      quantiles. With no usable run in the 14 runs read, every daylight half-hour takes the
      climatology quantiles, the rows' ``nwp_init_time`` is null, and ``day_run_missing`` says so.
      Either way the forecast is written, and today's partition checks in.
    - The run used is incomplete (fewer members, a missing lead, a short run, a missing cell, or a
      null, NaN, or infinite weather value), judged cell by cell: the forecast uses the values
      present and the asset reports ``day_run_incomplete``, naming the faults.
    - A daylight half-hour within the run's trained lead has a null or non-finite input: that
      half-hour takes the climatology quantiles, and the asset reports ``climatology_rows`` with the
      count per time series.
    - The day's run falls two or more months after the bundle's refit month, or one month after it
      and past the 7th of the month: the asset forecasts with the old bundle and reports
      ``bundle_stale``.

    ``n_climatology_rows`` and ``n_daylight_rows`` in the output metadata give the count of
    daylight half-hours filled from the climatology table, and of daylight half-hours in all.

    A passing storage fault in the ``nwp`` read or in the write is retried every 30 minutes, up to
    ``MAX_RETRIES`` (8) times in all, with a Sentry warning on the first retry. A backfill of a
    partition whose 00Z run is more than 36 hours old does not retry, and sends no check-in.

    A bundle that is missing or has an unknown format version, component kind, quantile level, or
    input column raises, because that is a deployment fault of ours. So does a partition whose
    12:00 UTC origin is before the bundle's ``refit_time_utc``, because the bundle was trained on
    the readings that forecast would cover. A backfill reads the ENS runs initialised up to its own
    day, so it sees the weather the live forecast saw, unless a run that was missing on the day has
    landed since.
    """
    settings = Settings()
    nwp_init_time = partition_nwp_init_time(context.partition_key)
    bundle = load_bundle(Path(settings.solar_bundle_path))
    refuse_a_forecast_before_the_refit_time(
        asset_name=ASSET_NAME,
        refit_month=bundle.refit_month,
        refit_time_utc=bundle.refit_time_utc,
        partition_key=context.partition_key,
    )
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
    weather_init_time = choose_weather_run(native)
    matrix = build_inputs(
        native=native,
        bundle=bundle,
        weather_init_time=weather_init_time,
        nwp_init_time=nwp_init_time,
    )
    weather_to_power = weather_to_power_quantiles(bundle=bundle, matrix=matrix)
    calibrated = calibrate(bundle=bundle, matrix=matrix, weather_to_power=weather_to_power.mean)
    assembled = assemble(bundle=bundle, matrix=matrix, quantiles=calibrated.mean)
    n_climatology_rows = int(assembled["from_climatology"].sum())
    _guarded_reports(
        context=context,
        settings=settings,
        bundle=bundle,
        native=native,
        matrix=matrix,
        assembled=assembled,
        nwp_init_time=nwp_init_time,
        weather_init_time=weather_init_time,
    )
    rows = contract_rows(
        assembled=assembled,
        bundle=bundle,
        nwp_init_time=nwp_init_time,
        weather_init_time=weather_init_time,
    )
    write_forecast(
        context=context,
        settings=settings,
        asset_name=ASSET_NAME,
        experiment_name=EXPERIMENT_NAME,
        monitor_slug=SOLAR_FORECAST_MONITOR_SLUG,
        rows=rows,
        nwp_init_time=nwp_init_time,
    )
    return MaterializeResult(
        metadata={
            "nwp_init_time": "none" if weather_init_time is None else str(weather_init_time),
            "power_fcst_init_time": str(rows["power_fcst_init_time"][0]),
            "n_rows": rows.height,
            "n_time_series": rows["time_series_id"].n_unique(),
            "model_release": bundle.model_release,
            "research_commit": bundle.research_commit,
            "refit_month": bundle.refit_month,
            "n_climatology_rows": n_climatology_rows,
            "n_daylight_rows": int(matrix.rows["daylight"].sum()),
        }
    )


def _guarded_reports(
    *,
    context: AssetExecutionContext,
    settings: Settings,
    bundle: SolarBundle,
    native: pl.DataFrame,
    matrix: InputMatrix,
    assembled: pl.DataFrame,
    nwp_init_time: datetime,
    weather_init_time: datetime | None,
) -> None:
    """Send every degradation report, each under `guarded`, so none can stop the forecast."""
    guarded(
        context=context,
        asset_name=ASSET_NAME,
        what="report the missing day's run",
        report=lambda: _report_day_run_missing(
            context=context,
            settings=settings,
            nwp_init_time=nwp_init_time,
            weather_init_time=weather_init_time,
            n_beyond_the_run=climatology_rows_beyond_the_trained_lead(
                matrix=matrix, assembled=assembled, bundle=bundle
            ),
        ),
    )
    guarded(
        context=context,
        asset_name=ASSET_NAME,
        what="report the incomplete run",
        report=lambda: _report_incomplete_run(
            context=context,
            settings=settings,
            bundle=bundle,
            native=native,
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
    guarded(
        context=context,
        asset_name=ASSET_NAME,
        what="report the climatology rows within the trained lead",
        report=lambda: _report_climatology_rows(
            context=context,
            settings=settings,
            unexplained=climatology_rows_within_the_trained_lead(
                matrix=matrix, assembled=assembled, bundle=bundle
            ),
            nwp_init_time=nwp_init_time,
            weather_init_time=weather_init_time,
        ),
    )
