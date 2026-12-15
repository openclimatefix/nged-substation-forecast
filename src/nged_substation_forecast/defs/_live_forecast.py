"""Helpers the generic live forecast asset uses: the reads, retries, reports, and the write.

Every live forecast asset forecasts 14 days from the day's 00Z ECMWF ensemble (ENS) run at a 12:00
UTC origin, reads the `nwp` table in its sites' H3 cells, retries a passing storage fault, and
writes to `power_forecasts`. Each helper takes the asset's name, so the Sentry tag of every report
and retry names the asset at fault.
"""

from collections.abc import Callable, Collection
from datetime import UTC, datetime, timedelta
from typing import Final

import patito as pt
import polars as pl
from contracts.power_schemas import PowerForecast
from contracts.settings import Settings
from contracts.typing_utils import typeddict_to_dict
from contracts.uri import if_local_path_then_make_parent_dir
from contracts.weather_schemas import NwpModelId
from dagster import (
    AssetExecutionContext,
    DagsterExecutionInterruptedError,
    Failure,
    RetryRequested,
)
from delta_store.power_forecasts import write_power_forecasts
from deltalake.exceptions import (
    CommitFailedError,
    DeltaError,
    DeltaProtocolError,
    SchemaMismatchError,
)
from forecaster_common.bundle import BundleRelease
from forecaster_common.delivery import FORECAST_INIT_HOUR_UTC
from forecaster_common.served import WeatherNeeds
from nged_data.storage import scan_cleaned_power

from nged_substation_forecast._sentry import (
    report_asset_degradation,
    report_asset_retry,
    send_forecast_checkin,
)
from nged_substation_forecast.defs.assets import _is_too_old_to_retry
from nged_substation_forecast.defs.forecasters import LiveForecaster

MAX_RETRIES: Final[int] = 8
"""Retries of a passing storage fault, `RETRY_DELAY_SECONDS` apart, so the last attempt starts at
about 16:00 UTC, an hour before the Sentry cron monitors alarm at 17:00 UTC."""

RETRY_DELAY_SECONDS: Final[int] = 1800

STALE_GRACE_DAYS: Final[int] = 7
"""Days into the month after the refit month during which the previous bundle is not yet stale.

The month's refit trains on ERA5, which publishes about 5 days late, so the new bundle cannot exist
before about the 6th of the month."""

ENS_MODEL_ID: Final[str] = NwpModelId.ECMWF_ENS_0_25_degree.name

TRANSIENT_READ_ERRORS: Final[tuple[type[Exception], ...]] = (OSError, DeltaError)
"""Errors of a Delta read that the assets retry, within `MAX_RETRIES`, as a passing fault.

delta-rs raises an object-store failure as `OSError` and a failure to read the Delta log as
`DeltaError`. `SchemaMismatchError` and `DeltaProtocolError` subclass `DeltaError` but describe the
table's structure, which waiting does not change, so `retry_transient_io` never retries them."""

TRANSIENT_WRITE_ERRORS: Final[tuple[type[Exception], ...]] = (OSError, CommitFailedError)
"""Errors of a forecast's Delta write that the assets retry, within `MAX_RETRIES`.

A generic `DeltaError` on the write is left out, because delta-rs raises it for rows that fail the
replace predicate, which is our bug."""

_NEVER_RETRIED: Final[tuple[type[Exception], ...]] = (SchemaMismatchError, DeltaProtocolError)


def partition_nwp_init_time(partition_key: str) -> datetime:
    """Return the 00Z ENS run of an `ecmwf_ens_partitions` key (`YYYY-MM-DD`)."""
    return datetime.strptime(partition_key, "%Y-%m-%d").replace(tzinfo=UTC)


def read_native_nwp(
    *, settings: Settings, needs: WeatherNeeds, nwp_init_time: datetime
) -> pl.DataFrame:
    """Return the native ENS rows of the day's run and the older runs, in the sites' cells.

    Args:
        settings: The settings naming the `nwp` table.
        needs: The cells and weather columns to read, and how many days of older runs.
        nwp_init_time: The day's 00Z run.

    Returns:
        The `nwp` table's `h3_index`, `init_time`, `ensemble_member`, `valid_time`, and
        `needs.columns`, for runs initialised from `needs.oldest_run_days` days before
        `nwp_init_time` up to `nwp_init_time`. Runs initialised later, which a backfill can see,
        are left out.
    """
    oldest_init_time = nwp_init_time - timedelta(days=needs.oldest_run_days)
    return (
        pl.scan_delta(
            settings.nwp_data_path, storage_options=typeddict_to_dict(settings.storage_options)
        )
        .filter(
            pl.col("nwp_model_id") == ENS_MODEL_ID,
            pl.col("init_time").is_between(oldest_init_time, nwp_init_time),
            pl.col("h3_index").is_in(list(needs.cells)),
        )
        .select("h3_index", "init_time", "ensemble_member", "valid_time", *needs.columns)
        .collect()
    )


def read_cleaned_power(
    *,
    settings: Settings,
    time_series_ids: Collection[int],
    window: tuple[datetime, datetime],
) -> pl.DataFrame:
    """Return the cleaned readings of some series in a window `(lo, hi]`.

    Args:
        settings: The settings naming the `cleaned_power_time_series` table.
        time_series_ids: The series to read.
        window: The window of `time`, excluding the lower bound and including the upper bound.

    Returns:
        `time_series_id` (Int32), `time` (Datetime, UTC), and `power` (Float32).
    """
    lo, hi = window
    return (
        scan_cleaned_power(
            delta_path=settings.cleaned_power_time_series_data_path,
            storage_options=settings.storage_options,
        )
        .filter(
            pl.col("time_series_id").is_in(list(time_series_ids)),
            pl.col("time") > lo,
            pl.col("time") <= hi,
        )
        .collect()
    )


def guarded(
    *, context: AssetExecutionContext, asset_name: str, what: str, report: Callable[[], None]
) -> None:
    """Run one warning report under a catch-all, so a bug in it cannot fail the forecast.

    Rule 7 of the inherent-stability rules puts every warning path under a catch-all, so a bug in
    a probe degrades the report rather than failing the forecast:
    <https://openclimatefix.github.io/nged-substation-forecast/design-philosophy/inherent-stability/#the-rules>.

    Args:
        context: The asset's context, for its log.
        asset_name: The asset, named in the Sentry tag of a failing report.
        what: What the report does, completing "Could not ...".
        report: The report.
    """
    try:
        report()
    except BaseException as exc:
        if isinstance(exc, KeyboardInterrupt | SystemExit | DagsterExecutionInterruptedError):
            raise  # A cancelled run must cancel.
        # No fingerprint: this exception was caught, so it carries the stack trace Sentry groups on.
        context.log.exception(f"Could not {what}")
        report_asset_degradation(asset_name=asset_name, exc=exc)


def months_past_refit(*, refit_month: str, nwp_init_time: datetime) -> int:
    """Return how many calendar months the day's run falls after a bundle's refit month (`YYYY-MM`).

    Under monthly refits the value is 0 once the month's bundle is installed, and 1 on the days of
    the month before that.
    """
    refit = datetime.strptime(refit_month, "%Y-%m").replace(tzinfo=UTC)
    return (nwp_init_time.year - refit.year) * 12 + nwp_init_time.month - refit.month


def bundle_is_stale(*, refit_month: str, nwp_init_time: datetime) -> bool:
    """Return whether a newer bundle than the one refitted in `refit_month` should exist by now.

    The bundle is stale two or more months after its refit month, and one month after it once the
    run's day of the month passes `STALE_GRACE_DAYS`.
    """
    months = months_past_refit(refit_month=refit_month, nwp_init_time=nwp_init_time)
    return months > 1 or (months == 1 and nwp_init_time.day > STALE_GRACE_DAYS)


def stale_bundle_message(*, release: BundleRelease, nwp_init_time: datetime) -> str | None:
    """Return the `bundle_stale` message when the bundle is stale, otherwise `None`.

    Args:
        release: The bundle's release, whose refit month is named in the message.
        nwp_init_time: The day's 00Z run.

    Returns:
        The message, or `None` when the bundle is not stale.
    """
    if not bundle_is_stale(refit_month=release.refit_month, nwp_init_time=nwp_init_time):
        return None
    months = months_past_refit(refit_month=release.refit_month, nwp_init_time=nwp_init_time)
    return (
        f"forecast the {nwp_init_time.date().isoformat()} 00Z ENS run with the"
        f" {release.refit_month} bundle, {months} month(s) after its refit month, by when the next"
        " monthly bundle should exist. The forecast used the old bundle; deploy the current"
        " month's bundle."
    )


def report_degradation(
    *, entry: LiveForecaster, kind: str, message: str, settings: Settings
) -> None:
    """Send one synthesised degradation to Sentry, grouped per kind and per environment."""
    report_asset_degradation(
        asset_name=entry.asset_name,
        exc=RuntimeError(message),
        fingerprint=[entry.degraded_fingerprint, kind, settings.sentry_environment],
    )


def release_metadata(release: BundleRelease) -> dict[str, str | int]:
    """Return the run metadata that names the bundle's release."""
    return {
        "model_release": release.model_release,
        "research_commit": release.research_commit,
        "refit_month": release.refit_month,
    }


def refuse_a_forecast_before_the_refit_time(
    *, asset_name: str, release: BundleRelease, partition_key: str
) -> None:
    """Raise `Failure` when the partition's 12:00 UTC origin is before the bundle's refit time.

    The refit trained on rows whose origin is at or before `refit_time_utc`, so the bundle was
    trained on the very readings that a forecast from an earlier origin predicts.

    Args:
        asset_name: The asset, named in the failure.
        release: The bundle's release, whose refit month is named in the failure and whose
            `refit_time_utc` is the look-ahead boundary.
        partition_key: The partition to forecast.

    Raises:
        Failure: If the partition's origin is before `release.refit_time_utc`.
    """
    origin = partition_nwp_init_time(partition_key) + timedelta(hours=FORECAST_INIT_HOUR_UTC)
    if origin < release.refit_time_utc:
        raise Failure(
            description=(
                f"{asset_name} refuses partition {partition_key}, because its 12:00 UTC origin is"
                f" before the deployed bundle's refit time {release.refit_time_utc.isoformat()}"
                f" (refit month {release.refit_month}), so the bundle was trained on the readings"
                " it would forecast. Backfill that day with a bundle refitted before it."
            )
        )


def retry_transient_io[T](
    *,
    context: AssetExecutionContext,
    asset_name: str,
    nwp_init_time: datetime,
    what: str,
    retried: tuple[type[Exception], ...],
    call: Callable[[], T],
) -> T:
    """Return `call()`, or request a retry when it raises one of the `retried` errors.

    Every read and the write share `MAX_RETRIES` and `RETRY_DELAY_SECONDS`, and the first attempt
    sends the run's one `retrying_asset` warning. When the day's 00Z run is more than 36 hours old,
    or the attempt is the last, the error is raised instead, so the failure hook reports it.

    Args:
        context: The asset's context, for its retry number and its log.
        asset_name: The asset, named in the Sentry tag of the warning.
        nwp_init_time: The day's 00Z run, which decides whether a retry is worth waiting for.
        what: What `call` does, completing "Could not ...".
        retried: The error types to retry.
        call: The read or the write.

    Returns:
        What `call` returns.

    Raises:
        RetryRequested: When `call` raised a `retried` error and a retry is left.
    """
    try:
        return call()
    except _NEVER_RETRIED:
        raise
    except retried as error:
        too_old = _is_too_old_to_retry(nwp_init_time=nwp_init_time, now=datetime.now(UTC))
        if too_old or context.retry_number >= MAX_RETRIES:
            raise
        if context.retry_number == 0:
            report_asset_retry(asset_name=asset_name, exc=error)
        context.log.warning(
            f"Could not {what}: {error!r}. Requesting a retry in {RETRY_DELAY_SECONDS} s."
        )
        raise RetryRequested(
            max_retries=MAX_RETRIES, seconds_to_wait=RETRY_DELAY_SECONDS
        ) from error


def write_forecast(
    *,
    context: AssetExecutionContext,
    settings: Settings,
    asset_name: str,
    experiment_name: str,
    monitor_slug: str,
    rows: pt.DataFrame[PowerForecast],
    nwp_init_time: datetime,
) -> None:
    """Write a forecast to `power_forecasts`, retried, then check in if the partition is today.

    Args:
        context: The asset's context, for its retry number and its log.
        settings: The settings naming the `power_forecasts` table and the Sentry monitors.
        asset_name: The asset, named in the Sentry tag of a retry warning.
        experiment_name: The rows' `experiment_name`, whose `"live"` partition the write replaces.
        monitor_slug: The Sentry cron monitor the asset checks in to.
        rows: The forecast, all at one `power_fcst_init_time`.
        nwp_init_time: The day's 00Z run.
    """
    power_fcst_init_time = rows["power_fcst_init_time"][0]
    if_local_path_then_make_parent_dir(settings.power_forecasts_data_path)
    # The write replaces this `power_fcst_init_time`'s rows in one commit, so a retried write
    # leaves the same rows as one write.
    retry_transient_io(
        context=context,
        asset_name=asset_name,
        nwp_init_time=nwp_init_time,
        what="write the forecast to power_forecasts",
        retried=TRANSIENT_WRITE_ERRORS,
        call=lambda: write_power_forecasts(
            rows,
            settings.power_forecasts_data_path,
            replace_partition=(experiment_name, "live"),
            replace_predicate_extra=f"power_fcst_init_time = '{power_fcst_init_time.isoformat()}'",
            storage_options=settings.storage_options,
        ),
    )
    # The check-in says "the live service is alive today", so a backfill of a past day sends none.
    if nwp_init_time.date() == datetime.now(UTC).date():
        send_forecast_checkin(settings, monitor_slug)
