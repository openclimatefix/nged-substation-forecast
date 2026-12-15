"""Dagster schedules and sensors for the NGED Substation Forecast project."""

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Final

from dagster import (
    AssetKey,
    AssetRecordsFilter,
    AssetSelection,
    DagsterInstance,
    EventLogRecord,
    RunRequest,
    ScheduleDefinition,
    ScheduleEvaluationContext,
    SensorDefinition,
    SensorEvaluationContext,
    SkipReason,
    define_asset_job,
    schedule,
    sensor,
)

from nged_substation_forecast._sentry import sentry_capture_failure
from nged_substation_forecast.defs._live_forecast import partition_nwp_init_time
from nged_substation_forecast.defs.forecasters import LIVE_FORECASTERS, LiveForecaster

# Define a job that targets the power_time_series_and_metadata asset and the clean_nged_power_data
# asset that cleans its output
power_time_series_and_metadata_job = define_asset_job(
    name="power_time_series_and_metadata_job",
    selection=AssetSelection.assets("power_time_series_and_metadata", "clean_nged_power_data"),
    hooks={sentry_capture_failure},
    description=(
        "Pull the latest NGED telemetry from S3 into the power_time_series Delta table, upsert"
        " the substation metadata parquet, then rebuild the cleaned_power_time_series Delta table"
        " if new telemetry arrived. Runs hourly at :55."
    ),
)

power_time_series_and_metadata_schedule = ScheduleDefinition(
    name="power_time_series_and_metadata_schedule",
    job=power_time_series_and_metadata_job,
    cron_schedule="55 * * * *",
    description=(
        "Fires at :55 past every hour. Nothing downstream waits on this job's run status: an"
        " asset that reads the cleaned telemetry runs on its own schedule against whatever"
        " cleaned telemetry is already on disk, so a missed or late pull never holds it back."
    ),
)
"""Fires at :55 past every hour, so this hour's pull has landed, and been cleaned by
``clean_nged_power_data``, a few minutes before the top of the hour.

No downstream job waits on this job's run status, so a failed or late pull never holds back an
asset that reads the cleaned telemetry. Rule: "never make one production job's run status a
precondition for another's" —
<https://openclimatefix.github.io/nged-substation-forecast/design-philosophy/inherent-stability/#the-rules>.
The principle in full, with the trade it makes:
<https://openclimatefix.github.io/nged-substation-forecast/design-philosophy/design-principles/#14-production-jobs-are-coupled-through-data-at-rest-never-through-run-status>."""

ecmwf_ens_job = define_asset_job(
    "ecmwf_ens_job",
    selection=AssetSelection.assets("ecmwf_ens"),
    hooks={sentry_capture_failure},
    description=(
        "Download the day's ECMWF ENS NWP run and write it to the nwp Delta table, replacing"
        " that (nwp_model_id, init_time) partition. Runs daily at 10:30 UTC; see"
        " ecmwf_ens_schedule for the retry behaviour when the run is not yet published."
    ),
)


@schedule(job=ecmwf_ens_job, cron_schedule="30 10 * * *", execution_timezone="UTC")
def ecmwf_ens_schedule(context: ScheduleEvaluationContext) -> RunRequest:
    """Materialise today's ``ecmwf_ens`` partition daily at 10:30 UTC.

    10:30 UTC is a safety margin past the 00Z run's usual arrival on ECMWF's bucket and
    Dynamical.org's publication (08:05 to 08:20 UTC on a normal day). ``ecmwf_ens_partitions``'
    ``end_offset=1`` means today's partition key already exists by this point. A run isn't usable
    yet when it is absent from the catalog, when whole (member, lead time) slices of an
    instantaneous variable are still empty, or when a de-accumulated variable is still wholly
    empty. The same retry covers a failed fetch of the catalog itself. ``ecmwf_ens`` then retries
    every 30 minutes, up to 8 times (``NwpRunNotYetAvailable`` / ``NwpVariableWhollyMissing`` /
    ``NwpCatalogUnreachable`` → ``RetryRequested`` in ``defs/assets.py``), rather than failing
    outright. Any other error still
    fails immediately, and so do the four retried failures for a run initialised more than 36 hours
    ago, which a backfill, or a catch-up tick more than about 25 hours late, can request. Retrying
    is right because Dynamical.org publishes each run as roughly 40 separate commits over about 15
    minutes, so a run can be readable while a variable whose commit has not landed yet still reads
    as empty — that is a run mid-publication, not a broken one.

    Further reading:
    <https://openclimatefix.github.io/nged-substation-forecast/architecture/ecmwf-ens-known-issues/#an-empty-slice-or-a-wholly-missing-variable-is-retried-not-failed-outright>
    — why an unfinished run is retried rather than failed.
    """
    return RunRequest(partition_key=context.scheduled_execution_time.strftime("%Y-%m-%d"))


def _latest_materialization(
    *, instance: DagsterInstance, asset_name: str, partition_key: str
) -> EventLogRecord | None:
    """Return the latest materialisation record of one partition of an asset, or `None`."""
    result = instance.fetch_materializations(
        AssetRecordsFilter(asset_key=AssetKey(asset_name), asset_partitions=[partition_key]),
        limit=1,
    )
    return result.records[0] if result.records else None


def _forecast_used_the_day_run(*, forecast: EventLogRecord, partition_key: str) -> bool:
    """Return whether a forecast's materialisation records the partition's own 00Z run."""
    materialization = forecast.asset_materialization
    used = None if materialization is None else materialization.metadata.get("nwp_init_time")
    return used is not None and used.value == str(partition_nwp_init_time(partition_key))


def _rerun_on_the_day_run(
    *, context: SensorEvaluationContext, asset_name: str
) -> RunRequest | SkipReason:
    """Request one rerun of today's partition of a live forecast asset once the day's run lands.

    The rerun cannot loop: a forecast run never materialises ``ecmwf_ens``, so a rerun that again
    finds the day's run unusable creates no new ``ecmwf_ens`` record and repeats the used run key.
    A later repair of the download is a new ``ecmwf_ens`` materialisation, so it can trigger one
    more rerun. The sensor never reruns a past partition: an operator materialises a past partition
    by hand. A failed tick shows on the sensor's page, and the next tick tries again.

    Args:
        context: The sensor's context, for the Dagster instance.
        asset_name: The live forecast asset.

    Returns:
        A run request for today's partition, or the reason for skipping.
    """
    today = datetime.now(UTC).strftime("%Y-%m-%d")
    forecast = _latest_materialization(
        instance=context.instance, asset_name=asset_name, partition_key=today
    )
    if forecast is None:
        return SkipReason(f"No forecast of the {today} partition has been written yet.")
    if _forecast_used_the_day_run(forecast=forecast, partition_key=today):
        return SkipReason(f"The {today} forecast already used the day's ENS run.")
    download = _latest_materialization(
        instance=context.instance, asset_name="ecmwf_ens", partition_key=today
    )
    if download is None:
        return SkipReason(f"ecmwf_ens has not materialised the {today} partition yet.")
    return RunRequest(partition_key=today, run_key=f"rerun-{today}-{download.storage_id}")


def _rerun_description(asset_name: str) -> str:
    """Return the operator's summary of a rerun sensor, which ``@sensor`` takes as an argument."""
    return (
        f"Every 10 minutes, for today's partition only: when the latest {asset_name}"
        " materialisation was written without the day's 00Z ENS run (its nwp_init_time metadata"
        " names an older run, or 'none' when no run was usable) and ecmwf_ens has materialised"
        " today's partition, request one rerun of today's forecast. The run key carries the"
        " ecmwf_ens record's storage id, so each ecmwf_ens materialisation triggers at most one"
        " rerun. The rerun replaces only today's rows and sends a second Sentry check-in. The"
        " sensor reads only Dagster's event log, and starts stopped."
    )


LIVE_FORECAST_CRON_SCHEDULE: Final[str] = "0 12 * * *"
"""The live forecasts' origin is 12:00 UTC, and by then ``ecmwf_ens_schedule`` (10:30 UTC) has
normally written the day's 00Z run."""


@dataclass(frozen=True)
class LiveForecastWiring:
    """The schedule and rerun sensor of one live forecast asset."""

    schedule: ScheduleDefinition
    rerun_sensor: SensorDefinition | None
    """`None` for a forecaster that reads no weather, which has no day's run to wait for."""


def live_forecast_wiring(entry: LiveForecaster) -> LiveForecastWiring:
    """Return the job, the 12:00 UTC schedule, and the rerun sensor of a live forecast asset.

    The names are explicit (``<asset>_job``, ``<asset>_schedule``, and
    ``rerun_<asset>_on_the_day_run``), because Dagster keys run history and sensor cursors by name.

    Args:
        entry: The forecaster, whose asset the job materialises.

    Returns:
        The wiring, with a rerun sensor when the asset depends on ``ecmwf_ens``.
    """
    asset_name = entry.asset_name
    job = define_asset_job(
        f"{asset_name}_job",
        selection=AssetSelection.assets(asset_name),
        hooks={sentry_capture_failure},
        description=entry.job_description,
    )

    @schedule(
        name=f"{asset_name}_schedule",
        job=job,
        cron_schedule=LIVE_FORECAST_CRON_SCHEDULE,
        execution_timezone="UTC",
        description=(
            f"Materialise today's {asset_name} partition daily at 12:00 UTC. The forecast's origin"
            " is 12:00 UTC, and by then ecmwf_ens_schedule (10:30 UTC) has normally written the"
            " day's 00Z run."
        ),
    )
    def forecast_schedule(context: ScheduleEvaluationContext) -> RunRequest:
        return RunRequest(partition_key=context.scheduled_execution_time.strftime("%Y-%m-%d"))

    if not entry.reads_weather:
        return LiveForecastWiring(schedule=forecast_schedule, rerun_sensor=None)

    @sensor(
        name=f"rerun_{asset_name}_on_the_day_run",
        job=job,
        minimum_interval_seconds=600,
        description=_rerun_description(asset_name),
    )
    def rerun_sensor(context: SensorEvaluationContext) -> RunRequest | SkipReason:
        return _rerun_on_the_day_run(context=context, asset_name=asset_name)

    return LiveForecastWiring(schedule=forecast_schedule, rerun_sensor=rerun_sensor)


LIVE_FORECAST_WIRING: Final[dict[str, LiveForecastWiring]] = {
    entry.asset_name: live_forecast_wiring(entry) for entry in LIVE_FORECASTERS
}
"""The wiring of every live forecast asset, by asset name."""
