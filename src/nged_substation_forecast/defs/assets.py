"""The ingestion Dagster assets.

NGED telemetry and metadata, the H3 grid weights, and the daily-partitioned ECMWF ENS download.
"""

from abc import ABC, abstractmethod
from datetime import UTC, datetime, timedelta
from typing import Any, Final, Self

import patito as pt
import polars as pl
from contracts.geo_schemas import H3GridWeights
from contracts.power_schemas import PowerTimeSeries, TimeSeriesMetadata
from contracts.settings import Settings
from contracts.typing_utils import typeddict_to_dict
from contracts.uri import ObjectStoreOptions, if_local_path_then_make_parent_dir
from contracts.weather_schemas import (
    ECMWF_ENS_H3_RESOLUTION,
    Nwp,
    NwpQualityReport,
    NwpRunCompletenessReport,
    NwpVariableWhollyMissing,
    assess_nwp_quality,
    assess_nwp_run_completeness,
)
from dagster import (
    AssetCheckResult,
    AssetCheckSeverity,
    AssetCheckSpec,
    AssetExecutionContext,
    DagsterExecutionInterruptedError,
    DailyPartitionsDefinition,
    MaterializeResult,
    MetadataValue,
    RetryRequested,
    TableColumn,
    TableMetadataValue,
    TableRecord,
    TableSchema,
    asset,
)
from delta_store.nwp import write_nwp
from delta_store.power_time_series import write_power_time_series
from deltalake import DeltaTable
from dynamical_data.ecmwf_ens.convert_to_polars import (
    convert_nwp_xarray_dataset_to_polars_dataframe,
)
from dynamical_data.ecmwf_ens.download import (
    NwpCatalogUnreachable,
    NwpRunNotYetAvailable,
    download_ecmwf_ens_data,
    instantaneous_vars_to_check,
    open_ecmwf_ens_run,
    raise_if_instantaneous_slices_empty,
)
from dynamical_data.ecmwf_ens.upstream_nulls import (
    UpstreamNullRate,
    assess_upstream_grid_point_nulls,
)
from geo.great_britain.load import load_gb_boundary
from geo.h3 import compute_h3_grid_weights_for_boundary
from nged_data.storage import (
    DownloadedFilesError,
    NgedFileParseError,
    UpsertMetadataStats,
    _ProcessedFileListing,
    download_and_parse_files,
    list_timeseries_json_files,
    read_downloaded_files,
    select_files_not_yet_downloaded,
    select_new_rows,
    upsert_metadata,
    write_downloaded_files,
)
from pydantic import BaseModel, field_validator

from nged_substation_forecast._sentry import (
    report_asset_degradation,
    report_asset_retry,
    report_check_degradation,
)
from nged_substation_forecast.defs._tags import PRODUCTION_LAYER_TAGS

_POWER_INGEST_MAX_RETRIES: Final[int] = 2
"""How many times to retry the NGED S3 read before letting the hourly ingest fail.

Deliberately small. The retry exists only to stop a transient object-store error from reporting a
fault that has already fixed itself; the data is never at risk, because this asset is unpartitioned,
records a file as downloaded only after its rows have landed, and the next hourly run downloads
whatever this one missed. A longer budget would buy nothing the next hour does not already buy, and
each retry re-runs the whole listing, download and parse — which at V2 scale costs far more than the
delay does. A persistent outage still fails after the budget and still reports."""

_POWER_INGEST_RETRY_DELAY_SECONDS: Final[int] = 2
"""How long to wait between retries of a transient NGED S3 failure."""


def _write_downloaded_files_or_degrade(
    context: AssetExecutionContext,
    list_of_downloaded_files_path: str,
    listing: pt.DataFrame[_ProcessedFileListing],
    storage_options: ObjectStoreOptions | None,
) -> None:
    """Write the downloaded-files list, reporting a failure instead of raising it."""
    try:
        write_downloaded_files(
            list_of_downloaded_files_path=list_of_downloaded_files_path,
            listing=listing,
            storage_options=storage_options,
        )
    except BaseException as exc:
        if isinstance(exc, KeyboardInterrupt | SystemExit | DagsterExecutionInterruptedError):
            raise  # A cancelled run must cancel.
        context.log.exception(
            f"Could not write the downloaded-files list at {list_of_downloaded_files_path}"
        )
        # A distinct fingerprint, because this event shares the `degraded_asset` tag with the
        # metadata upsert's, and a message naming the path, so the alert says which file failed.
        reported = RuntimeError(
            f"Could not write the downloaded-files list at {list_of_downloaded_files_path}: {exc!r}"
        )
        reported.__cause__ = exc
        report_asset_degradation(
            asset_name="power_time_series_and_metadata",
            exc=reported,
            fingerprint=["downloaded_files_write_failed"],
        )


@asset(
    tags=PRODUCTION_LAYER_TAGS,
    # `pool="NGED_INGEST"` stops two runs of this asset overlapping once the Dagster instance gives
    # the pool a limit of 1 with `dagster instance concurrency set NGED_INGEST 1`. The limit is set
    # that way because `dagster.yaml` takes only a default limit for every pool. Two overlapping
    # runs would each compare their rows with the same snapshot of the `power_time_series` table
    # and both append them. The duplicate rows would then make `clean_nged_power_data` fail its
    # `(time_series_id, time)` uniqueness check every hour after. The pool queues the later run
    # behind the earlier one. See:
    # https://docs.dagster.io/guides/operate/managing-concurrency/concurrency-pools
    pool="NGED_INGEST",
)
def power_time_series_and_metadata(context: AssetExecutionContext) -> None:
    """Ingests raw telemetry and metadata from NGED S3 into our local storage.

    This asset is the entry point for NGED data into the pipeline. It downloads each file in NGED's
    external S3 bucket once, appends the new readings to the local ``PowerTimeSeries`` Delta table,
    and upserts the latest substation metadata parquet. The metadata of a series comes from its
    newest file, including a series that has stopped reporting, so the metadata parquet holds
    the text of NGED's current ``Notes`` field for it. Nothing cleans this data further:
    ``eligible_time_series``, ``effective_capacity``, ``trained_cv_model``, and
    ``cv_power_forecasts`` in ``defs/cv_assets.py`` all read the Delta table this asset writes
    directly.

    The stored timestamps are not always NGED's own, and an operator rebuilding this table has to
    know that. NGED's feed stamped every reading half an hour late until
    ``POWER_TIMESTAMPS_CORRECTED_BEFORE``, and has stamped every reading correctly since. A reading
    stamped before that instant is therefore stored 30 minutes earlier than NGED stamped the
    reading. The late readings have not been republished with corrected timestamps. Should NGED ever
    republish them, ``correct_late_timestamps`` must be removed before the next rebuild, or the
    ingest will move readings NGED has already realigned, putting them 30 minutes early.

    The stored power values are not always NGED's own either. NGED's feed carried the wrong sign for
    series 28 until its sign-change time, 08:30 UTC on 25 November 2026, the ``endTime`` of the
    first reading NGED stored with the correct sign (``POWER_SIGN_CORRECTED_BEFORE`` lists it). The
    ingest negates every series 28 reading stamped before that time. Should NGED republish those
    readings with the correct sign, the entry for series 28 must be removed before the next
    rebuild, or the ingest will negate readings NGED has already corrected. The
    ``power_sign_repair_matches_expected_readings`` check warns when series 28's stored readings
    around its sign-change time differ from the correctly signed readings.

    WHAT IS DOWNLOADED. The downloaded-files list (``list_of_downloaded_files.parquet``, beside the
    metadata parquet) holds the path and ``LastModified`` of every file in the bucket listing that
    the previous run processed in full. Each run lists the bucket and downloads only the files
    whose ``(path, LastModified)`` the list lacks, so a late file, a back-filled file, and a
    rewritten file are each downloaded once. The run writes the whole listing as the new list last,
    after the readings have landed. A crash before that write makes the next run download the same
    files again, and ``select_new_rows`` drops the repeated readings. The list counts as empty, and
    the run downloads every file in the bucket, when the list file, the ``power_time_series``
    table, or the metadata parquet does not exist. A damaged list stops the run with
    ``DownloadedFilesError``, and a malformed NGED file stops it with ``NgedFileParseError``. Both
    stalls lose no readings. The [operations
    page](https://openclimatefix.github.io/nged-substation-forecast/live_service/operations/)
    covers the first run, rebuilds, and these errors.

    Runs hourly on ``power_time_series_and_metadata_schedule``, at :55. A failed or skipped run
    leaves nothing behind to repair: the next hourly run downloads whatever this one missed. The
    ``NGED_INGEST`` pool limits the asset to one run at a time.

    WHY UNPARTITIONED? Because NGED's JSON files land at irregular, several-hours-apart intervals
    with no fixed schedule, so the start time changes every day. And because we don't want people
    to have to spin up thousands of Dagster runs (one per partition) when first backfilling. It's
    much more efficient to just check what's available on NGED's S3 bucket and append to our
    local Delta table.
    """
    settings = Settings()
    delta_path = settings.power_time_series_data_path
    metadata_path = settings.metadata_path
    list_of_downloaded_files_path = settings.list_of_downloaded_files_path
    storage_options = settings.storage_options

    # Everything that talks to NGED's bucket, or reads the downloaded-files list, sits under one
    # retry guard, so a transient object-store error costs a short wait instead of a Sentry event
    # for a fault that has already fixed itself. The guard stops here rather than wrapping the whole
    # body: a fault in the writes below is ours, and retrying it would let `select_new_rows` dedupe
    # the second attempt to a no-op and turn a real failure into a green run.
    #
    # We are deliberately keeping the code simple for now, but may move the S3 store to a Dagster
    # ConfigurableResource in the future.
    try:
        downloaded_files = read_downloaded_files(
            list_of_downloaded_files_path=list_of_downloaded_files_path,
            power_table_path=delta_path,
            metadata_path=metadata_path,
            storage_options=storage_options,
        )
        store = settings.get_nged_s3_store()
        list_of_all_json_files = list_timeseries_json_files(store)
        list_of_files_to_download = select_files_not_yet_downloaded(
            file_listing=list_of_all_json_files, downloaded_files=downloaded_files
        )

        # Log statistics to be shown in Dagster's UI.
        context.add_output_metadata(
            _FileListingSummary.make_table(
                "nged_s3_paths",
                {
                    "All JSON files on S3": list_of_all_json_files,
                    "New or changed files since the last run": list_of_files_to_download,
                },
            )
        )

        if list_of_files_to_download.is_empty():
            # An ordinary hour in which NGED published nothing new.
            context.add_output_metadata(
                UpsertMetadataStats(
                    metadata_n_new_TimeSeriesIDs=0, metadata_n_updated_TimeSeriesIDs=0
                )
            )
            return

        downloaded = download_and_parse_files(store, list_of_files_to_download)
    except DownloadedFilesError, NgedFileParseError:
        # Our own storage is damaged, or NGED sent a file we cannot parse. A retry cannot fix
        # either, so the failure must reach Sentry under its own name instead of as a bucket error.
        raise
    except BaseException as exc:
        # `BaseException` for the same reason as `checks.py::power_data_is_fresh`: obstore, delta-rs
        # and polars each define their own exception classes and a Rust panic is not an `Exception`,
        # so naming what must *propagate* is the only version that stays true as dependencies come
        # and go. That makes this deliberately liberal — a bug in our own code in here is retried
        # too, which costs the budget and then reports as it would have anyway.
        if isinstance(exc, KeyboardInterrupt | SystemExit | DagsterExecutionInterruptedError):
            raise  # A cancelled run must cancel.
        context.log.warning(f"Could not read NGED's S3 bucket, requesting a retry: {exc!r}")
        raise RetryRequested(
            max_retries=_POWER_INGEST_MAX_RETRIES,
            seconds_to_wait=_POWER_INGEST_RETRY_DELAY_SECONDS,
        ) from exc
    new_power_ts = downloaded.power_time_series

    # A series' metadata comes only from its newest file in the whole listing, and only on a run
    # that selected that file. A late or back-filled file has an old `end_time`.
    # `upsert_metadata` replaces a series wholesale, so without this filter the old file's metadata
    # would overwrite the series' current `Notes` field. The newest file of a series may have
    # been downloaded in an earlier hour, so it is found in the whole listing, not the selection.
    newest_file_of_each_series = (
        list_of_all_json_files.sort("end_time", "path").group_by("time_series_id").last()
    )
    series_ids_with_newest_file_selected = newest_file_of_each_series.filter(
        pl.col("path").is_in(list_of_files_to_download["path"].to_list())
    )["time_series_id"]
    new_metadata = pt.DataFrame(
        downloaded.metadata.filter(
            pl.col("time_series_id").is_in(series_ids_with_newest_file_selected.to_list())
        )
    ).set_model(TimeSeriesMetadata)

    if downloaded.n_implausible_power_rows_dropped > 0:
        context.log.warning(
            f"Dropped {downloaded.n_implausible_power_rows_dropped} PowerTimeSeries row(s) with a"
            " malformed `time` during ingestion (outside the plausible datetime range or not"
            " aligned to :00/:30)."
        )
    context.add_output_metadata(
        {"n_implausible_power_rows_dropped": downloaded.n_implausible_power_rows_dropped}
    )

    # Save TimeSeriesMetadata. A metadata table failure must not stop the power write below: the
    # metadata table is derived data, and the power series is not, so a metadata table fault must
    # never stall the hourly ingest. The only loss is this run's metadata change, lost until the
    # series' next file arrives, about 6 hours later. The downloaded-files list is still written
    # below, because holding it back would make every later hour download a growing backlog. The
    # full consequences:
    # https://openclimatefix.github.io/nged-substation-forecast/live_service/operations/
    try:
        upsert_metadata_stats = upsert_metadata(
            new_metadata=new_metadata, metadata_path=metadata_path, storage_options=storage_options
        )
    except BaseException as exc:
        # The same guard as the asset checks, for the same reason — see the comment in
        # `checks.py::power_data_is_fresh` for why `BaseException` and what it costs in tests.
        if isinstance(exc, KeyboardInterrupt | SystemExit | DagsterExecutionInterruptedError):
            raise  # A cancelled run must cancel.
        context.log.exception(f"Could not upsert the TimeSeriesMetadata table at {metadata_path}")
        report_asset_degradation(asset_name="power_time_series_and_metadata", exc=exc)
        upsert_metadata_stats = UpsertMetadataStats(metadata_upsert_failed=repr(exc))

    context.add_output_metadata(upsert_metadata_stats)

    # Save PowerTimeSeries:
    new_power_ts_deduped = select_new_rows(new_power_ts, delta_path, storage_options)
    if not new_power_ts_deduped.is_empty():
        if_local_path_then_make_parent_dir(delta_path)
        write_power_time_series(
            power_ts=new_power_ts_deduped, table_uri=delta_path, storage_options=storage_options
        )

    # Record the listing last, so the downloaded-files list is never ahead of the readings: a crash
    # before this write leaves the old list, and the next run downloads the unrecorded files again
    # while `select_new_rows` drops their rows. A failed write is swallowed because the rows have
    # landed, and raising would stop `clean_nged_power_data` in the same job.
    _write_downloaded_files_or_degrade(
        context=context,
        list_of_downloaded_files_path=list_of_downloaded_files_path,
        listing=list_of_all_json_files,
        storage_options=storage_options,
    )

    # Log statistics to be shown in Dagster's UI.
    context.add_output_metadata(
        _PowerTimeSeriesSummary.make_table(
            "PowerTimeSeries",
            {
                "Downloaded timeseries": new_power_ts,
                "De-duped rows appended to disk": new_power_ts_deduped,
            },
        )
    )


@asset(tags=PRODUCTION_LAYER_TAGS)
def h3_grid_weights(context: AssetExecutionContext) -> None:
    """Computes H3 grid weights for the Great Britain boundary.

    This production-layer asset calculates the fractional overlap of each H3 cell with the GB
    boundary, at H3 resolution ``ECMWF_ENS_H3_RESOLUTION`` against the 0.25-degree NWP grid. The
    result, written to ``h3_grid_weights.parquet``, is the lookup table ``ecmwf_ens`` depends on
    (``deps=["h3_grid_weights"]``) to map gridded NWP forecasts onto the H3 cells attached to
    each substation.

    Effectively one-off: re-materialise only when the GB boundary geometry or the H3 resolution
    changes, not on a recurring schedule — unlike ``ecmwf_ens`` and
    ``power_time_series_and_metadata``, it has no schedule of its own in ``defs/schedules.py``.
    """
    settings = Settings()
    boundary = load_gb_boundary()
    weights = compute_h3_grid_weights_for_boundary(
        boundary, nwp_grid_size_degrees=0.25, h3_res=ECMWF_ENS_H3_RESOLUTION
    )

    # Save to parquet
    h3_grid_weights_path = settings.h3_grid_weights_path
    if_local_path_then_make_parent_dir(h3_grid_weights_path)
    weights.write_parquet(
        h3_grid_weights_path, storage_options=typeddict_to_dict(settings.storage_options)
    )

    # Add metadata to Dagster context
    context.add_output_metadata(
        {
            "n_rows": len(weights),
            "path": h3_grid_weights_path,
        }
    )


ecmwf_ens_partitions = DailyPartitionsDefinition(
    start_date="2020-10-15", timezone="UTC", end_offset=1
)
"""One partition per day of ECMWF ENS 00Z runs, from 2020-10-15, the first run in Dynamical.org's
archive. ``end_offset=1`` makes today's key exist before its 00Z run has actually landed, matching
Dynamical's publication lag; shared with ``ecmwf_ens_job``/``ecmwf_ens_schedule`` in
``defs/schedules.py``, whose schedule requests only today's partition."""

_ECMWF_ENS_MAX_RETRIES: Final[int] = 8
"""Retries × ``_ECMWF_ENS_RETRY_DELAY_SECONDS`` ≥ 4h of coverage past the 10:30 UTC schedule
(``ecmwf_ens_schedule``), comfortably past Dynamical's typical publication time — and past the 3h25m
a measured republication took. The 4h also exceeds the 3h28m that Dynamical.org's store took to fill
on 2026-10-02, counted from an 08:30 UTC attempt. Applies to ``NwpRunNotYetAvailable`` (the run is
absent from the catalog, or an instantaneous variable has a slice that is empty at every grid
point), ``NwpVariableWhollyMissing`` (a de-accumulated variable is wholly empty), and
``NwpCatalogUnreachable`` (the catalog fetch failed on a network error or a server-side HTTP
error). A genuine bug fails immediately instead of retrying for hours.

Waiting is the right response to the first three failures because Dynamical.org publishes each 00Z
run as roughly 40 separate Icechunk commits between 08:05 and 08:20 UTC, one per worker. A run
part-way through that window is genuinely readable and genuinely incomplete: a variable whose worker
has not committed yet reads as null across every member and step. Fuller reasoning:
https://openclimatefix.github.io/nged-substation-forecast/architecture/ecmwf-ens-known-issues/#an-empty-slice-or-a-wholly-missing-variable-is-retried-not-failed-outright

"≥" rather than "≈" because two of the four failures are found after the download. A run absent
from the catalog and an unreachable catalog are found before the download, but each retry caused by
the other two failures
repeats the download and re-takes the ``ECMWF`` concurrency pool slot. One attempt measured 81s on
2026-10-06 (open 4s, download 38s, convert 39s), and an attempt that stops at the empty-slice check
takes about 42s. On a normal day the elapsed window is therefore between about 4h6m and 4h12m, and
longer when the upstream fetch is slow, because an attempt then takes minutes."""

_ECMWF_ENS_RETRY_DELAY_SECONDS: Final[int] = 1800
"""How long to wait between retries of a not-yet-published ECMWF run."""

_ECMWF_ENS_MAX_RETRY_AGE: Final[timedelta] = timedelta(hours=36)
"""An ECMWF run initialised longer ago than this limit fails at once instead of retrying.

Dynamical.org is unlikely to repair a run that is days old. Each retrying partition holds an
``ECMWF`` concurrency pool slot for about 4 hours, so a backfill over bad runs would multiply that
4-hour wait. The limit has to exceed the age a run reaches by the last retry of its scheduled
attempt, about 15 hours (the 10:30 UTC schedule plus the 4-hour ladder). The limit also lets a
manual re-run of the previous day's partition retry, though that re-run's ladder stops early, once
the run passes 36 hours. Reasoning:
https://openclimatefix.github.io/nged-substation-forecast/architecture/ecmwf-ens-known-issues/#why-only-these-four-failures-are-retried"""


def _is_too_old_to_retry(nwp_init_time: datetime, now: datetime) -> bool:
    """Whether a run initialised at ``nwp_init_time`` is too old to be worth retrying at ``now``."""
    return now - nwp_init_time > _ECMWF_ENS_MAX_RETRY_AGE


_NWP_QUALITY_CHECK_NAME: Final[str] = "nwp_has_no_unexpected_nulls"
"""Name of the per-run NWP data-quality check emitted by ``ecmwf_ens`` (see ``assess_nwp_quality``).

Computed in-asset from the frame already in memory rather than as a standalone ``@asset_check``
scanning the Delta table: the quality of a run is a property of the specific ingest we are holding,
so there is nothing to re-scan (and re-scanning the whole ~16.2B-row NWP table would hit Polars'
2**32 row-count ceiling). This differs from ``power_data_is_fresh``, whose freshness genuinely
drifts over time and so must re-read the table on a schedule."""

_NWP_QUALITY_CHECK_DESCRIPTION: Final[str] = (
    "Nulls in the de-accumulated NWP variables (precipitation and the two radiation fluxes) beyond "
    "lead-0, counted at both stages of ingest and never mixed. The `nwp_grid_point` keys count the "
    "raw 0.25 degree grid Dynamical.org sent us, before aggregation: that is the provider signal — "
    "is the feed broken, and since when? The `h3_cell` keys count the cells we store after "
    "area-weighted aggregation: that is how much the model actually lost. The aggregation "
    "renormalises each cell over the grid points that supplied a value, so it absorbs most "
    "upstream scatter, and a corrupt run can have null grid points and no null cell. The two are "
    "not comparable as rates — different units over different populations — and only this check's "
    "`passed` follows the cells. See "
    "https://openclimatefix.github.io/nged-substation-forecast/architecture/ecmwf-ens-known-issues/."
)
"""Standing explanation shown in the Dagster UI's Checks view.

The per-run ``AssetCheckResult.description`` carries that run's numbers; this says what they
mean."""

_NWP_COMPLETENESS_CHECK_NAME: Final[str] = "nwp_run_is_complete"
"""Name of the per-run NWP completeness check emitted by ``ecmwf_ens`` (see
``assess_nwp_run_completeness``).

Separate from ``nwp_has_no_unexpected_nulls`` because the two answer different questions with
different remedies: that one asks whether the rows we got are usable, this one asks whether we got
all the rows. Computed in-asset from the frame in memory, for the same reason."""

_NWP_COMPLETENESS_CHECK_DESCRIPTION: Final[str] = (
    "Whether the ingested run is the full cartesian product of 51 ensemble members, 85 native "
    "forecast steps, and as many H3 cells as the H3 grid weights say the run should cover (cells "
    "are compared by count, not by set). `Nwp.validate` cannot see a missing "
    "ensemble member or a run stopping short of the 15-day horizon — every row it does contain is "
    "well-formed — so this check compares the ingested shape against the expected one and names "
    "exactly which members and lead times are absent. WARN, never fail: an incomplete run is "
    "absent input, not malformed input, and the live forecast falling back on yesterday's run is a "
    "worse degradation than forecasting from a slightly short run today. See "
    "https://openclimatefix.github.io/nged-substation-forecast/architecture/ecmwf-ens-known-issues/."
)
"""Standing explanation shown in the Dagster UI's Checks view.

The per-run ``AssetCheckResult.description`` carries that run's numbers; this says what they
mean."""

_NWP_INSTANTANEOUS_CHECK_NAME: Final[str] = "nwp_instantaneous_variables_have_no_nulls"
"""Name of the per-run check on the instantaneous variables' raw-grid nulls.

Separate from ``nwp_has_no_unexpected_nulls`` because the two count populations whose nulls mean
opposite things, and so warrant opposite thresholds and different remedies: tolerated corruption to
read as a trend, against an anomaly to raise with Dynamical.org today."""

_NWP_INSTANTANEOUS_CHECK_DESCRIPTION: Final[str] = (
    "Nulls in the instantaneous NWP variables (temperature, dew point, the winds, the pressures, "
    "geopotential height, and total cloud cover outside the window in which Dynamical.org fills it "
    "with NaN) on the raw 0.25 degree grid Dynamical.org sent us. These are never "
    "legitimately null, so `passed` is false on a single null grid point — unlike "
    "`nwp_has_no_unexpected_nulls`, whose nulls are expected. A red result is a mail to "
    "Dynamical.org, not a re-run: the run has landed and no stored cell is affected, because the "
    "aggregation renormalises each H3 cell over the grid points that supplied a value and so "
    "absorbs scattered nulls before they reach one. That absorption is also why this check counts "
    "the raw grid: a null that does reach a cell never gets here, since `Nwp.validate` rejects "
    "the run first. A slice that is empty at every grid point never gets here either, because "
    "the asset retries the run before the conversion. See "
    "https://openclimatefix.github.io/nged-substation-forecast/architecture/ecmwf-ens-known-issues/."
)
"""Standing explanation shown in the Dagster UI's Checks view."""

_NWP_NULL_SLICES_SCHEMA: Final[TableSchema] = TableSchema(
    columns=[
        TableColumn("variable", "string"),
        TableColumn("ensemble_member", "int"),
        TableColumn("valid_time", "string"),
        TableColumn("n_null_cells", "int"),
        TableColumn("n_total_cells", "int"),
    ]
)
"""Fixed schema for the affected-slices metadata table (so an empty table still renders)."""

_UPSTREAM_PER_VARIABLE_SCHEMA: Final[TableSchema] = TableSchema(
    columns=[
        TableColumn("variable", "string"),
        TableColumn("n_null_grid_points", "int"),
        TableColumn("n_affected_slices", "int"),
        TableColumn("n_total_grid_points", "int"),
    ]
)
"""Fixed schema for the per-variable raw-grid null table (so a clean run still renders one)."""


@asset(
    tags=PRODUCTION_LAYER_TAGS,
    partitions_def=ecmwf_ens_partitions,
    deps=["h3_grid_weights"],
    check_specs=[
        AssetCheckSpec(
            name=_NWP_QUALITY_CHECK_NAME,
            asset="ecmwf_ens",
            blocking=False,
            description=_NWP_QUALITY_CHECK_DESCRIPTION,
        ),
        AssetCheckSpec(
            name=_NWP_INSTANTANEOUS_CHECK_NAME,
            asset="ecmwf_ens",
            blocking=False,
            description=_NWP_INSTANTANEOUS_CHECK_DESCRIPTION,
        ),
        AssetCheckSpec(
            name=_NWP_COMPLETENESS_CHECK_NAME,
            asset="ecmwf_ens",
            blocking=False,
            description=_NWP_COMPLETENESS_CHECK_DESCRIPTION,
        ),
    ],
    # `pool="ECMWF"` caps how many partitions of this asset run at once, in conjunction with
    # the Dagster instance configuration: `concurrency: pools: default_limit` in `dagster.yaml`,
    # or a per-pool limit set with `dagster instance concurrency set ECMWF <n>`. The deployed
    # limit is 4. See:
    # https://docs.dagster.io/guides/operate/managing-concurrency/concurrency-pools
    #
    # What the cap protects is the download, not memory: the conversion holds one
    # `(lead_time, ensemble_member)` slice at a time, and on AWS the `EcsRunLauncher` gives every
    # run its own Fargate task, so concurrent partitions never share an address space. Each
    # partition does run `download_ecmwf_ens_data`'s thread pool, though, so the fetches
    # Dynamical.org sees at once are this limit multiplied by that pool's `max_workers`, and
    # issue #276 measured 13 concurrent fetches self-contending into multi-minute stragglers.
    # The two knobs move together: if per-partition download times grow a long tail, lower
    # `max_workers` rather than treating the tail as an upstream problem.
    pool="ECMWF",
)
def ecmwf_ens(context: AssetExecutionContext) -> MaterializeResult:
    """Downloads and processes ECMWF ensemble NWP data for a specific day.

    This production-layer asset fetches the 00Z NWP run for the partition date, converts it to a
    Polars DataFrame, and writes it to the Delta table through ``delta_store.nwp.write_nwp``
    (Float32, significand-rounded), which replaces that ``(nwp_model_id, init_time)`` partition.
    Runs daily on ``ecmwf_ens_schedule``, and depends on ``h3_grid_weights`` for the grid that
    its aggregation maps onto. ``trained_cv_model`` and ``cv_power_forecasts`` in
    ``defs/cv_assets.py`` read this table for cross-validation, and ``_available_nwp_init_times``
    lists the runs it holds.

    Its ``nwp_has_no_unexpected_nulls`` check reports null counts for both the raw NWP grid and
    the stored H3 cells; that check's own description says which keys are which and why they
    differ. ``nwp_instantaneous_variables_have_no_nulls`` counts the raw grid again, over the
    variables that are never legitimately null, where a single null is worth acting on.
    ``nwp_run_is_complete`` compares the ingested shape against the 51 members and 85 forecast
    steps a whole run carries, and names the members and lead times that are absent. All three
    warn rather than block, so a degraded run is still written and still forecast from.

    A run Dynamical.org has not finished publishing is retried up to 8 times, 30 minutes apart,
    covering more than 4 hours past the 10:30 UTC schedule. The retry covers four cases: a run that
    is absent from the catalog, a catalog fetch that fails on a network error or a server-side
    HTTP error, a run with whole (member, lead time) slices of an instantaneous variable still
    empty, and a run with a de-accumulated variable still wholly empty. A
    materialisation that runs for hours and then fails is therefore this asset waiting for an
    upstream run that never arrived, not a bug. The first failed attempt that the asset will retry
    sends a Sentry warning naming the partition, so the operator learns of the fault hours before
    the last retry fails. A run initialised more than 36 hours ago is not retried at all and fails
    at once, because Dynamical.org is unlikely to repair an old run, and a backfill would otherwise
    hold a concurrency pool slot for about 4 hours per partition.
    """
    settings = Settings()
    storage_options = settings.storage_options
    partition_date_str = context.partition_key
    nwp_init_time = datetime.strptime(partition_date_str, "%Y-%m-%d").replace(tzinfo=UTC)

    # Load dependencies
    h3_grid = pt.DataFrame(
        pl.read_parquet(
            settings.h3_grid_weights_path, storage_options=typeddict_to_dict(storage_options)
        )
    ).set_model(H3GridWeights)

    # Download and convert. Four failures are retried on the ladder in _ECMWF_ENS_MAX_RETRIES. Three
    # mean "the upstream run is not ready yet": the run is absent from the catalog, an instantaneous
    # variable has a slice empty at every grid point, or a de-accumulated variable is wholly empty.
    # The fourth is a catalog fetch that failed on a network error or a server-side HTTP error.
    # Every other error fails immediately. Waiting does not heal a dtype or other structural
    # failure, and a bug of ours looks like an upstream defect, so retrying either kind of error
    # would only delay its alert by 4 hours. The reasoning and the upstream behaviour are at
    # https://openclimatefix.github.io/nged-substation-forecast/architecture/ecmwf-ens-known-issues/#an-empty-slice-or-a-wholly-missing-variable-is-retried-not-failed-outright
    try:
        ds_lazy = open_ecmwf_ens_run(nwp_init_time=nwp_init_time, h3_grid=h3_grid)
        context.log.info("Lazily opened Icechunk store.")

        ds = download_ecmwf_ens_data(ds_lazy)
        context.log.info("Downloaded Icechunk data.")

        raise_if_instantaneous_slices_empty(ds)

        nwp = convert_nwp_xarray_dataset_to_polars_dataframe(ds=ds, h3_grid=h3_grid)
    except (NwpRunNotYetAvailable, NwpVariableWhollyMissing, NwpCatalogUnreachable) as exc:
        # The note puts the partition in every Sentry event for this failure: the warning below,
        # and the run-failed event if the ladder runs out. The two exceptions' own messages do not
        # name the partition.
        exc.add_note(f"ecmwf_ens partition {partition_date_str}")
        if _is_too_old_to_retry(nwp_init_time=nwp_init_time, now=datetime.now(UTC)):
            context.log.warning(f"ECMWF ENS run is too old to retry, failing at once: {exc}")
            raise
        if context.retry_number == 0:
            report_asset_retry(asset_name="ecmwf_ens", exc=exc)
        context.log.warning(f"ECMWF ENS run or catalog not usable yet, requesting a retry: {exc}")
        raise RetryRequested(
            max_retries=_ECMWF_ENS_MAX_RETRIES, seconds_to_wait=_ECMWF_ENS_RETRY_DELAY_SECONDS
        ) from exc
    context.log.info(f"Converted NWP data to Polars. Columns: {nwp.columns}")

    # Three non-fatal per-run checks. The first surfaces the tolerated scattered nulls (known
    # upstream ECMWF ENS corruption) that Nwp.validate deliberately let through. The second counts
    # the same raw grid over the variables that are never legitimately null, where the aggregation
    # absorbs scattered corruption so completely that nothing downstream of it can see any. The
    # third asks whether the run is *whole*; a short run is the upstream provider misbehaving, so we
    # keep the rows that did arrive and WARN rather than discarding the run. Computed before the
    # write, not merely under a guard: the ordering is what matters, because a bug that raised
    # after the write would leave rows committed on a run Dagster reports as failed, so the table
    # and the run history would disagree about what landed. Rule 7 of
    # https://openclimatefix.github.io/nged-substation-forecast/design-philosophy/inherent-stability/#the-rules
    try:
        quality = assess_nwp_quality(nwp)
        upstream = assess_upstream_grid_point_nulls(
            ds=ds, variables=Nwp.deaccumulated_var_names, exclude_lead_0=True
        )
        instantaneous = assess_upstream_grid_point_nulls(
            ds=ds, variables=instantaneous_vars_to_check(ds), exclude_lead_0=False
        )
        completeness = assess_nwp_run_completeness(
            dataframe=nwp, expected_n_h3_cells=h3_grid["h3_index"].n_unique()
        )
        check_results = [
            _nwp_quality_check_result(report=quality, upstream=upstream),
            _nwp_instantaneous_check_result(instantaneous),
            _nwp_completeness_check_result(completeness),
        ]
        shape_metadata = _nwp_run_shape_metadata(completeness)
        upstream_metadata = _upstream_null_metadata(upstream)
    except BaseException as exc:
        # The same guard as `power_data_is_fresh` — see the comment there for why it catches
        # `BaseException`, what that costs when writing tests, and rule 7 for why a warning path
        # may never raise.
        if isinstance(exc, KeyboardInterrupt | SystemExit | DagsterExecutionInterruptedError):
            raise  # A cancelled run must cancel.
        context.log.exception("Could not assess the ingested NWP run")
        # One event for one fault: all three checks share this guard, so they degrade together.
        # The tag names the quality check whichever one raised; the runbook says to expect that.
        report_check_degradation(check_name=_NWP_QUALITY_CHECK_NAME, exc=exc)
        check_results = [
            _degraded_nwp_check_result(check_name=_NWP_QUALITY_CHECK_NAME, exc=exc),
            _degraded_nwp_check_result(check_name=_NWP_INSTANTANEOUS_CHECK_NAME, exc=exc),
            _degraded_nwp_check_result(check_name=_NWP_COMPLETENESS_CHECK_NAME, exc=exc),
        ]
        shape_metadata = {}
        upstream_metadata = {}

    nwp_data_path = settings.nwp_data_path
    if_local_path_then_make_parent_dir(nwp_data_path)
    write_nwp(nwp=nwp, table_uri=nwp_data_path, storage_options=storage_options)
    context.log.info(f"Saved NWP data to Delta table at {nwp_data_path}.")

    return MaterializeResult(
        metadata={
            "n_rows": len(nwp),
            "path": nwp_data_path,
            "init_time": str(nwp_init_time),
            **shape_metadata,
            **upstream_metadata,
        },
        check_results=check_results,
    )


def _parse_utc_init_time(value: str) -> datetime:
    """Parse one partition-value ``init_time`` string into a tz-aware UTC datetime.

    delta-rs renders our own writes as naive ``"YYYY-MM-DD HH:MM:SS[.ffffff]"`` strings, so the
    common case just attaches UTC. An offset-carrying string is handled separately —
    ``.replace(tzinfo=UTC)`` would silently *relabel* it to the wrong instant rather than convert
    it, and nothing upstream guarantees delta-rs never renders one.
    """
    parsed = datetime.fromisoformat(value)
    return parsed.astimezone(UTC) if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def _available_nwp_init_times(settings: Settings) -> list[datetime]:
    """Return the distinct ``init_time``s in the ``nwp`` Delta table that ``ecmwf_ens`` writes.

    Reads only Delta partition metadata (``DeltaTable.partitions()``, no data scan) and parses
    the ``init_time`` partition values into tz-aware UTC datetimes via ``_parse_utc_init_time``.
    Uses ``datetime.fromisoformat`` rather than a fixed ``strptime`` pattern so a delta-rs
    rendering that drops the fractional seconds (whole-second ``init_time``s have no fractional
    part to keep) parses the same as one that keeps them — ``strptime``'s ``%f`` requires at
    least one fractional digit and would raise on that rendering.

    Deliberately uncaught: a partition value that ``_parse_utc_init_time`` cannot parse means our
    own write path (``delta_store.nwp.write_nwp``) corrupted its own metadata, not that some
    outside system misbehaved, and the inherent-stability rule reserves raising for exactly that
    case. A caller that must stay fail-open, such as an asset check, wraps the call itself.
    """
    delta_table = DeltaTable(
        settings.nwp_data_path, storage_options=typeddict_to_dict(settings.storage_options)
    )
    raw_values = {partition["init_time"] for partition in delta_table.partitions()}
    return [_parse_utc_init_time(value) for value in raw_values]


def _degraded_nwp_check_result(check_name: str, exc: BaseException) -> AssetCheckResult:
    """A WARN result for a per-run NWP check that could not be evaluated at all.

    Inside an asset declaring several ``AssetCheckSpec``s an unnamed result fails the step
    outright, so ``check_name`` is required — unlike in a standalone ``@asset_check``.
    """
    return AssetCheckResult(
        check_name=check_name,
        passed=False,
        severity=AssetCheckSeverity.WARN,
        description=f"Could not assess the ingested NWP run: {exc!r}",
    )


def _nwp_run_shape_metadata(report: NwpRunCompletenessReport) -> dict[str, MetadataValue]:
    """The run's observed shape.

    Published on every materialisation whose completeness assessment succeeded, including the
    ones where the check passes, so drift is visible in the Dagster UI timeline.
    """
    return {
        "n_ensemble_members": MetadataValue.int(report.n_ensemble_members),
        "n_valid_times": MetadataValue.int(report.n_valid_times),
        "n_h3_cells": MetadataValue.int(report.n_h3_cells),
        # Text, not MetadataValue.timestamp: an empty run has no valid_time at all, and a key whose
        # metadata *type* changed between runs would break the Dagster UI's timeline plot.
        "valid_time_min": MetadataValue.text(_or_na(report.valid_time_min)),
        "valid_time_max": MetadataValue.text(_or_na(report.valid_time_max)),
    }


def _or_na(value: datetime | None) -> str:
    """Render an optional datetime for Dagster metadata, matching ``_BaseSummary``'s ``"N/A"``."""
    return "N/A" if value is None else str(value)


def _nwp_completeness_check_result(report: NwpRunCompletenessReport) -> AssetCheckResult:
    """Wrap an `NwpRunCompletenessReport` into a WARN-severity Dagster check result."""
    return AssetCheckResult(
        check_name=_NWP_COMPLETENESS_CHECK_NAME,
        # WARN, never fail: an incomplete run is absent input, not malformed input. See
        # https://openclimatefix.github.io/nged-substation-forecast/architecture/ecmwf-ens-known-issues/#why-it-warns-instead-of-failing-the-run
        passed=report.is_complete,
        severity=AssetCheckSeverity.WARN,
        description=report.describe(),
        metadata={
            "n_ensemble_members": report.n_ensemble_members,
            "n_valid_times": report.n_valid_times,
            "n_h3_cells": report.n_h3_cells,
            "expected_n_h3_cells": report.expected_n_h3_cells,
            "n_rows": report.n_rows,
            "expected_n_rows": report.expected_n_rows,
            "missing_ensemble_members": list(report.missing_ensemble_members),
            "missing_lead_time_hours": list(report.missing_lead_time_hours),
            "h3_cell_shortfall": report.h3_cell_shortfall,
        },
    )


def _nwp_quality_check_result(
    report: NwpQualityReport, upstream: UpstreamNullRate
) -> AssetCheckResult:
    """Wrap the two null reports for one run into a WARN-severity Dagster check result.

    ``passed`` follows the H3 cells alone, not the upstream rate. The upstream rate is a trend
    across runs rather than a verdict on this one, and the archive has no threshold that
    separates a healthy feed from a degrading one, so it is published and plotted rather than
    gated. The two are not comparable as rates either: aggregation renormalises each cell over
    the grid points that supplied a value, so a corrupt run can have null grid points and no null
    cell at all. ``_NWP_QUALITY_CHECK_DESCRIPTION`` puts that in front of the operator; the
    measured archive rates are at
    <https://openclimatefix.github.io/nged-substation-forecast/architecture/ecmwf-ens-known-issues/#two-populations-counted-separately>.
    Escalating a badly-degraded run is
    <https://github.com/openclimatefix/nged-substation-forecast/issues/501>.
    """
    return AssetCheckResult(
        check_name=_NWP_QUALITY_CHECK_NAME,
        # These nulls are expected upstream corruption, tolerated by design — Nwp.validate has
        # already rejected the one fatal case (a variable empty in every slice) before this runs.
        # https://openclimatefix.github.io/nged-substation-forecast/architecture/ecmwf-ens-known-issues/#why-it-warns-instead-of-failing-the-run
        passed=report.is_healthy,
        severity=AssetCheckSeverity.WARN,
        description=_nwp_quality_description(report=report, upstream=upstream),
        metadata={
            "n_null_h3_cells": report.n_null_cells,
            "n_affected_h3_slices": report.n_affected_slices,
            # The split of `n_affected_h3_slices`, broken out because the two halves mean different
            # things and only one of them is measured well: a wholly-null slice reaches the cells
            # intact however they are aggregated, whereas the scattered remainder is only whatever
            # upstream corruption happened to take out every grid point of a cell. Both are
            # emitted so the operations runbook can name either as a number to read off this check.
            "n_whole_null_h3_slices": report.n_whole_null_slices,
            "n_scattered_h3_slices": report.n_scattered_slices,
            "affected_h3_variables": list(report.affected_variables),
            "affected_h3_slices": _nwp_null_slices_metadata(report.affected),
            "n_null_nwp_grid_points": upstream.n_null_nwp_grid_points,
            "n_total_nwp_grid_points": upstream.n_total_nwp_grid_points,
            "null_nwp_grid_point_fraction": upstream.null_nwp_grid_point_fraction,
            "n_affected_nwp_slices": upstream.n_affected_nwp_slices,
            "affected_nwp_variables": list(upstream.affected_nwp_variables),
            "per_nwp_variable": _upstream_per_variable_metadata(upstream.per_variable),
        },
    )


def _nwp_instantaneous_check_result(upstream: UpstreamNullRate) -> AssetCheckResult:
    """Wrap the instantaneous variables' raw-grid null count into a WARN Dagster check result.

    ``passed`` is a zero threshold, unlike ``nwp_has_no_unexpected_nulls``'s: these variables are
    never legitimately null, so one null grid point is worth an operator's attention. It still
    only WARNs, because by the time this runs the aggregation has already absorbed whatever it
    counts — the run is landed either way, and what is at stake is whether we ask Dynamical.org
    about it.
    """
    return AssetCheckResult(
        check_name=_NWP_INSTANTANEOUS_CHECK_NAME,
        passed=upstream.is_healthy,
        severity=AssetCheckSeverity.WARN,
        description=_nwp_instantaneous_description(upstream),
        metadata={
            "n_null_nwp_grid_points": upstream.n_null_nwp_grid_points,
            "n_total_nwp_grid_points": upstream.n_total_nwp_grid_points,
            "null_nwp_grid_point_fraction": upstream.null_nwp_grid_point_fraction,
            "n_affected_nwp_slices": upstream.n_affected_nwp_slices,
            "affected_nwp_variables": list(upstream.affected_nwp_variables),
            "per_nwp_variable": _upstream_per_variable_metadata(upstream.per_variable),
        },
    )


def _nwp_instantaneous_description(upstream: UpstreamNullRate) -> str:
    """Describe the instantaneous variables' raw-grid nulls for one run."""
    if upstream.is_healthy:
        return f"No nulls in {upstream.n_total_nwp_grid_points} instantaneous-variable grid points."
    return (
        f"{upstream.n_null_nwp_grid_points} of {upstream.n_total_nwp_grid_points} "
        f"instantaneous-variable grid point(s) null "
        f"({upstream.null_nwp_grid_point_fraction:.4%}) in "
        f"{', '.join(upstream.affected_nwp_variables)}, across "
        f"{upstream.n_affected_nwp_slices} (variable, member, step) slice(s)."
    )


def _upstream_per_variable_metadata(per_variable: pl.DataFrame) -> TableMetadataValue:
    """Render the per-variable raw-grid null counts as a Dagster metadata table.

    Uncapped, unlike the affected-slices table: there are fourteen weather variables in all, so
    this frame has no bad day on which it can grow.
    """
    records = [
        TableRecord(
            {
                "variable": row["variable"],
                "n_null_grid_points": row["n_null"],
                "n_affected_slices": row["n_affected_slices"],
                "n_total_grid_points": row["n_total"],
            }
        )
        for row in per_variable.iter_rows(named=True)
    ]
    return MetadataValue.table(records, schema=_UPSTREAM_PER_VARIABLE_SCHEMA)


def _nwp_quality_description(report: NwpQualityReport, upstream: UpstreamNullRate) -> str:
    """Describe both populations on every run, because the two routinely disagree.

    The aggregation absorbs most upstream scatter, so a run can arrive corrupt and still store no
    null cell; a description written from the cells alone would call that run clean.
    """
    grid_points = (
        f"Raw NWP grid: {upstream.n_null_nwp_grid_points} of {upstream.n_total_nwp_grid_points} "
        f"grid point(s) null beyond lead-0 ({upstream.null_nwp_grid_point_fraction:.4%})"
    )
    if not upstream.is_healthy:
        grid_points += (
            f" in {', '.join(upstream.affected_nwp_variables)}, across "
            f"{upstream.n_affected_nwp_slices} (variable, member, step) slice(s)"
        )
    cells = f"Stored H3 cells: {report.n_null_cells} null cell(s)"
    if not report.is_healthy:
        cells += (
            f" in {', '.join(report.affected_variables)}, across {report.n_scattered_slices} "
            f"partly-null and {report.n_whole_null_slices} wholly-null (member, valid_time) "
            "slice(s)"
        )
    # Only claim corruption when some was found: this string is the operator's summary of the run,
    # and a clean run described as tolerated corruption is the same false claim, inverted, that
    # reporting the cells alone used to make.
    verdict = (
        ""
        if upstream.is_healthy and report.is_healthy
        else (
            " Known upstream ECMWF ENS corruption, tolerated. See "
            "https://openclimatefix.github.io/nged-substation-forecast/architecture/ecmwf-ens-known-issues/."
        )
    )
    return f"{grid_points}. {cells}.{verdict}"


def _upstream_null_metadata(upstream: UpstreamNullRate) -> dict[str, MetadataValue]:
    """The upstream corruption rate, for the materialisation timeline.

    Published on every materialisation whose assessment succeeded, including the ones where the
    check passes, because the provider question this answers — is the feed degrading? — is about
    the trend across runs and is invisible in any single one.
    """
    return {
        "n_null_nwp_grid_points": MetadataValue.int(upstream.n_null_nwp_grid_points),
        "null_nwp_grid_point_fraction": MetadataValue.float(upstream.null_nwp_grid_point_fraction),
    }


_NWP_NULL_SLICES_TABLE_LIMIT: Final[int] = 100
"""Cap on rows rendered in the affected-slices metadata table.

A broadly-corrupt upstream run could touch thousands of (variable, member, valid_time) slices;
the exact totals live in the scalar metadata, so the table only needs the worst offenders to be
useful — bounding it keeps the Dagster event log from bloating on a bad day."""


def _nwp_null_slices_metadata(affected: pl.DataFrame) -> TableMetadataValue:
    """Render the worst affected (variable, member, valid_time) slices as a Dagster metadata table.

    Capped at ``_NWP_NULL_SLICES_TABLE_LIMIT`` rows; the full counts are in the scalar metadata
    alongside. Wholly-null slices sort first, then the most-null of the rest — that is the order
    an operator wants, because a wholly-null slice names a field that arrived missing. Sorting on
    ``n_null`` alone would not achieve it: slices need not have equal cell counts (a short run is
    tolerated), so a wholly-null slice of few cells can carry fewer nulls than a partly-null
    slice of many.
    """
    top = (
        affected.with_columns(is_whole_null=pl.col("n_null") == pl.col("n_total"))
        .sort(["is_whole_null", "n_null"], descending=True)
        .head(_NWP_NULL_SLICES_TABLE_LIMIT)
    )
    records = [
        TableRecord(
            {
                "variable": row["variable"],
                "ensemble_member": row["ensemble_member"],
                "valid_time": str(row["valid_time"]),
                "n_null_cells": row["n_null"],
                "n_total_cells": row["n_total"],
            }
        )
        for row in top.iter_rows(named=True)
    ]
    return MetadataValue.table(records, schema=_NWP_NULL_SLICES_SCHEMA)


##############################################################################
# All the code below this line is just for outputting summary stats to Dagster
# TODO: Move the code below this line to a separate file.


class _BaseSummary[T: pt.Model](ABC, BaseModel):
    """Create a Dagster table of summary statistics.

    The type parameter ``T`` makes this superclass generic over ``pt.Model`` subclasses.
    """

    stage: str  # which pipeline stage this row summarises, e.g. "Files with new data"
    start_time: str = "N/A"  # earliest timestamp in the batch, "N/A" for an empty frame
    end_time: str = "N/A"  # latest timestamp in the batch, "N/A" for an empty frame
    n_time_series_ids: int = 0  # count of distinct time_series_id values in the batch

    @field_validator("start_time", "end_time", mode="before")
    @classmethod
    def datetime_to_string(cls, v: Any) -> Any:
        return v.strftime("%Y-%m-%d %H:%M") if isinstance(v, datetime) else v

    @classmethod
    def make_table(
        cls, key: str, dataframes: dict[str, pt.DataFrame[T]]
    ) -> dict[str, TableMetadataValue]:
        table: list[TableRecord] = []
        for stage_name, df in dataframes.items():
            summary = cls.from_data_frame(stage_name, df)
            table_record = TableRecord(summary.model_dump())
            table.append(table_record)
        return {key: MetadataValue.table(table)}

    @classmethod
    @abstractmethod
    def from_data_frame(cls, stage_name: str, df: pt.DataFrame[T]) -> Self:
        pass


class _FileListingSummary(_BaseSummary[_ProcessedFileListing]):
    n_files: int
    min_file_size_bytes: int = 0
    max_file_size_bytes: int = 0

    @classmethod
    def from_data_frame(cls, stage_name: str, df: pt.DataFrame[_ProcessedFileListing]) -> Self:
        # The `ty: ignore` comments are because `ty` only looks at the types specified in the
        # BaseModel. `ty` doesn't know that we're casting the types in the `field_validator`
        # methods.
        if len(df) > 0:
            return cls(
                stage=stage_name,
                n_files=len(df),
                start_time=df["start_time"].min(),
                end_time=df["end_time"].max(),
                n_time_series_ids=df["time_series_id"].n_unique(),
                min_file_size_bytes=df["filesize_bytes"].min(),  # ty: ignore[invalid-argument-type]
                max_file_size_bytes=df["filesize_bytes"].max(),  # ty: ignore[invalid-argument-type]
            )
        return cls(stage=stage_name, n_files=0)


class _PowerTimeSeriesSummary(_BaseSummary[PowerTimeSeries]):
    n_rows: int

    @classmethod
    def from_data_frame(cls, stage_name: str, df: pt.DataFrame[PowerTimeSeries]) -> Self:
        if len(df) > 0:
            return cls(
                stage=stage_name,
                n_rows=len(df),
                start_time=df["time"].min(),
                end_time=df["time"].max(),
                n_time_series_ids=df["time_series_id"].n_unique(),
            )
        return cls(stage=stage_name, n_rows=0)
