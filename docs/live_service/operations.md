# Operating the live service

How to drive the running live service day to day: the schedules, what the asset checks and Sentry
events mean when an input degrades, how to read and update the daily Primary substation forecast,
and how to backfill a missed partition.

The live service ingests the power telemetry of National Grid Electricity Distribution (NGED) and
the ensemble numerical weather prediction (NWP) of the European Centre for Medium-Range Weather
Forecasts (ECMWF), which ECMWF calls ENS. The service cleans the telemetry and checks both inputs.
Once a day, a neural network then forecasts the demand of 16 Primary substations for the next 14
days. The production runtime has **no dependency on MLflow**: the deployment reaches no tracking
server. The [cross-validation assets](../cross-validation/index.md) that do need MLflow
run on a researcher's laptop.

---

## Prerequisites — a running Dagster instance

Everything on this page is driven from the Dagster UI, and is the same whichever environment the
stack runs in — bring one up first:

- **Locally on a laptop** — [Getting started on your
  laptop](../getting-started.md#running-the-live-service-on-your-laptop); the UI is at
  `http://localhost:3000` and runs execute on your machine.
- **Deployed on AWS** — [Setting up the live service on AWS](aws.md); the UI is at
  `http://nged-forecast-ctrl:3000` over Tailscale, and each run executes on an ephemeral Fargate
  task. To get your laptop onto the tailnet and reach that UI, see [Connecting to the AWS control
  plane](connecting.md).

Either UI shows every asset, most of which are nothing to do with running the service. Paste
`tag:layer=production` into the asset-selection box to cut the view down to the seven assets the
deployment runs: `power_time_series_and_metadata`, `clean_nged_power_data`, `h3_grid_weights`,
`ecmwf_ens`, `live_primary_substation_forecasts`, `live_solar_forecasts`, and
`live_wind_forecasts`.
`tag:layer=research` is the rest: the cross-validation assets, which need MLflow and so run on your
laptop whichever environment runs the ingest.

## The schedules

Five schedules run the whole recurring pipeline. All five need the Dagster daemon running (see
[Prerequisites](#prerequisites-a-running-dagster-instance) above) to fire on time:

- `power_time_series_and_metadata_schedule` fires at :55 past every hour. Its job runs
  `power_time_series_and_metadata`, which pulls NGED's new telemetry files, and then
  `clean_nged_power_data`, which rebuilds the cleaned power table when its inputs have changed.
- `ecmwf_ens_schedule` fires daily at 10:30 UTC and materialises today's `ecmwf_ens` partition, the
  00Z ECMWF ensemble run from Dynamical.org. The asset retries while the run is not yet published.
- `live_primary_substation_forecasts_schedule` fires daily at 12:00 UTC and materialises today's
  `live_primary_substation_forecasts` partition, which forecasts from the 00Z run that `ecmwf_ens`
  has normally written by then. [The daily Primary substation
  forecast](#the-daily-primary-substation-forecast) below covers that asset.
- `live_solar_forecasts_schedule` fires daily at 12:00 UTC and materialises today's
  `live_solar_forecasts` partition, from the same 00Z run. [The daily solar
  forecast](#the-daily-solar-forecast) below covers that asset.
- `live_wind_forecasts_schedule` fires daily at 12:00 UTC and materialises today's
  `live_wind_forecasts` partition, from the same 00Z run. [The daily wind
  forecast](#the-daily-wind-forecast) below covers that asset.

Nothing downstream waits on another job's run status: an asset that reads the ingested tables runs
against whatever is already on disk — see [Inherent Stability → The
rules](../design-philosophy/inherent-stability.md#the-rules).

To materialise an asset yourself, go to Dagster UI → Assets → the asset → select the partition, if
the asset has partitions → "Materialize".

## Degraded input data — NWP feed down, or telemetry stalled

**Trigger:** an asset check reports a warning, or an ingest job fails.

The service is designed to keep answering as its inputs degrade rather than to stop — the reasoning,
and the ladder of degradation states, are in [Inherent
Stability](../design-philosophy/inherent-stability.md). None of the situations below is a same-day
emergency; all are next-business-day fixes.

**What a Sentry event's tags tell you first.** `fault_category:run_failed` means a scheduled job
failed outright, so that cycle did not run. An event without that tag is a degradation the service
kept running through, a `retrying_asset` warning that an asset failed and will retry, or an
`asset_check` warning that a check found a fault in the stored data. The full
routing is in [Setting up Sentry telemetry](sentry.md#turn-it-on-in-production). Two things send
nothing at all: a transient failure reading NGED's bucket, which `power_time_series_and_metadata`
retries twice before reporting, and a run you cancelled yourself.

**Reading the freshness check.** `power_data_is_fresh` runs against
`power_time_series_and_metadata`, is **non-blocking** and **WARN**-severity, and reports on *on-disk
data recency* rather than on whether the asset materialised. It flags any time series whose most
recent reading is more than 24 hours old, and its metadata carries a table of the late series with
`last_seen` and `hours_late`. A warning therefore never stops the ingest. The warning tells you
which feed to chase. A handful of persistently-late series is usually a decommissioned or renamed
substation rather than an outage — check the metadata table before escalating.

That table is capped at 50 rows
([why](../architecture/production-deployment.md#warn-on-stale-power-data-with-a-dagster-asset-check)).
**Read `n_late`, not the table's length**, to see how big the stall is: `n_late` counts every late
series, and `n_late_listed` tells you how many rows the table holds, so the two agreeing means you
are looking at every late series and the two differing means the list is truncated.

Mind the order when it *is* truncated: never-reported series come first, then the most-stale ones,
so more than 50 never-reported series fill the table and no stale series appear in it at all.
Read `n_stale` and `n_never_reported` — never truncated — before concluding from the table that
nothing has gone stale. All three counts, and `n_series_total` beside them, describe the series the
check is *watching*: the silenced series below are excluded from every one of them.

**Silencing a series we know is out of service.** `_SILENCED_TIME_SERIES_IDS` in
`src/nged_substation_forecast/defs/checks.py` lists the `time_series_id`s the check ignores, so an
out-of-service meter cannot hold it yellow for ever
([why](../architecture/production-deployment.md#silence-a-series-that-has-stopped-reporting)). Add
an id, with a comment saying why, then commit, rebuild the image and redeploy. Removing an id starts
the warnings again. Either edit is an intervention worth an [intervention-log](intervention-log.md)
row under `upstream-outage`: the data is stuck and a human had to act.

Two descriptions come from that list. `Ignoring N silenced time series: 33.` is appended to every
run, green or yellow, so the silencing cannot be quietly forgotten — read `n_silenced` and
`silenced_time_series_ids` for the same thing in the metadata. `Reporting again, so remove 33 from
_SILENCED_TIME_SERIES_IDS in defs/checks.py.` means a silenced series has sent data within the
threshold, which fails the check until you delete it from the list; the check does not remove it for
you, and the yellow lasts only while the series keeps reporting, so a series that reports for an
afternoon and then stops again leaves no trace.

**NGED's fault notes.** The check description also carries one sentence naming each series whose
metadata table row has an `information` note, for example `NGED fault notes: 33: "Analogues not
working."`, whether or not the series is silenced. The note is NGED's own free text. Cleaning does
not read it, because a note has no date. The ingest downloads every file once, including a file with
no readings, and takes each series' metadata from its newest file, so a silenced series' note stays
current.

`n_silenced` counts the ids you listed, not the ids that were actually withheld, so an id that
matches no series still appears: that is how a mistyped id shows itself rather than vanishing.

One description flags a different failure mode from all the others. `Could not evaluate power-data
freshness: …` is the check reporting that it could not read its own inputs — suspect the object
store, or a `metadata.parquet` left half-written by a killed process — not that the feed has
stalled. The named exception is in the description, the full traceback is in the run's logs, and the
exception is also sent to Sentry tagged `asset_check:power_data_is_fresh`, so this one reaches you
without your watching the Checks view. The check degrades this way on purpose rather than raising,
so the hourly ingest keeps running; nothing is known about staleness while it persists, so treat it
as "unknown", not "healthy".

**On a new deployment, the `cleaned_power_time_series` table does not exist until
`clean_nged_power_data` has run.** Every reader of the cleaned table fails at the read until then.
The hourly ingest job runs `clean_nged_power_data` straight after the first ingest, so materialise
`clean_nged_power_data` by hand only when you need the cleaned table before that first hourly run
finishes.

**Reading a failed cleaning run.** `clean_nged_power_data` rebuilds `cleaned_power_time_series` from
the raw power table when NGED has delivered new data, a cleaning rule has changed, or the
`TimeSeriesMetadata` table has changed. Otherwise the asset returns at once with `skipped: True` in
its run metadata. When `clean_nged_power_data` fails, the run fails and reports to Sentry. Every
reader carries on with the last good cleaned table, and the next hourly
run tries again. Read the traceback in the run's logs: a failing cleaning rule and a metadata
parquet file that no longer matches the `TimeSeriesMetadata` contract both need a fix, not a re-run.

**A cleaning job that stops running without failing shows up only in the Checks view.** The
`cleaned_power_keeps_up_with_raw` check on `power_time_series_and_metadata` warns when the cleaned
table was built from a raw table 2 or more commits (about 6 to 12 hours of NGED deliveries) older
than the current raw table, was built from a different raw table, or is absent. The check is the
only signal for that failure, and sends nothing to Sentry. Fix the cause, then materialise
`clean_nged_power_data`. Setting its `force` run config rebuilds the cleaned table even when nothing
has changed.

**Reading the sign-repair check.** NGED's files carry every reading of series 28 stamped before
08:30 UTC on 25 November 2026 with the wrong sign. The first reading NGED published with the correct
sign has the `endTime` 08:30. Our ingest negates the earlier readings, and we call that negation the
sign repair ([NGED stored one grid supply point with the wrong
sign](../roadmap/data-cleaning.md#nged-stored-one-grid-supply-point-with-the-wrong-sign-and-our-ingest-repairs-it)).
The `power_sign_repair_matches_expected_readings` check on `power_time_series_and_metadata` reads
series 28's 8 stored readings from 06:30 to 10:00 UTC that day and compares them with a hard-coded
copy of the correctly signed readings. When a reading is missing or differs, the check warns, names
each differing reading, and sends the same text to Sentry tagged
`asset_check:power_sign_repair_matches_expected_readings`. The warning names two causes. The
stored values look the same under both causes, so ask NGED which cause applies before choosing a fix:

- If the raw power table was stored before the repair existed, rebuild the raw power table, as
  described in [Running the NGED
  ingest](#running-the-nged-ingest-first-run-rebuilds-and-the-downloaded-files-list).
- If NGED has republished the readings with the correct sign, the repair negated them a second
  time. Remove series 28's entry from `POWER_SIGN_CORRECTED_BEFORE`, deploy the change, and then
  rebuild the raw power table.

The check keeps warning until the raw power table is rebuilt. Once the check passes, resolve its
Sentry issue by hand, because a warning event has no "resolved" counterpart. The check reads only
those eight readings, so a republish that changes only older readings goes unnoticed. The detector
proposed in [issue #804 (Detect a future silent change to NGED's power-stamp
alignment)](https://github.com/openclimatefix/nged-substation-forecast/issues/804) looks for a
republish that changes the readings' timestamps, so it would not see a republish that keeps the
timestamps and changes only the sign. [Issue #1734 (Remove the series 28 sign repair and its check
once NGED's history is
corrected)](https://github.com/openclimatefix/nged-substation-forecast/issues/1734) tracks removing
the repair once NGED republishes series 28 with the correct sign.

**Reading a failed vacuum.** `vacuum_failed: True` in `clean_nged_power_data`'s run metadata means
the new cleaned table was written and only deleting the superseded files failed. A vacuum failure
also reaches Sentry tagged `degraded_asset:clean_nged_power_data`.

**Reading a failed metadata table upsert.** `metadata_upsert_failed` in
`power_time_series_and_metadata`'s run metadata means the `TimeSeriesMetadata` table upsert raised
and was swallowed so the power write could go ahead, and it also reaches Sentry tagged
`degraded_asset:power_time_series_and_metadata`. The run **succeeds** by design: the metadata table
is derived data, and the power time series is not, so a metadata table fault must not stall the
ingest until an operator intervenes. The metadata table is left unchanged, and *that run's* metadata
change is lost until each affected series publishes its next file, about 6 hours later. The
downloaded-files list still records the files, because holding it back would make every later hour
download a growing backlog. Read the traceback in the run's logs — an off-contract metadata table
after a schema change and a bug in our own code both land here, and both want a fix rather than a
re-run.

A stalled upsert loses only the change to the `TimeSeriesMetadata` table, which matters at the next
training run.

**Reading the NWP check.** `nwp_has_no_unexpected_nulls` runs inside the `ecmwf_ens` asset, from the
frame already in memory, and is likewise non-blocking WARN. Nulls in the three de-accumulated
variables are *expected* and are not a fault — see [Known ECMWF ENS Data-Quality
Issues](../architecture/ecmwf-ens-known-issues.md).

**It counts two populations, and the keys say which is which.** The `nwp_grid_point` keys count the
raw 0.25° grid Dynamical.org sent us, before aggregation; the `h3_cell` keys count the cells we
store afterwards. They answer different questions and are not comparable as rates.

- **"Is the feed broken, and since when?"** — read `null_nwp_grid_point_fraction`, and
  `affected_nwp_variables` (or the `per_nwp_variable` table, for each variable's own counts) for
  which variable to name in a mail to Dynamical.org. This is the number to take to the provider,
  because it is free of our H3 resolution and aggregation policy, both of which move a cell count
  without anything upstream having changed. It is published on every materialisation as well as on
  the check, so plot it on the asset timeline: a single run's value means little, and the trend
  across runs is the signal.
- **"How much did the model lose?"** — read `n_null_h3_cells`. The aggregation renormalises each
  cell over the grid points that supplied a value, so it absorbs most upstream scatter and this
  count stays small even when the feed is badly corrupt. Only this side drives the check's
  pass/fail.

A run with a non-zero grid-point fraction and zero null cells is a corrupt run the aggregation
absorbed, not a broken one. The check's `n_whole_null_h3_slices` metadata is the one worth a second
look: those are `(variable, ensemble_member, valid_time)` slices where the field arrived wholesale
empty. A handful is not a fault and the run is kept regardless, but a count that climbs run after
run is worth raising with Dynamical.org. Only a variable empty in *every* slice is rejected at
ingest by `Nwp.validate`, and even then `ecmwf_ens` retries first for a recent run — so the symptom
of that case is a **missed run** at the end of a long-running job, not corrupt data.

**This check is the only place a badly-degraded run is reported, and the run is already on disk by
the time you read it.** Everything short of a wholly-empty variable lands, so
`n_whole_null_h3_slices` is not merely informational — it is the sole signal distinguishing a run
that lost two slices from one that lost nearly all of them, and both land looking equally green.
Nothing downstream consumes it: no training filter, no metric, and no Sentry alert. That last one is
an omission rather than a limit — `power_data_is_fresh` warns *and* sends a Sentry event, so a
non-blocking check plainly can; this one simply does not. Correcting a badly-degraded run means
re-materialising its partition by hand, once the upstream data is fixed. So if this count is ever
large rather than a handful, treat it as an incident to act on deliberately — the pipeline will not
act on it for you. Making a large count escalate is tracked in
[issue #501](https://github.com/openclimatefix/nged-substation-forecast/issues/501).

**Reading the instantaneous-variable check.** `nwp_instantaneous_variables_have_no_nulls` counts the
raw grid again, over the nine variables that are never legitimately null, and fails on a single null
grid point. It carries the same `nwp_grid_point` keys, and counts lead-0, which the de-accumulated
check excludes. **A red result here is a mail to Dynamical.org, not a re-run**: the run has landed,
the aggregation absorbed the nulls before they reached a stored cell, and there is nothing to fix on
our side. Quote `affected_nwp_variables` and the `per_nwp_variable` counts. This has never yet fired
on real data — an instantaneous variable's nulls have so far only arrived as whole-step dropouts,
which fail ingest outright and show up as a missed run instead.

**Reading the NWP completeness check.** `nwp_run_is_complete` also runs inside `ecmwf_ens`, also
non-blocking WARN, and asks the other question: did the whole run arrive? Its description names the
missing ensemble members and the missing lead times in hours, and its metadata carries the
observed-versus-expected member, step, cell, and row counts. **The run has already landed when this
warns** — a short run is kept, because partial NWP forecasts better than falling back on yesterday's
run. The action is to chase Dynamical.org, and to re-materialise the partition once they republish
the complete run.

**All three NWP checks share one description that flags a different failure mode from all the
others**, just as `power_data_is_fresh` does above. `Could not assess the ingested NWP run: …` says
the assessment itself failed, not that the run is degraded — so it appears on all three checks at
once, and the shape metadata (`n_ensemble_members` and the rest) and the grid-point metadata
(`null_nwp_grid_point_fraction` and `n_null_nwp_grid_points`) are absent from that materialisation:
there is no report to read them from. Treat the corruption rate as unknown for that run, not zero,
and mind the gap when reading the trend. The run still lands. One Sentry event is sent, tagged
`asset_check:nwp_has_no_unexpected_nulls` whichever assessment raised.

**Re-materialising a partition that has already landed replaces it.** `write_nwp` overwrites the
`(nwp_model_id, init_time)` partition it is handed rather than appending to it, so re-running the
partition after Dynamical republishes a run swaps the short copy for the complete copy. Wait until
they actually have: a re-run against a run that is still incomplete replaces the good rows with the
short rows. The same holds for a partition whose run *failed* — re-running replaces whatever landed,
so there is no need to inspect the table first.

Two things a re-run does cost:

- **Do not re-materialise a partition while another materialisation of that same partition is
  running.** The two writes contend and the loser fails with delta-rs' `CommitFailedError`. That
  costs a run, not the table, and re-running afterwards is safe. Partitions for *different* dates do
  not contend at all, so a backfill alongside the daily schedule is fine.
- **The superseded rows stay on disk, and the default `vacuum` will not clear them.** Delta marks
  the old parquet files as removed rather than deleting them, so replacing a V1 partition leaves
  ~7.24M dead rows — about 137 MiB — behind. `DeltaTable.vacuum()` reports deleting those files and
  does not: it re-encodes the `init_time` partition directory's already percent-encoded name,
  deletes at a path that does not exist, and counts the resulting `NotFound` as a deletion
  ([issue #593](https://github.com/openclimatefix/nged-substation-forecast/issues/593)). Reads are
  unaffected — every reader goes through the transaction log. `vacuum(full=True)` does reclaim the
  space, because it deletes at paths taken from a storage listing rather than from the tombstones.
  Run it only when nothing needs an older version of the table: it removes a superseded file once
  that file is older than the retention window, counting from when the file was *written* rather
  than from when it was replaced, so time travel to the version before a re-materialisation can go
  immediately instead of seven days later.

Every materialisation whose completeness assessment succeeded also publishes `n_ensemble_members`,
`n_valid_times`, `n_h3_cells`, and the `valid_time` range as metadata, so the Dagster UI timeline
shows slow drift in the upstream dataset before it becomes a warning.

**When a daily NWP run is missing.** We ingest one ECMWF run per day: the 00Z run, downloaded from
10:30 UTC. `ecmwf_ens` sends a `retrying_asset` warning to Sentry on its first failed attempt. If
the run is still missing when the retries run out, about 4 hours later, `ecmwf_ens_job` fails and
the failure reaches Sentry tagged `fault_category:run_failed`. The day's Primary substation forecast
is then made from the freshest usable older ENS run, or from average weather, and reports
`day_run_missing` (see [The daily Primary substation
forecast](#the-daily-primary-substation-forecast)). Chase Dynamical.org, then materialise the
missed `ecmwf_ens` partition once the feed recovers. If that partition lands on its own day, the
rerun sensor reruns the forecast. For a past day, materialise that day's
`live_primary_substation_forecasts` partition too (see [Backfilling a missed
partition](#backfilling-a-missed-partition)).

**Log the intervention.** Every entry above that needed a human is a data point for the [T1.1
operability
test](../design-philosophy/engineering-hypotheses.md#h1-a-service-that-mostly-runs-itself): append a
row to the [intervention log](intervention-log.md) with the date, the trigger, the cause, the
minutes spent, and whether this runbook covered it. A gap in this page is itself the finding.

## Running the NGED ingest — first run, rebuilds, and the downloaded-files list

**Trigger:** a new deployment, a rebuilt table, a Sentry event naming the downloaded-files list, or
a run failing with `NgedFileParseError`.

**The ingest downloads each file in NGED's bucket once.** `power_time_series_and_metadata` keeps a
downloaded-files list, `list_of_downloaded_files.parquet`, beside `metadata.parquet`. The list holds
the path and `LastModified` of every file in the bucket listing that the previous run processed in
full. Each run downloads only the files whose path and `LastModified` the list lacks, appends their
readings, and then writes the whole listing as the new list. A file that NGED rewrites gets a new
`LastModified`, so the ingest downloads it again.

**Run the ingest once by hand on a new deployment.** With no list, the first run downloads every
file in the bucket: about 22,000 files (33 series, 165 days of history). Time one request first to
estimate the run. Expect a few minutes, because the ingest keeps at most 32 requests open at a time.
The first run also parses every historical file that has no readings, so a malformed old file fails
the run (see the last paragraph of this section).

**The bucket holds two JSON formats, and the parser reads both.** NGED renamed the JSON keys in files
uploaded from 2026-12-01 18:23 UTC. Four top-level keys were renamed (including `TimeSeriesID` to
`ID`), `Area` became `Location`, and the top-level `Latitude` and `Longitude` were removed. NGED did
not rewrite the roughly 32,000 earlier files. A full download therefore reads files in both
formats. A series gets the same coordinates from either format. The reader for the old format is temporary.
Issue [#1729](https://github.com/openclimatefix/nged-substation-forecast/issues/1729) tracks
removing it when the ingest moves to NGED's new bucket. `nged_data.read_nged_json` documents both
formats.

**Set the `NGED_INGEST` pool's limit to 1 before the first run.** Run `dagster instance concurrency
set NGED_INGEST 1`, because Dagster's YAML takes no per-pool limits and its `default_limit` would
otherwise apply. The pool then queues any scheduled run behind the first run, so the first run and a
scheduled run cannot append the same rows.

**Rebuild a table by deleting it.** The ingest counts the list as empty, and downloads every file
again, whenever the list, the `power_time_series` Delta table, or `metadata.parquet` does not exist.
Deleting `metadata.parquet` therefore rebuilds the metadata table from the whole bucket on the next
run. Moving the `power_time_series` table aside rebuilds the power table the same way.

**Delete the list too when you put an older or different `power_time_series` table at its path.**
The list then records files as loaded whose readings the restored table lacks, and the ingest cannot
tell. Deleting `list_of_downloaded_files.parquet` makes the next run download every file.

**Force one file to download again by removing its row from the list.** Read
`list_of_downloaded_files.parquet` with `polars.read_parquet`, filter out the row whose `path` is
that NGED file's key, and write the list back with `write_parquet`. Before appending, the ingest
drops every reading already in the `power_time_series` table, so a repeat download adds nothing
unless NGED changed a reading's time.

**A `DownloadedFilesError` means the list is damaged, and the ingest stops until you delete the
list.** The error message, which Sentry shows too, names the list's path. The ingest stops rather
than reading a damaged list as empty, because an empty list would download the whole bucket. The next
run after you delete the list downloads every file, and the ingest drops the readings already on
disk.

**Delete the list after any change to its columns.** The old list would otherwise fail validation and
stop the ingest with `DownloadedFilesError`.

**A failed list write is reported and does not fail the run.** Sentry then shows an event tagged
`degraded_asset:power_time_series_and_metadata` with the downloaded-files list's path in its message:
the readings landed, and only the list write failed. The next run downloads the same files again, and
the ingest drops their readings.

**A malformed file, or a file that breaks the `TimeSeriesMetadata` contract, fails the run and
records nothing.** The run fails with a `NgedFileParseError` naming the file's path, and is not
retried. The same file is selected every hour, so the ingest stalls until someone fixes the cause. No
readings are lost: after the fix, the next run ingests the whole backlog.

## The daily Primary substation forecast

**Trigger:** a Sentry event tagged `degraded_asset:live_primary_substation_forecasts`, a missed
check-in on the `live-primary-substation-forecasts` cron monitor, or a new monthly bundle to deploy.

**`live_primary_substation_forecasts` writes one 14-day forecast per day for the 16 Primary
substations.** Each run writes 671 half-hourly rows per Primary to the `power_forecasts` table, with
`power_fcst_init_time` at 12:00 UTC on the partition's day and valid times from 12:30 UTC that day
to 11:30 UTC 14 days later. The rows carry `experiment_name="primary_substation_demand_forecaster"`,
`power_fcst_model_name="substation_demand_forecaster"`, and `fold_id="live"`. The
`power_fcst_model_version` column holds the deployed bundle's `model_release`. The 13 quantile
columns are in megawatts, or in megavolt-amperes for the eight Primaries metered in MVA. The
quantiles of those eight Primaries are clamped at zero, because apparent power cannot be negative.
Re-materialising a partition replaces that `power_fcst_init_time`'s rows, so a re-run never
duplicates a forecast.

**The asset reads three inputs, and none of them comes from MLflow:**

- the day's 00Z ENS run and the 14 daily runs before the day's run, from the `nwp` table that
  `ecmwf_ens` writes;
- the Primaries' cleaned readings from the past 9 days, from the `cleaned_power_time_series` table,
  for the lags of one day and one week;
- the bundle of the Primary substation neural net v1, the `primary_substation` subdirectory of the
  bundles directory, which the production image carries at `/app/bundles/primary_substation`. The
  bundle holds each seed's weights, the standardisers, the 16 Primaries with their capacities, and
  the recipe's constants. The Primaries and their capacities come from the bundle, not from the
  `TimeSeriesMetadata` table.

**Read `nwp_init_time` in the run's metadata first.** `nwp_init_time` names the 00Z ENS run the
forecast's weather came from. On a normal day that run is the 00Z run of the partition's own day. An
earlier date means the day's run was missing, or had no rows after its 09:00 UTC native origin in
the Primaries' H3 cells, and the forecast used the freshest usable older run. `none` means no run in
the 15 runs read was usable, and the forecast was made from average weather. A successful run writes
10736 rows (671 rows for each of the 16 Primaries), shown as `n_rows`, and `n_time_series` 16. The
rows' `nwp_init_time` column holds the same run, or null for average weather. The metadata also
names the bundle that made the forecast, in `model_release`, `research_commit`, and `refit_month`,
and lists any missing history run in `missing_history_runs` and any incomplete history run in
`incomplete_history_runs`.

**Three metadata fields show how much telemetry the lags had.** `day_lag_missing_fraction` and
`week_lag_missing_fraction` are the shares of the forecast's input rows, across all the Primaries,
whose day lag or week lag has no cleaned reading. `n_primaries_without_readings` counts the
Primaries with no cleaned reading at all in the 7 days the lags read. The native origin is 09:00 UTC
on the partition's day: the 00Z ENS run's initialisation time plus 9 hours, which is when the neural
network was trained to treat the run as available. The 7 days end 1 day before the native origin.

**A forecast made without the day's run shows as a green, materialised partition in the Dagster
UI.** A backfill launched over the "missing" partitions therefore skips that day. To find the days
whose forecast was made from an older run or from average weather, read the `nwp_init_time` of each
materialisation, or the rows' `nwp_init_time` column. Then materialise those partitions by name
once their `ecmwf_ens` partitions have landed.

**The sensor `rerun_live_primary_substation_forecasts_on_the_day_run` reruns today's forecast once
the day's ENS run lands late.** Every 10 minutes the sensor reads up to two records from Dagster's
own event log, for today's partition only: the latest materialisation of
`live_primary_substation_forecasts`, and the latest materialisation of `ecmwf_ens`. When the
forecast's `nwp_init_time` is not the day's run and `ecmwf_ens` has materialised today's partition,
the sensor requests one run of `live_primary_substation_forecasts_job` for today. A repaired
download later the same day is a new materialisation and can trigger one more rerun. The rerun
replaces only today's rows and sends a second check-in for the day. The sensor never reruns a past
partition. A failed tick shows on the sensor's page in the Dagster UI, and the next tick tries
again. The sensor starts stopped, and [Step 16 of the AWS
runbook](aws.md#step-16-turn-on-the-schedules-and-verify-end-to-end) switches it on with the
schedules.

**A missed check-in means no forecast landed today.** On a successful run for today's partition, the
asset sends a check-in to the Sentry cron monitor `live-primary-substation-forecasts`. Sentry raises
the missed check-in at 17:00 UTC if no check-in has arrived. A missing ENS run is not a cause,
because the forecast is then made from an older run or from average weather and still checks in. The
causes include a dead daemon or box, a schedule that stopped firing, and a failed run. Look in the
Dagster UI for the day's Dagster run of `live_primary_substation_forecasts`: no Dagster run at all
points at the daemon or the box, and a failed run's traceback names the fault. Setting up the
monitor is in [Setting up Sentry telemetry](sentry.md#the-daily-forecast-check-in).

**Each degradation reaches Sentry tagged `degraded_asset:live_primary_substation_forecasts`, and its
message names the ENS runs or the bundle involved.** Sentry groups the events by kind, so a fault
that repeats every day stays one Sentry issue. None of the eight kinds stops a forecast that could
still be made:

| Kind | What happened | What the asset did | What to do |
|---|---|---|---|
| `day_run_missing` | The day's 00Z run was not in the `nwp` table when the forecast ran, or had no rows after its 09:00 UTC native origin in the Primaries' H3 cells | Forecast at once from the freshest usable run from the 14 days before the day's run, whose date and age in missed runs the message names, with the input rows after that run's last lead taking the training mean. With no usable run, forecast from average weather, every weather input taking its training mean, and wrote a null `nwp_init_time`. Either way the forecast was written, and today's partition checked in | Recover the `ecmwf_ens` partition. For today, the rerun sensor then reruns the forecast; for a past day, materialise that day's `live_primary_substation_forecasts` partition |
| `history_runs_missing` | One or more of the 13 history runs is absent | Computed the thermal-lag and solar-gain columns from the history that remains, and took the lags' expected-weather rows from the next-freshest run | Materialise the missing `ecmwf_ens` partitions if Dynamical.org still serves them |
| `history_run_incomplete` | One or more of the 13 history runs falls short in one of the ways `day_run_incomplete` lists; the message names each run and its faults, in one report per forecast | Computed the thermal-lag and solar-gain columns and the lags' expected-weather rows from the values present, with an input still missing taking its training mean; `incomplete_history_runs` in the run metadata lists the runs | As for `history_runs_missing` |
| `day_run_incomplete` | The run the asset chose, whatever its age, has, in some but not all of the Primaries' H3 cells, no rows; or, in some H3 cell, fewer than 51 members at some lead, a missing lead, a last lead short of 360 hours, or a null, NaN, or infinite value in a weather column the forecast reads (counted after lead 0 for radiation and precipitation, which are null at lead 0 in every run) | Forecast from the values present: a missing lead is interpolated from its neighbours, fewer members give the mean and spread of the members present, and an input still missing takes its training mean | Chase Dynamical.org, then re-materialise both partitions once the complete run is republished |
| `weather_run_not_summarised` | The run the asset chose has a row more than 9 hours after its initialisation, so it counts as usable, but the ENS summary keeps no valid time of that run after its native origin. The message names the chosen run and what the forecast used instead | Forecast from the freshest run the ENS summary holds, or from average weather when it holds none. The weather checks above describe the chosen run, while this report, the rows' `nwp_init_time`, and the run metadata name the run the forecast used | Chase Dynamical.org, then re-materialise both partitions once the complete run is republished |
| `expected_weather_uncovered` | No ENS run covers some of the half-hours the day and week lags read their expected weather from, which happens when several history runs are missing | Read zeros for those expected-weather rows; `n_uncovered_expected_weather_rows` in the run metadata counts them | As for `history_runs_missing` |
| `bundle_stale` | The day's run falls 2 or more months after the deployed bundle's refit month, or 1 month after the refit month and after the 7th of the month. The neural network's level offset is fitted at one point per month, called a knot, up to the refit month, so the forecast's valid times then sit past the last knot, where the offset is held at the last knot's value. The first 7 days of a month are exempt, because the month's refit trains on ECMWF's ERA5 reanalysis, which publishes about 5 days late | Forecast with the old bundle | [Install the current month's bundle](#installing-a-new-monthly-bundle) |
| `primaries_without_readings` | One or more of the bundle's Primaries has no cleaned reading in the 7 days the lags read, which end 1 day before the native origin; the message names their time series | Forecast those Primaries with the day and week lags read as missing, so their forecasts carry no recent level | Check `power_data_is_fresh` and the NGED feed for those time series (see [Degraded input data](#degraded-input-data-nwp-feed-down-or-telemetry-stalled)) |

**A read or write that fails on a passing storage fault is retried every 30 minutes, 8 times.** The
asset retries an `OSError` or a `deltalake` `DeltaError` from reading the `nwp` or
`cleaned_power_time_series` table, and an `OSError` or a `CommitFailedError` from writing to
`power_forecasts`. A `SchemaMismatchError`, a `DeltaProtocolError`, and every other error fail the
run at once, because waiting does not change a table's structure or a bug. The run's one
`retrying_asset` warning is sent on the first failed attempt. On the last attempt, or for a run
more than 36 hours old, the error fails the run and reaches Sentry as `run_failed`. A retried
write leaves the same rows as one write, because the write replaces the partition's
`power_fcst_init_time` rows in one Delta commit. A retry after a failed write repeats the run's
degradation reports, which Sentry adds to the same issues.

**A `degraded_asset` event that carries a real stack trace means that one of the asset's eight
warning reports raised, or that one of its run-metadata computations did.** The eight reports check
the missing day's run, the bundle's age, the missing history runs, the incomplete history runs, the
incomplete run the asset chose (whatever its age), the run the ENS summary does not hold, the
Primaries without readings, and the expected-weather rows no run covers. The run-metadata values,
such as `missing_history_runs` and `day_lag_missing_fraction`, are computed the same way. Each
report and each metadata computation runs under a catch-all, so the forecast still ran, and the
stack trace shows the bug. A metadata computation that raises leaves its key out of the run's
metadata.

**A single missing lag is not reported, but a Primary with no readings at all is.** When a Primary
has no cleaned reading at its day or week lag, the neural network reads the missing-lag encoding it
was trained with. The Primary's forecast then moves towards the forecast the neural network makes
without lags. Stale telemetry already has its own check, `power_data_is_fresh` (see [Degraded input
data](#degraded-input-data-nwp-feed-down-or-telemetry-stalled)). The two missing-lag fractions in
the run metadata show how far the lags were affected. A Primary with no reading in the whole 7-day
lag window is reported as `primaries_without_readings`.

**A failed run is our own fault, so it fails and reaches Sentry tagged `fault_category:run_failed`.**
The asset raises on a bundle that is missing, has an unknown format version, names a recipe or a
constant that the code does not implement, or was trained on Copernicus Atmosphere Monitoring
Service (CAMS) values that the service cannot compute. The asset also raises on output that fails
the `PowerForecast` contract. For a bundle fault or a contract failure, read the traceback, fix the
image, and redeploy. The
asset raises too on a partition whose 12:00 UTC origin is before the bundle's refit time, which
[Backfilling a missed partition](#backfilling-a-missed-partition) covers.

### Installing a new monthly bundle

**A new monthly bundle reaches the service only through a new image.** The research repository
exports one bundle per monthly refit of each neural network: the Primary substation neural net v1,
the Solar farm neural net v1, and the Wind farm neural net v2. The image carries one bundle of each.
The image tag names the code and every bundle, as
`<git commit>-d<demand model_release>-s<solar model_release>-w<wind model_release>`, so a refit of
any bundle with no code change still gets a new tag. The previous image therefore stays in the
Elastic Container Registry (ECR) under its own tag, ready for a rollback.

These steps install a demand bundle. A solar or wind bundle is installed the same way, with the
differences that [Installing a new solar bundle](#installing-a-new-solar-bundle) and [Installing a
new wind bundle](#installing-a-new-wind-bundle) list.

**The bundles live in one directory, named by `BUNDLES_PATH`.** The directory holds one
subdirectory, or one symlink to a directory, for each live forecaster, named as the forecaster's
registry entry: `primary_substation`, `solar_farm`, and `wind_farm`. `Settings` rejects any key in
the `.env` file that it does not know, so a `.env` file that names a per-forecaster bundle path
(`PRIMARY_SUBSTATION_BUNDLE_PATH` or `SOLAR_BUNDLE_PATH`) stops the Dagster code location loading,
so no schedule or sensor fires and no Sentry event is sent until that line is replaced by
`BUNDLES_PATH`. The only alarm is the missed Sentry cron check-ins. An exported environment variable
with one of those names raises nothing and is ignored, so a command that sets it reads the bundles
from `<LOCAL_ARTIFACTS_PATH>/bundles`. A refit replaces the contents of one subdirectory and leaves
the other subdirectories alone.

**On a workstation that runs `dg dev`, switch the `.env` file in the same minute as the code.**
The code before and after the single bundles setting each reject the other's `.env` keys, so pull
`main`, replace the two lines with `BUNDLES_PATH`, then reload the code location, all outside
10:30 to 12:30 UTC, when the `ecmwf_ens` and forecast schedules run.

**Every refit raises `model_release` by one.** The forecast rows carry `model_release` as
`power_fcst_model_version`, and that column is the only field in `power_forecasts` that tells one
bundle's rows from another's. The research repository sets `model_release` in the bundle's
`manifest.json` when it exports the bundle, so check the number before installing the bundle.

1. **Check the bundle's `model_release`.** The number in the new bundle's `manifest.json` must be
   one higher than the last row of the [released bundles](#released-bundles) table. Ask for a
   re-export if the number is not one higher.

2. **Run the golden tests against the new bundle.** The tests compare every stage of the forecast
   with the fixtures the bundle ships. The tests read the `nwp` and `cleaned_power_time_series`
   tables under `DATA_PATH_INTERNAL`, so point `DATA_PATH_INTERNAL` at a data folder that holds the
   fixtures' dates:

    ```bash
    BUNDLES_PATH=<bundles-dir> \
        uv run pytest tests/test_substation_demand_forecaster_golden.py
    ```

    `<bundles-dir>` is the directory whose `primary_substation` subdirectory holds the bundle's
    `manifest.json`. Without `BUNDLES_PATH`, the golden tests read the bundle at the default path,
    `bundles/primary_substation` under the local artifacts folder, and skip when that directory
    holds no fixtures. A test run that reports only skips has therefore tested nothing.

3. **Build, verify, push, and deploy the image**, passing the bundles directory as the
   argument to both scripts, following [Redeploying new code](aws.md#redeploying-new-code). The
   build copies each bundle into the image, leaving out the fixtures and the PyTorch checkpoints.
   The build then checks every file's SHA-256 hash against the manifest, checks the image's
   `torch`, `holidays`, and `pvlib` versions against the versions the manifest records, and loads
   the bundle the way its asset does. A bundle that does not use `holidays` or `pvlib` lists that
   library in the manifest's
   `libraries_not_applicable` list, and the check then skips that library. A bundle whose manifest
   records `holiday_calendar_sha256` passes with a different or unrecorded `holidays` version, as
   long as the image's `holidays` gives the same England bank holidays for the years the manifest
   records. A bundle with an unknown format version, a recipe the code does not implement, or CAMS
   columns the service cannot compute fails this check, before the image is pushed.

4. **Check the next day's run metadata.** `model_release`, `research_commit`, and `refit_month`
   should name the new bundle.

5. **Add a row for the new bundle to the [released bundles](#released-bundles) table**, in a pull
   request merged before the next refit, so that step 1 of that refit reads the current table.

Read [Backfilling a missed partition](#backfilling-a-missed-partition) before re-running any past
partition with the new image.

### Released bundles

**This table maps each `model_release` of the Primary substation neural net v1 to the refit that
produced the bundle.** The forecast rows carry the release number as `power_fcst_model_version`.
The refit time is the `refit_time_utc` field of the bundle's `manifest.json`, an ISO 8601 time
that must end in `+00:00` or `Z`. The image build rejects a bundle whose refit time has no offset or
a non-zero offset. The bundle trained on readings up to the manifest's `training_cutoff_utc`, which
is 3.5 hours before the refit time. The asset refuses a partition whose 12:00 UTC origin is before
the refit time. The experiment numbers are those of the
[nged-ml-research](https://openclimatefix.github.io/nged-ml-research/) repository.
The research commit is the first 8 characters of the manifest's `research_git.commit` field.

| `model_release` | Refit month | Refit time (UTC) | Research experiment | Research commit |
|---|---|---|---|---|
| 0 | 2026-10 | 2026-10-01 00:00 | 705, re-exported by 727 and 741 | `246984d2` |
| 1 | 2026-12 | 2026-12-08 00:00 | 774, re-exported by 727 and 741 | `c50e2705` |

## The daily solar forecast

**Trigger:** a Sentry event tagged `degraded_asset:live_solar_forecasts`, a missed check-in on the
`live-solar-forecasts` cron monitor, or a new monthly solar bundle to deploy.

**`live_solar_forecasts` writes one 14-day forecast per day for each metered solar farm the bundle
names.** Each run writes 671 half-hourly rows per farm to the `power_forecasts` table, with
`power_fcst_init_time` at 12:00 UTC on the partition's day and valid times from 12:30 UTC that day
to 11:30 UTC 14 days later. The rows carry `experiment_name="solar_farm_forecaster"`,
`power_fcst_model_name="solar_forecaster"`, and `fold_id="live"`. The `power_fcst_model_version`
column holds the deployed solar bundle's `model_release`. The 13 quantile columns are in megawatts,
sorted, at least zero, and at most 1.025 times the farm's scale in the bundle. Re-materialising a
partition replaces that `power_fcst_init_time`'s rows of this asset only.

**The asset reads two inputs, and no power data:**

- the day's 00Z ENS run and the 13 daily runs before the day's run, in the farms' H3 cells, from the
  `nwp` table that `ecmwf_ens` writes;
- the bundle of the Solar farm neural net v1, the `solar_farm` subdirectory of the bundles
  directory, which the production image carries at `/app/bundles/solar_farm`. The bundle holds the
  farms with their locations and scales, each seed's weights for the two stages of the neural
  network, the standardisers, the recipe's constants, and each farm's climatology quantiles for
  every month and half-hour of day.

**A half-hour whose midpoint has the sun at or below the horizon is zero at every quantile.** A
daylight half-hour that no ENS run covers within the trained lead of 347.5 hours, or for which no
member has a finite value of an input, takes the farm's climatology quantiles from the bundle. A
NaN or infinite value in one member is left out of the ensemble mean and spread.

**Read `nwp_init_time` in the run's metadata first.** `nwp_init_time` names the ENS run the
forecast's weather came from, as for the Primary substation forecast. `none` means no run in the 14
runs read was usable, and every daylight half-hour took the climatology quantiles. The metadata also
gives `n_rows`, `n_time_series`, the bundle's `model_release`, `research_commit`, and
`refit_month`, and two counts: `n_daylight_rows`, the daylight half-hours across all the farms, and
`n_climatology_rows`, the daylight half-hours filled from the climatology table. On a normal day
`n_climatology_rows` is 0, because the day's run covers every half-hour of the forecast.

**The sensor `rerun_live_solar_forecasts_on_the_day_run` reruns today's forecast once the day's ENS
run lands late**, under the same rule as the [Primary substation forecast's
sensor](#the-daily-primary-substation-forecast). The sensor starts stopped, and [Step 16 of the AWS
runbook](aws.md#step-16-turn-on-the-schedules-and-verify-end-to-end) switches it on with the
schedules.

**A missed check-in on `live-solar-forecasts` means no solar forecast landed today.** The causes
and the first place to look are the same as for the Primary substation forecast's check-in, which
[The daily Primary substation forecast](#the-daily-primary-substation-forecast) describes.

**Each degradation reaches Sentry tagged `degraded_asset:live_solar_forecasts`.** Sentry groups the
events by kind. None of the four kinds stops the forecast:

| Kind | What happened | What the asset did | What to do |
|---|---|---|---|
| `day_run_missing` | The day's 00Z run was not in the `nwp` table when the forecast ran, or had no rows after its 09:00 UTC native origin in the farms' H3 cells | Forecast at once from the freshest usable run from the 13 days before the day's run, whose date and age in missed runs the message names. A run k days old does not reach the last k days of the forecast within the trained lead, so their daylight half-hours took the climatology quantiles. The `n_climatology_rows` run metadata counts them, and the `climatology_rows` report does not, because that report counts only the half-hours within the run's trained lead. With no usable run, every daylight half-hour took the climatology quantiles, and the rows' `nwp_init_time` is null. Either way the forecast was written, and today's partition checked in | Recover the `ecmwf_ens` partition. For today, the rerun sensor then reruns the forecast; for a past day, materialise that day's `live_solar_forecasts` partition |
| `day_run_incomplete` | The run the forecast used has, in some but not all of the farms' H3 cells, no rows; or, in some H3 cell, fewer than 51 members at some lead, a missing lead, a last lead short of 360 hours, or a null, NaN, or infinite value in a weather column the forecast reads | Forecast from the values present: the mean and spread are those of the members with a finite value, and a lead missing from every member is interpolated from its neighbours, except for radiation. A daylight half-hour left with no value for an input took the climatology quantiles, and `climatology_rows` counts it | Chase Dynamical.org, then re-materialise the `ecmwf_ens` partition and then the `live_solar_forecasts` partition once the complete run is republished |
| `climatology_rows` | Some daylight half-hours within the trained lead of the run used have no finite value from any member for an input: a radiation lead is missing or non-finite in every member, the farm's cell is missing, or the run stops short. The message counts them per time series | Filled those half-hours from the climatology quantiles | As for `day_run_incomplete` |
| `bundle_stale` | The day's run falls 2 or more months after the solar bundle's refit month, or 1 month after it and after the 7th of the month | Forecast with the old bundle | [Install the current month's solar bundle](#installing-a-new-solar-bundle) |

**Storage faults, report failures, and our own faults are handled as for the Primary substation
forecast.** The asset raises on a bundle that is missing or has an unknown format
version, component kind, quantile level, or input column, on output that fails the `PowerForecast`
contract, and on a partition whose 12:00 UTC origin is before the bundle's refit time.

### Installing a new solar bundle

**A solar bundle is installed with the steps of [Installing a new monthly
bundle](#installing-a-new-monthly-bundle), with three differences:**

- steps 1 and 5 use the [released solar bundles](#released-solar-bundles) table in place of the
  [released bundles](#released-bundles) table;
- step 2 runs the solar golden tests, which read the `nwp` table under `DATA_PATH_INTERNAL` and skip
  when the bundle holds no fixtures:

    ```bash
    BUNDLES_PATH=<bundles-dir> uv run pytest tests/test_solar_forecaster_golden.py
    ```

- the solar bundle records no `holidays` version and lists `holidays` in its manifest's
  `libraries_not_applicable` list, because the solar recipe reads no calendar.

### Released solar bundles

**This table maps each `model_release` of Solar farm neural net v1 to the refit that produced the
bundle.** The forecast rows carry the release number as `power_fcst_model_version`. The refit time
is the `refit_time_utc` field of the bundle's `manifest.json`, and the asset refuses a partition
whose 12:00 UTC origin is before the refit time. The experiment numbers are those of the
[nged-ml-research](https://openclimatefix.github.io/nged-ml-research/) repository. The research
commit is the first 8 characters of the manifest's `research_git.commit` field.

| `model_release` | Refit month | Refit time (UTC) | Research experiments | Research commit |
|---|---|---|---|---|
| 0 | 2026-12 | 2026-11-30 00:00 | 795 (first stage, arm A2), 807 (calibrator V-clean), 812 (refit and export) | `76b94691` |

**To find the training code behind a forecast row, look up the row's `power_fcst_model_version` in
this table, then open the listed experiments in the research repository.** The materialization
metadata of `live_solar_forecasts` also carries the full research commit as `research_commit`. The
research commit of release 0 is a commit on the branch of research's pull request 560, which was
squash-merged into the research repository's main branch as `074ad8728`. The commit `76b94691` is
therefore not in the history of the main branch, and GitHub serves `76b94691` from the pull
request's list of commits. The squash commit `074ad8728` holds the changes of that pull request.

## The daily wind forecast

**Trigger:** a Sentry event tagged `degraded_asset:live_wind_forecasts`, a missed check-in on the
`live-wind-forecasts` cron monitor, or a new wind bundle to deploy.

**`live_wind_forecasts` writes one 14-day forecast per day for each metered wind farm the bundle
names.** Each run writes 671 half-hourly rows per farm to the `power_forecasts` table, with
`power_fcst_init_time` at 12:00 UTC on the partition's day and valid times from 12:30 UTC that day
to 11:30 UTC 14 days later. The rows carry `experiment_name="wind_farm_forecaster"`,
`power_fcst_model_name="wind_forecaster"`, and `fold_id="live"`. The `power_fcst_model_version`
column holds the deployed wind bundle's `model_release`. The 13 quantile columns are in megawatts,
sorted, at least zero, and at most 1.025 times the farm's scale in the bundle. Re-materialising a
partition replaces that `power_fcst_init_time`'s rows of this asset only.

**The asset reads two inputs, and no power data:**

- the day's 00Z ENS run and the 13 daily runs before the day's run, in the farms' H3 cells, from the
  `nwp` table that `ecmwf_ens` writes;
- the bundle of the Wind farm neural net v2, the `wind_farm` subdirectory of the bundles
  directory, which the production image carries at `/app/bundles/wind_farm`.

**One neural network serves every half-hour, whether or not the weather is there.** The neural
network was trained with some of its weather masked. A masked row is a half-hour for which the run
used does not supply all the weather. A masked row's 10 weather inputs take the bundle's fill
values, and its `masked` input is 1.0. A half-hour is masked in three cases:

- no run in the 14 runs read is usable;
- the half-hour is more than 347.5 hours after the run used, which happens only when the run used
  is older than the day's run. A half-hour more than 347.5 hours after the run used measures its
  lead from the day's 00Z run, so every lead the neural network reads stays inside the range the
  neural network was trained on;
- the half-hour ends after the last native step before the run's first missing step. The first
  missing step is the earliest native step, up to the 354-hour step, at which any farm's H3 cell
  has no row for some member, or a null, NaN, or infinite value in a weather column the forecast
  reads. The masking starts one native interval before the first missing step: a NaN at the
  96-hour step masks every half-hour of every farm from the half-hour ending 93.5 hours after the
  run onwards.

**On release 0, a masked row's band is wider than a full-weather row's because of the neural
network, not because of the widening constant.** The read-out widens each mixture component's
standard deviation by a constant from the bundle: `widening_constant_k_masked` on a masked row, and
`widening_constant_k_full_weather` on any other row. Release 0's `widening_constant_k_masked`
(1.175) is a little below its `widening_constant_k_full_weather` (1.2). The neural network itself
gives a masked row a wider mixture: on the bundle's windiest fixture run, masking every row widens
the mean width of the band from the 10th to the 90th percentile by about a third.

**Read `nwp_init_time` in the run's metadata first.** `nwp_init_time` names the ENS run the
forecast's weather came from, as for the Primary substation forecast. `none` means the forecast took
no weather from any run, and every half-hour is a masked row: either no run in the 14 runs read was
usable, or a fault in the chosen run masked every half-hour, as one member missing from one cell at
the run's 3-hour step does. The rows' `nwp_init_time` column is null in both cases, so the rerun
sensor below reruns today's forecast once a repaired run lands. The metadata also gives `n_rows`,
`n_time_series`, the bundle's `model_release`, `research_commit`, `refit_month`, and
`n_masked_rows`, which counts the masked rows across all the farms. On a normal day
`n_masked_rows` is 0.

**The sensor `rerun_live_wind_forecasts_on_the_day_run` reruns today's forecast once the day's ENS
run lands late**, under the same rule as the [Primary substation forecast's
sensor](#the-daily-primary-substation-forecast). The sensor starts stopped, and [Step 16 of the AWS
runbook](aws.md#step-16-turn-on-the-schedules-and-verify-end-to-end) switches it on with the
schedules.

**A missed check-in on `live-wind-forecasts` means no wind forecast landed today.** The causes and
the first place to look are the same as for the Primary substation forecast's check-in, which
[The daily Primary substation forecast](#the-daily-primary-substation-forecast) describes.

**Each degradation reaches Sentry tagged `degraded_asset:live_wind_forecasts`.** Sentry groups the
events by kind. None of the three kinds stops the forecast:

| Kind | What happened | What the asset did | What to do |
|---|---|---|---|
| `day_run_missing` | The day's 00Z run was not in the `nwp` table when the forecast ran, or had no rows after its 09:00 UTC native origin in the farms' H3 cells | Forecast at once from the freshest usable run from the 13 days before the day's run, whose date and age in missed runs the message names. A run k days old supplies no weather for the last k days of the forecast, so those 48 × k half-hours per farm are masked rows, with their lead measured from the day's 00Z run. With no usable run, every half-hour is a masked row, and the rows' `nwp_init_time` is null. Either way the forecast was written, and today's partition checked in | Recover the `ecmwf_ens` partition. For today, the rerun sensor then reruns the forecast; for a past day, materialise that day's `live_wind_forecasts` partition |
| `day_run_incomplete` | The run the forecast used has, in some but not all of the farms' H3 cells, no rows; or, in some H3 cell, fewer than 51 members at some lead, a missing lead, a last lead short of 360 hours, or a null, NaN, or infinite value in a weather column the forecast reads | The asset masked every half-hour of every farm that ends after the last native step before the run's first missing step, and `n_masked_rows` counts those rows. A fault at the 360-hour step alone masks no half-hour. Where the faults mask every half-hour, the rows' `nwp_init_time` is null and the `nwp_init_time` metadata reads `none` | Chase Dynamical.org, then re-materialise the `ecmwf_ens` partition and then the `live_wind_forecasts` partition once the complete run is republished |
| `bundle_stale` | The day's run falls 2 or more months after the wind bundle's refit month, or 1 month after it and after the 7th of the month | Forecast with the old bundle | [Install a current wind bundle](#installing-a-new-wind-bundle) |

**Storage faults, report failures, and our own faults are handled as for the Primary substation
forecast.** The asset raises on a bundle that is missing or has an unknown format version, component
kind, quantile level, input column, or recipe constant. The asset also raises on output that fails
the `PowerForecast` contract, and on a partition whose 12:00 UTC origin is before the bundle's refit
time.

### Installing a new wind bundle

**A wind bundle is installed with the steps of [Installing a new monthly
bundle](#installing-a-new-monthly-bundle), with three differences:**

- steps 1 and 5 use the [released wind bundles](#released-wind-bundles) table in place of the
  [released bundles](#released-bundles) table;
- step 2 runs the wind golden tests, which skip when the bundle holds no fixtures and need no
  `DATA_PATH_INTERNAL`, because they read their weather from the bundle's fixtures:

    ```bash
    BUNDLES_PATH=<bundles-dir> uv run pytest tests/test_wind_forecaster_golden.py
    ```

- the wind bundle records no `holidays` or `pvlib` version and lists both in its manifest's
  `libraries_not_applicable` list, because the wind recipe reads no calendar and no sun position.

### Released wind bundles

**This table maps each `model_release` of Wind farm neural net v2 to the refit that produced the
bundle.** The forecast rows carry the release number as `power_fcst_model_version`. The refit time
is the `refit_time_utc` field of the bundle's `manifest.json`, and the asset refuses a partition
whose 12:00 UTC origin is before the refit time. The experiment numbers are those of the
[nged-ml-research](https://openclimatefix.github.io/nged-ml-research/) repository. The research
commit is the first 8 characters of the manifest's `research_git.commit` field.

| `model_release` | Refit month | Refit time (UTC) | Research experiments | Research commit |
|---|---|---|---|---|
| 0 | 2026-12 | 2026-12-01 00:00 | 814 (arm A, trained with missing weather), 818 (refit and export) | `25e9c475` |

**To find the training code behind a forecast row, look up the row's `power_fcst_model_version` in
this table, then open the listed experiments in the research repository.** The materialization
metadata of `live_wind_forecasts` also carries the full research commit as `research_commit`. The
research commit of release 0 is a commit on the branch of research's pull request 568, which was
squash-merged into the research repository's main branch as `92bdecebd`. The commit `25e9c475` is
therefore not in the history of the main branch, and GitHub serves `25e9c475` from the pull
request's list of commits. Experiment 818's folders in `92bdecebd` differ from `25e9c475` only in
the write-up, its figures, and a script that draws the charts, so the training code is in
`92bdecebd` on the main branch.

**No experiment in the research repository has scored the masked rows that fall more than 347.5
hours after the run used, when that run is older than the day's run.** The neural network was
trained with masked weather at every lead, but the masked rows of a stale run measure their lead
from the day's run. Research has not measured how well calibrated those rows are.

## Inspecting forecasts

Use the `view_forecasts` dashboard app — the same app that [Running the cross-validation pipeline
end-to-end](../cross-validation/dagster-workflow.md#inspecting-a-forecast-the-view_forecasts-dashboard)
uses to inspect backtest forecasts — on your laptop:

```bash
uv run marimo edit packages/dashboard/view_forecasts.py
```

Switch the **Data source** radio to `s3` (needs the git-ignored `packages/dashboard/.env.s3` holding
the read-only laptop credentials — see the [Configuration
reference](setup.md#at-a-glance-which-settings-for-which-environment)), pick a fold in the **Fold**
dropdown, then pick a time series and a forecast date/run. The **Fold** dropdown selects `live` when
the `power_forecasts` table holds live rows and the first fold otherwise. The `live` fold holds the
daily Primary substation forecasts, one run per day at 12:00 UTC. The plot
shows the forecast median inside three grey quantile bands (p1 to p99, p5 to p95, and p20 to p80)
against the observed power, from 24 hours before the forecast init time to 14 days after it.

Press **Reload data** to pick up runs written since you opened the app: the date and run selectors
move to the newest run, and your chosen time series is kept.

The dashboard reads whichever tables it needs directly via their `Settings` paths and renders on
demand, so it works identically whether each path is local or `s3://` — nothing runs on AWS, and
nothing is written anywhere.

## Backfilling a missed partition

If a scheduled tick was missed — the daemon was down, or a run failed — the two ingest assets and
the forecast recover differently:

- **`power_time_series_and_metadata`** needs nothing. The next hourly run downloads every file the
  downloaded-files list lacks, so it picks up whatever the missed run would have.
- **`ecmwf_ens`** has one partition per day. Materialise each missed day's partition from the
  Dagster UI (Assets → `ecmwf_ens` → select the partition → "Materialize"), or launch a backfill
  over a range of partitions. Re-materialising a partition that has already landed replaces it (see
  [Degraded input data](#degraded-input-data-nwp-feed-down-or-telemetry-stalled)).
- **`live_primary_substation_forecasts`** has the same daily partitions as `ecmwf_ens`. Materialise
  a missed day's partition once that day's `ecmwf_ens` partition has landed, in the same way. Select
  by name a partition whose earlier forecast was made from an older ENS run or from average weather,
  because the partition counts as materialised (see [The daily Primary substation
  forecast](#the-daily-primary-substation-forecast)).
- **`live_solar_forecasts`** has the same daily partitions too, and is backfilled the same way.
  Select by name a partition whose earlier forecast was made from an older ENS run or from the
  climatology table alone (see [The daily solar forecast](#the-daily-solar-forecast)).
- **`live_wind_forecasts`** has the same daily partitions too, and is backfilled the same way.
  Select by name a partition whose earlier forecast was made from an older ENS run or had every
  row masked (see [The daily wind forecast](#the-daily-wind-forecast)).

The rest of this section applies to every forecast asset, each with its own bundle.

**A backfill of the forecast sends no Sentry check-in, and does not retry a run more than 36 hours
old.** Only today's partition sends a check-in. When a backfill's own 00Z run is absent from the
`nwp` table, or has no rows after its native origin in the Primaries' H3 cells, the backfill is
forecast from the freshest usable run up to its own day and reports `day_run_missing` the same way.
A storage fault in a backfill more than 36 hours old fails the run at once.

**A backfill of a day before the deployed bundle's refit time needs an earlier bundle.** The asset
compares the partition's 12:00 UTC origin with the `refit_time_utc` field of the bundle's
`manifest.json`, which the [released bundles](#released-bundles) table (or, for the solar and wind
forecasts, the [released solar bundles](#released-solar-bundles) and [released wind
bundles](#released-wind-bundles) tables) lists. The refit trained on
rows whose origin is at or before that time, so a forecast from an earlier origin would have seen
the readings the forecast covers. The asset fails a partition whose origin is before the refit time
with a Dagster `Failure` that names the partition, the refit time, and the refit month, before the
asset writes any rows or sends a check-in. ECR keeps the earlier images. To backfill the day, deploy
an earlier image whose bundle's refit time is at or before the day's 12:00 UTC origin, materialise
the partition, and redeploy the current image.

**A backfill on or after the refit time replaces whatever rows an earlier bundle wrote for that
day.** A backfill, like any re-run, uses the bundle in the image deployed at the time of the
backfill, and the asset does not check which bundle wrote a day's rows. A backfill of the first days
of the refit month, for example, replaces the forecast that the previous month's bundle served live
on those days. The new rows carry the deployed bundle's `model_release` as
`power_fcst_model_version`, and the [released bundles](#released-bundles) table (or, for the solar
and wind forecasts, the [released solar bundles](#released-solar-bundles) and [released wind
bundles](#released-wind-bundles) tables) maps that number to the bundle's refit. Re-materialise a
day only when you mean to replace its forecast.

**A backfilled forecast sees the same weather as the live forecast unless a missing ENS run has
landed since, and its lags can differ.** A
backfill reads only the ENS runs initialised up to its own day's 00Z run, so its weather inputs are
the inputs the live run had, unless a run that was missing on the day has landed since. The
backfill's day and week lags read the cleaned power table as the table stands at the time of the
backfill. By then the table holds readings that NGED delivered late.
A Primary whose lag was missing at 12:00 UTC on the day can therefore have a lag in the backfill.
The backfilled forecast can then differ from the forecast the live run made.
