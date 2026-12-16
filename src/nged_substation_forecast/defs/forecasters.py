"""The live forecasters: one `LiveForecaster` entry per deployed bundle.

A registry entry names a deployment, which is one bundle and one Dagster asset. The generic asset
`live_forecast_asset` builds the asset from the entry, `defs/schedules.py` builds its job,
schedule, and rerun sensor, and the tests list the forecasters from `LIVE_FORECASTERS`. A new
forecaster adds one package that satisfies `forecaster_common.served.ServedForecaster` and one
entry here. Several entries may share one package, each with its own bundle.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from forecaster_common.served import ServedForecaster
from solar_forecaster import MODEL_NAME as SOLAR_MODEL_NAME
from solar_forecaster.serving import load_served as load_served_solar_farms
from substation_demand_forecaster import MODEL_NAME as PRIMARY_SUBSTATION_MODEL_NAME
from substation_demand_forecaster.serving import load_served as load_served_primaries
from wind_forecaster import MODEL_NAME as WIND_MODEL_NAME
from wind_forecaster.serving import load_served as load_served_wind_farms

PRIMARY_SUBSTATION_DESCRIPTION: Final[str] = """\
Forecast the 16 Primaries' demand for 14 days from the freshest usable 00Z ECMWF ENS run.

**What it reads and writes.** The partition is a day of ``ecmwf_ens_partitions``. The asset reads
that day's 00Z ENS run and the 14 daily runs before it from the ``nwp`` Delta table that
``ecmwf_ens`` writes, and the Primaries' cleaned readings from the ``cleaned_power_time_series``
table that ``clean_nged_power_data`` writes. It loads the bundle of Primary substation neural net
v1. The Primaries and their capacities come from the bundle, never from the
``TimeSeriesMetadata`` table. It writes to ``power_forecasts``, under ``experiment_name``
``primary_substation_demand_forecaster`` and ``fold_id`` ``"live"``, with ``power_fcst_init_time``
at 12:00 UTC on the partition's day. Each row's ``nwp_init_time`` names the ENS run the weather
came from, and is null for a forecast from average weather. A re-run replaces that
``power_fcst_init_time``'s rows.

The weather comes from the freshest usable run initialised at or before the day's run. A run is
usable when it has at least one row after its own 09:00 UTC native origin in the Primaries' H3
cells. The usable run is normally the day's own run.

**When it runs.** ``live_primary_substation_forecasts_schedule`` fires it at 12:00 UTC, after
``ecmwf_ens_schedule`` (10:30 UTC) has normally written the day's run. The asset never waits for
the day's run: it forecasts from whatever the ``nwp`` table holds. The sensor
``rerun_live_primary_substation_forecasts_on_the_day_run`` reruns today's partition once
``ecmwf_ens`` has materialised today's partition and the latest forecast was written without the
day's run. On success for today's partition, the asset sends a check-in to the Sentry cron monitor
``live-primary-substation-forecasts``, which alarms if no check-in arrives by 17:00 UTC.

**What a degraded run looks like.** Each of these reaches Sentry tagged
``degraded_asset=live_primary_substation_forecasts``, before the neural network runs. The kind of
degradation names the Sentry issue:

- ``bundle_stale``: the day's run falls two or more months after the bundle's refit month, or one
  month after it and past the 7th of the month. The forecast uses the old bundle, and its offset
  is held at the last knot's value.
- ``day_run_missing``: the day's run is absent, or has no rows after its native origin in the
  Primaries' H3 cells. The asset forecasts at once from the freshest usable older run, naming that
  run and its age in missed runs. The input rows after the older run's last lead, and any input
  the older run lacks, take the training mean. With no usable run in the 15 runs read, the
  forecast is made from average weather: every weather input takes its training mean, and the
  rows' ``nwp_init_time`` is null. Either way the forecast is written, and today's partition
  checks in.
- ``day_run_incomplete``: the run the asset chose, however old, has fewer than 51 members at a lead,
  a missing lead, a short run, a missing cell, or a null, NaN, or infinite weather value, judged
  cell by cell. The forecast uses the values present and the report names the faults.
- ``weather_run_not_summarised``: the run chosen has a row more than 9 hours after its
  initialisation, but every such row lies more than 360 hours after initialisation, past the last
  valid time the ENS summary keeps. The forecast uses the freshest run that the summary holds, or
  average weather. The weather checks describe the chosen run, while this report, the rows'
  ``nwp_init_time``, and the metadata name the run the forecast used.
- ``history_runs_missing``: a history run, one of the 13 daily runs before the day's run, is
  missing. The thermal-lag and solar-gain columns are computed from the history that remains, as
  research computes them, the lags' expected-weather rows fall back to the next-freshest run, and
  the report names the missing runs.
- ``history_run_incomplete``: a history run is incomplete, by the same five tests as the day's
  run. The thermal-lag and solar-gain columns and the expected-weather rows use the values
  present, and the report names the runs and their faults. An older run used in place of the
  day's run can appear in this report and in ``day_run_incomplete``.
- ``expected_weather_uncovered``: no ENS run covers some of the lags' expected-weather rows. Those
  rows read zeros, and the report counts them.
- ``primaries_without_readings``: a Primary has no cleaned reading in the 7 days the lags read,
  which end 1 day before the native origin. Its day and week lags read the missing encoding, and
  the report names the Primary.

A day or week lag with no cleaned reading makes the neural network read the missing encoding,
which it was trained with, and the forecast degrades towards the lag-free forecast. A single
missing lag is not reported, because stale telemetry has its own check,
``power_data_is_fresh``; ``day_lag_missing_fraction`` and ``week_lag_missing_fraction`` in the
output metadata give the share of input rows whose lag is missing.

A passing storage fault in a read of the ``nwp`` or ``cleaned_power_time_series`` table, or in the
write, is retried every 30 minutes, up to ``MAX_RETRIES`` (8) times in all, with a Sentry warning
on the first retry; ``TRANSIENT_READ_ERRORS`` and ``TRANSIENT_WRITE_ERRORS`` name the errors
retried. A backfill of a partition whose 00Z run is more than 36 hours old does not retry.

A bundle that is missing, has an unknown format version, or was trained on CAMS values the service
cannot reproduce raises, because that is a deployment fault of ours. So does a partition whose
12:00 UTC origin is before the bundle's ``refit_time_utc``, because the bundle was trained on the
readings that forecast would cover. A backfill reads the ENS runs initialised up to its own day,
so it sees the weather the live forecast saw, unless a run that was missing on the day has landed
since. The backfill's lags can differ from the live run's lags, because late telemetry is now on
disk.
"""

SOLAR_DESCRIPTION: Final[str] = """\
Forecast the metered solar farms for 14 days from the freshest usable 00Z ECMWF ENS run.

**What it reads and writes.** The partition is a day of ``ecmwf_ens_partitions``. The asset reads
that day's 00Z ENS run and the 13 daily runs before it from the ``nwp`` Delta table that
``ecmwf_ens`` writes, in the farms' H3 cells. It loads the bundle of Solar farm neural net v1,
which names the farms, and reads no power data, because the neural network has no power input. It
writes to ``power_forecasts``, under ``experiment_name`` ``solar_farm_forecaster`` and ``fold_id``
``"live"``, with ``power_fcst_init_time`` at 12:00 UTC on the partition's day: 671 half-hours per
farm. Each row's ``nwp_init_time`` names the ENS run the weather came from, and is null for a
forecast wholly from the climatology table. A re-run replaces that ``power_fcst_init_time``'s
rows.

**How it forecasts.** The weather comes from the freshest usable run initialised at or before the
day's run, where a run is usable when it has at least one row after its own 09:00 UTC native
origin in the farms' H3 cells. Every daylight half-hour that run covers within the trained lead of
347.5 hours passes through both stages of the neural network: ``weather_to_power``, then the
calibrator. A daylight half-hour no run covers takes the farm's climatology quantiles from the
bundle, for that month and half-hour of day. A night half-hour, with the sun at or below the
horizon at the half-hour's midpoint, is zero.

**When it runs.** ``live_solar_forecasts_schedule`` fires the asset at 12:00 UTC, after
``ecmwf_ens_schedule`` (10:30 UTC) has normally written the day's run. The asset never waits for
the day's run. The sensor ``rerun_live_solar_forecasts_on_the_day_run`` reruns today's partition
once ``ecmwf_ens`` has materialised today's partition and the latest forecast was written without
the day's run. On success for today's partition, the asset sends a check-in to the Sentry cron
monitor ``live-solar-forecasts``, which alarms if no check-in arrives by 17:00 UTC.

**What a degraded run looks like.** Each of the four degradations below reaches Sentry tagged
``degraded_asset=live_solar_forecasts``. The kind of degradation names the Sentry issue:

- ``bundle_stale``: the day's run falls two or more months after the bundle's refit month, or one
  month after it and past the 7th of the month. The asset forecasts with the old bundle.
- ``day_run_missing``: the day's run is absent, or has no rows after its native origin in the
  farms' H3 cells. The asset forecasts at once from the freshest usable older run, naming that run
  and its age in missed runs. A run k days old does not reach the last k days of the forecast
  within the trained lead, so the daylight half-hours of those days take the climatology
  quantiles. With no usable run in the 14 runs read, every daylight half-hour takes the
  climatology quantiles, and the rows' ``nwp_init_time`` is null. Either way the forecast is
  written, and today's partition checks in.
- ``day_run_incomplete``: the run used has fewer than 51 members at a lead, a missing lead, a short
  run, a missing cell, or a null, NaN, or infinite weather value, judged cell by cell. The forecast
  takes the mean and spread of the members with a finite value, interpolates a lead missing from
  every member except for radiation, and the report names the faults.
- ``climatology_rows``: a daylight half-hour within the run's trained lead has no finite value from
  any member for an input (under a missing radiation lead, in a missing cell, or past a short
  run's end). That half-hour takes the climatology quantiles, and the report counts the
  half-hours per time series.

``n_climatology_rows`` and ``n_daylight_rows`` in the output metadata give the count of daylight
half-hours filled from the climatology table, and of daylight half-hours in all.

A passing storage fault in the ``nwp`` read or in the write is retried every 30 minutes, up to
``MAX_RETRIES`` (8) times in all, with a Sentry warning on the first retry. A backfill of a
partition whose 00Z run is more than 36 hours old does not retry, and sends no check-in.

A bundle that is missing or has an unknown format version, component kind, quantile level, or
input column raises, because that is a deployment fault of ours. So does a partition whose 12:00
UTC origin is before the bundle's ``refit_time_utc``, because the bundle was trained on the
readings that forecast would cover. A backfill reads the ENS runs initialised up to its own day,
so it sees the weather the live forecast saw, unless a run that was missing on the day has landed
since.
"""

WIND_DESCRIPTION: Final[str] = """\
Forecast the metered wind farms for 14 days from the freshest usable 00Z ECMWF ENS run.

**What it reads and writes.** The partition is a day of ``ecmwf_ens_partitions``. The asset reads
that day's 00Z ENS run and the 13 daily runs before it from the ``nwp`` Delta table that
``ecmwf_ens`` writes, in the farms' H3 cells. It loads the bundle of Wind farm neural net v2,
which names the farms, and reads no power data, because the neural network has no power input. It
writes to ``power_forecasts``, under ``experiment_name`` ``wind_farm_forecaster`` and ``fold_id``
``"live"``, with ``power_fcst_init_time`` at 12:00 UTC on the partition's day: 671 half-hours per
farm. Each row's ``nwp_init_time`` names the ENS run the weather came from. ``nwp_init_time`` is
null when the forecast takes no weather from any run: when no run is usable, and when a fault in
the chosen run masks every half-hour, as one member missing from one cell at the run's 3-hour step
does. A re-run replaces that ``power_fcst_init_time``'s rows.

**How it forecasts.** The weather comes from the freshest usable run initialised at or before the
day's run, where a run is usable when it has at least one row after its own 09:00 UTC native
origin in the farms' H3 cells. One neural network, trained with some weather masked, serves every
half-hour of every farm. A half-hour whose weather the run does not supply in full is a masked
row: its 10 weather inputs take the bundle's fill values, its ``masked`` input is 1.0, and its
quantiles are read out with the bundle's ``widening_constant_k_masked`` in place of
``widening_constant_k_full_weather``.

**Which half-hours are masked.** A half-hour is masked when no run is usable, when it falls more
than 347.5 hours after the run used, or when it ends after the last native step before the run's
first missing step. The first missing step is the earliest native step, up to the 354-hour step,
at which a farm's H3 cell lacks a row for any of the 51 members, or holds a null, NaN, or infinite
weather value. A farm's H3 cell absent from the run altogether makes the run's first step its first
missing step. A masked half-hour more than 347.5 hours after the run used, or of a forecast with
no usable run, measures its lead from the day's 00Z run.

**When it runs.** ``live_wind_forecasts_schedule`` fires the asset at 12:00 UTC, after
``ecmwf_ens_schedule`` (10:30 UTC) has normally written the day's run. The asset never waits for
the day's run. The sensor ``rerun_live_wind_forecasts_on_the_day_run`` reruns today's partition
once ``ecmwf_ens`` has materialised today's partition and the latest forecast was written without
the day's run. On success for today's partition, the asset sends a check-in to the Sentry cron
monitor ``live-wind-forecasts``, which alarms if no check-in arrives by 17:00 UTC.

**What a degraded run looks like.** Each of the three degradations below reaches Sentry tagged
``degraded_asset=live_wind_forecasts``. The kind of degradation names the Sentry issue:

- ``bundle_stale``: the day's run falls two or more months after the bundle's refit month, or one
  month after it and past the 7th of the month. The asset forecasts with the old bundle.
- ``day_run_missing``: the day's run is absent, or has no rows after its native origin in the
  farms' H3 cells. The asset forecasts at once from the freshest usable older run, naming that run
  and its age in missed runs. A run k days old supplies no weather for the last k days of the
  forecast, so those 48 × k half-hours per farm are masked rows. With no usable run in the 14 runs
  read, every half-hour is a masked row, and the rows' ``nwp_init_time`` is null. Either way the
  forecast is written, and today's partition checks in.
- ``day_run_incomplete``: the run used has fewer than 51 members at a lead, a missing lead, a short
  run, a missing cell, or a null, NaN, or infinite weather value, judged cell by cell. The asset
  masks every half-hour of every farm that ends after the last native step before the run's first
  missing step, and the report names the faults. A fault at the 360-hour step alone masks no
  half-hour. Where the faults mask every half-hour, the rows' ``nwp_init_time`` is null and the
  ``nwp_init_time`` metadata reads ``none``, so the rerun sensor reruns today's partition once a
  repaired run lands.

``n_masked_rows`` in the output metadata counts the masked rows across every farm.

A passing storage fault in the ``nwp`` read or in the write is retried every 30 minutes, up to
``MAX_RETRIES`` (8) times in all, with a Sentry warning on the first retry. A backfill of a
partition whose 00Z run is more than 36 hours old does not retry, and sends no check-in.

A bundle that is missing or has an unknown format version, component kind, quantile level, input
column, or recipe constant raises, because a bad bundle is a deployment fault of ours. So does a
partition whose 12:00 UTC origin is before the bundle's ``refit_time_utc``, because the bundle was
trained on the readings that forecast would cover. A backfill reads the ENS runs initialised up to
its own day, so it sees the weather the live forecast saw, unless a run that was missing on the day
has landed since.
"""


@dataclass(frozen=True)
class LiveForecaster:
    """One deployed forecaster: one bundle, one Dagster asset, one Sentry monitor."""

    name: str
    """The bundle's directory name, which also names the deployment."""
    asset_name: str
    """The Dagster asset's name, which is also the name of its job and schedule."""
    experiment_name: str
    """The `experiment_name` of every row the asset writes, naming the family of forecasts."""
    model_name: str
    """The `power_fcst_model_name` of every row, the package's `MODEL_NAME`."""
    load_served: Callable[[Path], ServedForecaster]
    """Reads the bundle in a directory, and raises unless the live service can serve it."""
    deps: tuple[str, ...]
    """The upstream assets. A forecaster that reads weather lists `ecmwf_ens`."""
    description: str
    """The operator's account of the asset, which the Dagster UI renders."""

    @property
    def monitor_slug(self) -> str:
        """The slug of the Sentry cron monitor the asset checks in to."""
        return self.asset_name.replace("_", "-")

    @property
    def degraded_fingerprint(self) -> str:
        """The root of the Sentry fingerprint of the asset's degradations.

        The caller adds the kind of degradation and `Settings.sentry_environment`, so that each
        kind in each deployment is one ongoing issue. Each event carries a synthesised exception,
        which has no stack trace. The exception's message names the ENS run, so grouping on the
        message would open a new issue every day.
        """
        return f"nged-{self.monitor_slug}-degraded"

    @property
    def reads_weather(self) -> bool:
        """Whether the asset reads `ecmwf_ens`, whose day's partition a rerun sensor watches."""
        return "ecmwf_ens" in self.deps

    @property
    def job_description(self) -> str:
        """The operator's one-line summary of the asset's job."""
        return (
            f"Materialise {self.asset_name} for the partition's day: forecast 14 days from the"
            " freshest usable 00Z ECMWF ENS run (normally the day's own run), degrading rather"
            " than failing when the run is missing or incomplete, and write the 13 quantiles to"
            " power_forecasts at the 12:00 UTC origin."
        )


LIVE_FORECASTERS: Final[tuple[LiveForecaster, ...]] = (
    LiveForecaster(
        name="primary_substation",
        asset_name="live_primary_substation_forecasts",
        experiment_name="primary_substation_demand_forecaster",
        model_name=PRIMARY_SUBSTATION_MODEL_NAME,
        load_served=load_served_primaries,
        deps=("ecmwf_ens", "clean_nged_power_data"),
        description=PRIMARY_SUBSTATION_DESCRIPTION,
    ),
    LiveForecaster(
        name="solar_farm",
        asset_name="live_solar_forecasts",
        experiment_name="solar_farm_forecaster",
        model_name=SOLAR_MODEL_NAME,
        load_served=load_served_solar_farms,
        deps=("ecmwf_ens",),
        description=SOLAR_DESCRIPTION,
    ),
    LiveForecaster(
        name="wind_farm",
        asset_name="live_wind_forecasts",
        experiment_name="wind_farm_forecaster",
        model_name=WIND_MODEL_NAME,
        load_served=load_served_wind_farms,
        deps=("ecmwf_ens",),
        description=WIND_DESCRIPTION,
    ),
)
