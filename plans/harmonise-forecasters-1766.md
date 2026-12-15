# Plan: harmonise the solar and Primary substation forecasters (issue 1766)

**The problem.** The two forecasters that serve a research bundle, `substation_demand_forecaster`
(Primary substation neural net v1) and `solar_forecaster` (Solar farm neural net v1), were built one
after the other and copy each other without sharing code. Each bundle loader repeats the manifest
handling. Each live asset repeats the weather-run choice, the run-completeness checks, the
degradation reports, the conversion to delivery rows, and the run metadata. Adding a forecaster
means editing about 12 places by hand (the Dagster definitions, the schedules, the Sentry constants,
two `Settings` fields, the `Dockerfile`, three deploy scripts, and four tests), and two tests in
`tests/test_sentry.py` keep passing when a new forecaster is left out. The wind forecaster planned
in PR 1769 has written no code yet, and batteries, hydro, and industrial estates may follow, so this
is the cheapest moment to fix the design before a third copy is made.

**The solution.** Four changes. Every forecast value stays identical, which the golden tests pin.
Everything else may change for the sake of one clean design (messages, the order of Sentry events,
run-metadata keys, the Sentry fingerprint strings), and each PR description lists each such change.

1. **A shared bundle header** (PR a, built). `forecaster_common.bundle` reads and checks
   `manifest.json` and `config.json` for every package.
2. **A forecaster interface and one generic asset** (PR b). Each package keeps its bundle loader,
   its feature building (`build_input_matrix` for the Primaries, `build_inputs` for the farms), its
   forward pass, and its architecture constants. The generic asset owns everything else: reading
   the weather and power, choosing the weather run and checking its completeness, running every
   degradation check under `guarded`, turning quantiles into delivery rows, and writing.
3. **A forecaster registry** (PR b). One `LiveForecaster` entry per deployment builds the asset, the
   job, the schedule, the rerun sensor, the Sentry names, and the tests' list of forecasters.
4. **One bundles setting** (PR c). `Settings.bundles_path` replaces the two bundle-path settings,
   and each registry entry's bundle sits at `<bundles_path>/<entry.name>/`.

After this, a new forecaster adds one package and one registry entry. The wind port then writes its
loader, its features, its forward pass, and its constants.

**Maintainer decisions (2026-12-15).** Three PRs. The names stored on `power_forecasts` rows stay
(`experiment_name`, `power_fcst_model_name`). Optimise for elegance, not for sameness with today's
messages and ordering. The solar power-climatology fill stays inside `solar_forecaster`. The
Primary forecaster keeps running on training-mean weather when no run is usable. The bundles stay
baked into the Docker image for version 1.0, with one `COPY --from=bundles`; moving them out of the
image is version 1.1.

## Verdict, size and departures

**Verdict: worth implementing, wider than the issue body.** Issue 1766 asks for a written
comparison, then a PR per worthwhile piece. The maintainer has asked for the solar and Primary
substation forecasters to be harmonised now, before the wind port writes code, with the wind plan
as the third caller to design against. The survey behind this plan is the issue's written
comparison; its findings are in "What is shared and what stays separate".

**Size: complex.** The five triggers:

- **What gets stored:** no change to values or schema. Every `power_forecasts` row keeps its
  `experiment_name`, `power_fcst_model_name`, and values. The golden tests pin the values.
- **The production serving path:** yes. Both live assets, both loaders, the weather-run choice, and
  the delivery rows change.
- **A degradation rule:** yes. The degradation checks move into shared code and one wording.
- **More than one defensible design:** yes (how far to share, where the registry lives, which
  units the quantiles cross the package boundary in).
- **Callers you could not name without searching:** yes (about 25 modules and 10 docs pages).

**Reviews:** both plan reviews and the three diff reviews in `implement-issue`. Every sub-agent runs
on Sonnet while credits are low.

**Departures from the issue body:**

- The issue scopes the examination to the two packages, the two assets, and the deploy path. This
  plan adds the Dagster wiring, `Settings`, and the tests that list forecasters.
- The issue suggests "a PR per piece". This plan proposes three PRs (question 1).
- The issue asks whether the ENS summary wrappers share anything. They share the
  `upsample_members` set-up and the wind-speed expression. Both move to `forecaster_common` with
  the wind port, not in PR b, because moving them risks a dtype change that the golden tests would
  have to catch. The wrappers themselves stay separate, because their remaining steps differ.

## What is shared and what stays separate

| Piece | Decision | Why |
|---|---|---|
| Manifest and `config.json` header, `read_json`, `check`, quantile-level check, release fields | Shared: `forecaster_common.bundle` (PR a, built) | Same code in both loaders |
| Site file | Separate: each package's loader maps its own file to the standard in-memory sites frame, whose schema `forecaster_common.served` defines | Research exports two file layouts; a shared reader would need key-name arguments until research exports one schema (question 2) |
| Weather-run choice and completeness checks | Shared: `forecaster_common.weather_run`, called by the generic asset and by the Primary `prepare` | The same criterion and the same five faults in both assets, in two copies of the code |
| `day_run_missing` and `day_run_incomplete` messages | Shared, one template per kind, with the package's `fallback` phrase | Both assets write the same report; only the fallback differs |
| Primary history-run checks (thermal-lag history) | Stay in `substation_demand_forecaster`, using the shared completeness test | Only the Primaries read history runs |
| Delivery rows: bounds in megawatts, 14-day window, stamp, validate | Shared: `forecaster_common.delivery`, called by the generic asset | Both assets repeat it; the seven stamped columns are identical; one place for the clamp |
| Quantiles in megawatts | Each package's `run` returns megawatts | Solar's `assemble` already does; the Primary `run` multiplies its fractions by `capacity_mw` |
| Quantile read-out from a Gaussian mixture | Stays `forecaster_common.mixture_quantiles`, called by packages | Solar's calibrator works on quantiles after the read-out |
| Weather features two forecasters need | In `forecaster_common`, as `sun_position` and `nwp_ens_processing` already are | Rule for new code (see below) |
| Features, forward pass, architecture constants | Separate, in each package | Different inputs and networks |
| Solar power-climatology fill | Stays in `solar_forecaster` | Issue 1776 may replace it by training the neural networks to cope with missing weather |
| Training-mean fallback for the Primaries | Stays in `substation_demand_forecaster` | Same reason; no climatology table goes into the Primary bundle |
| Asset reports, stamping, run metadata, schedules, jobs, rerun sensors | One generic asset and one factory, per registry entry | Same code with a different asset name |

**Duplicated feature code today.** The two packages repeat three things: the 10 m wind-component
names (`WIND_COMPONENTS`), the wind-speed expression `(u**2 + v**2).sqrt()`, and the
`upsample_members(... source_columns=SOURCE_COLUMNS | {component: component ...})` call that feeds
both ENS summaries. The wind port moves them to `forecaster_common`, not PR b, because moving them
risks a dtype change in a forward pass that PR b otherwise leaves alone. The sun-position wrappers
do not move: the
Primaries read `cos_zenith`, `sin_azimuth`, and `cos_azimuth` after a float32 round trip, and the
farms read elevation and a daylight flag, with different offsets, and both already call the shared
`solar_position`. The two `SOURCE_COLUMNS` tables differ (the Primaries read seven variables, the
farms five), so they stay. **The rule from now on: a weather feature that two forecasters need
lives in `forecaster_common`.** Wind-speed interpolation is the first new one, added when wind
lands.

## The forecaster interface (PR b)

**The interface sits between the Dagster asset and the forecaster package.** The asset knows
Dagster, Delta, Sentry, and the delivery contract. The package knows its bundle, its features, and
its neural network. Each package's bundle class satisfies one `typing.Protocol`, and one generic
asset drives every package the same way. The protocol is structural, not a parent class, because
beyond the header the loaders share nothing, and a template method would hide each loader's order
behind hooks.

**The forecast runs in two phases, so every input degradation reaches Sentry before the neural
network runs.** Today the Primary asset sends its input reports before the forward pass, so a
forward pass that raises on degraded input still leaves a Sentry event naming the cause. The
protocol therefore splits the work there: `prepare` builds the inputs and returns the input checks
with a `run` closure, the asset runs those checks, then calls `run()`, which runs the neural
network and returns the output checks. The weather checks run even earlier, before `prepare`,
because they need only the native rows.

**The shared modules** (all in `forecaster_common`, none imports Dagster or reads a Delta table):

- `served.py`, holding the types the protocol names:
    - `WeatherNeeds` (frozen): `columns`, `cells` (the sites' H3 cells), `oldest_run_days` (how many
      days of runs to read), and `fallback` (a noun phrase for what replaces missing weather:
      "training-mean weather" for the Primaries, "the climatology table" for the farms). A package
      with no weather sets `weather = None`.
    - `ServedSites` (a Patito model, the one definition of the standard sites frame):
      `time_series_id` (Int32), `capacity_mw` (Float64), `unit` (`MW` or `MVA`), and
      `max_fraction_of_capacity` (Float64, null when the bundle sets no upper clamp). Each package's
      loader builds its own frame from its site file and keeps whatever extra columns its features
      need (the farms' `altitude_m` and `pressure_pa`, the Primaries' `primary_index`, both
      packages' latitude, longitude, and H3 cell) on its bundle's own fields. The bundle class's
      `sites` property returns the bundle's `primaries` or `farms` frame selected and renamed to
      exactly the `ServedSites` columns, so `validate()` needs no allowance for superfluous
      columns, and the fields `primaries` and `farms` keep their names. The farms' `capacity_mw`
      comes from `farms.json`'s
      `power_scale_mw`, and the Primaries' from `primaries.json`'s `capacity_mw` (not its
      `effective_capacity_mw`).
    - `ServedForecast` (frozen): `quantiles_mw` (a frame of `time_series_id`, `valid_time`, and the
      13 delivery quantile columns, all Float64, in megawatts or megavolt-amperes), `checks`, and
      `metadata`. The Float32 cast happens only in `delivery_rows`.
    - `PreparedForecast` (frozen): `checks`, `metadata`, `weather_init_time: datetime | None`, and
      `run: Callable[[], ServedForecast]`. The `weather_init_time` is the run the forecast
      actually uses, which may differ from the run the asset chose (see `choose_weather_run`). The
      package's closure holds its inputs, so the type has no generic parameter.
    - **Metadata values are plain values or zero-argument callables.** The asset evaluates a
      callable under `guarded` and leaves the key out if it raises, so metadata that is computed
      under `guarded` today stays guarded. The Primary `incomplete_history_runs` is a callable,
      because `describe_history_run_faults` runs inside a guarded check today. Plain values stay
      allowed for metadata that is computed unguarded today: the Primary's counts of series and
      origins, and solar's `n_daylight_rows` and `n_climatology_rows`.
    - `ServedForecaster` (`typing.Protocol`), five members: `release: BundleRelease`;
      `weather: WeatherNeeds | None`; `sites`, a property returning `pt.DataFrame[ServedSites]`;
      `power_window(nwp_init_time) -> tuple[datetime, datetime] | None` (the window of cleaned
      power the package reads, from its own native origin, with an exclusive lower bound and an
      inclusive upper bound, `(lo, hi]`, as `_read_cleaned_power` reads it today; `None` for
      solar); and
      `prepare(*, nwp_init_time, weather_init_time, weather, cleaned_power) -> PreparedForecast`.
    - **A check is a `Callable[[], str | None]` in a `dict[str, ...]` named `checks`.** The key is
      the degradation kind. The callable returns the degradation message, or `None` when nothing is
      degraded. **Every check computes its values inside the callable**, so `guarded` catches a bug
      in that computation. The asset prepends its name to the message. Run-metadata keys come only
      from `PreparedForecast.metadata` and `ServedForecast.metadata`, which the package computes
      outside the checks.
- `weather_run.py`, from `defs/_live_forecast.py` and the two assets:
    - `choose_weather_run(native)` returns the latest `init_time` with a row more than 9 hours after
      it, or `None`. This is solar's rule today. The generic asset calls it on the native rows and
      passes the result to `prepare` as `weather_init_time`. The Primary `prepare` summarises the
      runs with `summarise_runs`, which keeps the valid times after each run's origin, and uses
      the asset's run only if that run is in the summary. A run can pass the 9-hour test on native
      rows and yet contribute nothing to the summary, and `build_input_matrix` raises on a
      `weather_init_time` that is not in the summary. So otherwise `prepare` takes the freshest run
      in the summary, or `None` if the summary is empty, and adds a check reporting that the
      asset's run was not used.
    - `describe_run_faults(*, native, init_time, cells, weather_columns)` is today's function,
      keeping today's full ENS lead window. It reports the five faults both assets test: missing
      cells, fewer than 51 members at a lead, a missing lead, a short run, and a null or
      non-finite value.
    - `weather_checks(*, native, nwp_init_time, weather_init_time, needs)` returns the
      `day_run_missing` and `day_run_incomplete` checks, with one message template per kind that
      names `needs.fallback`. The incomplete-run check judges the run the forecast used, whatever
      its age.
- `delivery.py`: `delivery_rows(*, quantiles_mw, sites, release, model_name, experiment_name,
  weather_init_time, nwp_init_time)`. It reads each series' `capacity_mw`, `unit`, and
  `max_fraction_of_capacity` from `sites`, then clips each quantile at zero for an `MVA` series and
  at `max_fraction_of_capacity × capacity_mw` where that is not null. It keeps valid times strictly
  after `power_fcst_init_time` and strictly before 14 days after it, appends the seven stamped
  columns (`ml_flow_experiment_id`, `nwp_init_time`, `power_fcst_model_name`, `experiment_name`,
  `power_fcst_model_version`, `power_fcst_init_time`, `fold_id`), casts to Float32, and validates
  against `PowerForecast`. The clip runs on the Float64 quantiles after the capacity multiplication,
  so the floor of an `MVA` series applies to megavolt-amperes, and the Float32 cast comes last.
  `delivery_rows` raises (our own bug, not the outside world) in two cases, with a message naming
  the forecaster: the quantiles frame is empty (a bundle with no sites), and a `time_series_id` in
  the quantiles is not in `sites`. The join with `sites` is an inner join after that check.
  `FORECAST_INIT_HOUR_UTC` and `FORECAST_HORIZON` move here from `defs/_live_forecast.py`.
  **The convention is megawatts at the package boundary.** Solar's `assemble` already returns
  megawatts, so it and its climatology table (stored in megawatts) are not rewritten. The Primary
  `run` multiplies its network's fractions by `capacity_mw` itself. The shared clamp stays in
  `delivery_rows` because the maintainer wants one place for it, and version 1.1 will harmonise
  "effective capacity" between the two bundles there. Solar sets `max_fraction_of_capacity` to the
  bundle's `quantile_cap` (1.025), and the Primaries set it null, because an upper clamp would
  change their forecast values. **The clamp changes no value today:** solar is already clamped in
  `calibrate` and `assemble`, and the Primaries set no upper clamp. **Solar keeps its climatology
  clip in `assemble`.** The shared
  clamp has no lower bound for a `MW` series, because the Primaries' `MW` series can be negative,
  and the climatology table is checked only for finiteness at load, so the clip in `assemble` is
  the only lower bound on solar's fallback rows. The clip inside `calibrate` stays too, because it
  precedes the sort and the seed average.

**Each package's `prepare` and `run` hold what its asset does today between the reads and the
write.**

- *Primary substation* (`PrimarySubstationBundle`). `prepare` receives the asset's
  `weather_init_time`, runs `summarise_runs`, picks the run to use as described under
  `choose_weather_run`, then runs `build_input_matrix` (in `features/_input_matrix.py`) and
  `build_expected_rows`. It returns the run it used as `weather_init_time`, and the history-run
  checks (`history_runs_missing`, `history_run_incomplete`), `primaries_without_readings`,
  `expected_weather_uncovered`, and the check that the asset's run was not used; their report
  functions move into `substation_demand_forecaster/degradation.py` as functions returning a message
  or `None`. `run` runs the network's `forecast`, multiplies the fractions by `capacity_mw`, and
  returns them. When no run is usable, `prepare` leaves the weather columns at their training means,
  as `build_input_matrix` does today.
- *Solar farm* (`SolarFarmBundle`). `prepare` runs `build_inputs`, and returns the asset's
  `weather_init_time` unchanged. `run` runs the three stage functions (`weather_to_power_quantiles`,
  `calibrate`, `assemble`) and returns the megawatt quantiles (clipped in `assemble`), the
  `climatology_rows` check, and the `n_daylight_rows` and `n_climatology_rows` metadata.

**`require_servable_bundle` stays in the Primary package for now, and stays out of `load_bundle`.**
It rejects a bundle whose `cams_columns_source` shows it was trained on real CAMS values, because
the live service has no CAMS feed. The golden tests replay fixtures with those CAMS values fed in,
so they must be able to load such a bundle. The Primary package therefore exports
`load_servable_bundle(path)`, which calls `load_bundle` and then `require_servable_bundle`. The
registry entry's `load_bundle` is `load_servable_bundle`, so the asset and `verify_bundle.py` need
no hook, while the golden tests and loader tests keep calling `load_bundle`. Version 1.1 deletes
both once production trains on ECMWF ENS alone (issue 1721).

**The registry entry names the deployment; the package names the architecture.** Each package
exports `KIND` (the bundle kind), `MODEL_NAME` (the stored `power_fcst_model_name`), and
`load_bundle`. The registry entry holds seven fields: `name`, `asset_name`, `experiment_name`,
`model_name` (the package's `MODEL_NAME`), `load_bundle`, `deps`, and `description`. The monitor
slug is `asset_name` with underscores replaced by hyphens, which gives today's
`live-primary-substation-forecasts` and `live-solar-forecasts`. The Sentry fingerprint is built from
the slug, and the job description from one template.

**The generic asset, `defs/live_forecast_assets.py`, builds one asset per registry entry.**
`live_forecast_asset(entry)` returns an `@asset` with `name=entry.asset_name` (so asset keys, stored
materialisations, and the rerun sensor's reads are unchanged), `description=entry.description`,
`tags=PRODUCTION_LAYER_TAGS`, `partitions_def=ecmwf_ens_partitions`, and `deps=entry.deps`
(`["ecmwf_ens", "clean_nged_power_data"]` for the Primaries, `["ecmwf_ens"]` for the farms). The
rerun sensor, and the entry's `ecmwf_ens` dependency, are derived from `"ecmwf_ens" in
entry.deps`.
`definitions.py` passes the built assets explicitly, because `load_assets_from_modules` finds only
module-level names. The body:

1. loads the bundle from `<bundles_path>/<entry.name>` with `entry.load_bundle`, and calls
   `refuse_a_forecast_before_the_refit_time(release=bundle.release, asset_name=...,
   partition_key=...)`, which changes signature to take `release: BundleRelease` in place of the
   four release fields;
2. calls `bundle.power_window(nwp_init_time)`, reads the ENS rows (if `bundle.weather` is not
   `None`) and the cleaned power (if the window is not `None`), each under `retry_transient_io`;
3. if `bundle.weather` is not `None`, calls `choose_weather_run` on the native rows, then sends the
   stale-bundle report and runs the shared `weather_checks` under `guarded`, logging and reporting
   each message. This step comes before `prepare`, so a `prepare` that raises still leaves these
   events. A package with no weather skips this step, writes `nwp_init_time` as null, records
   `"none"` in the metadata, and has no `ecmwf_ens` dependency;
4. calls `bundle.prepare(...)` with the chosen `weather_init_time`;
5. runs `prepared.checks` and evaluates `prepared.metadata`, each under `guarded`;
6. calls `prepared.run()`;
7. runs the served forecast's checks and metadata the same way;
8. calls `delivery_rows` with `prepared.weather_init_time` (the run the forecast used, not the run
   the asset chose) and `entry.model_name`, writes with `write_forecast` (which checks in to the
   entry's monitor), and returns `release_metadata(...)` merged with both metadata dicts, whose
   `nwp_init_time` is also `prepared.weather_init_time`.

**Behaviour changes, stated for the PR.** (a) The order of Sentry events within one run changes: the
stale-bundle report comes first, and solar's input reports come before its forward pass. Each event
is fingerprinted by kind, so grouping within a deployment does not change. (b) The `day_run_missing`
and `day_run_incomplete` messages change to one template per kind. (c) The incomplete-run check
judges the run the forecast used, so the Primary asset now checks a fallback run as well as the
day's run; a fallback run can then appear in both the `day_run_incomplete` and
`history_run_incomplete` reports. (d) The run-metadata keys come from the packages' metadata, so a
failing check no longer drops a key. (e) The Sentry fingerprint strings derive from the monitor
slug, so each deployment's open degradation issue is replaced by a new one once. (f) The
stale-bundle report's consequence sentence is one wording for every forecaster. (g) The Primary
asset's `nwp_init_time` metadata and the other keys may be renamed to one set across forecasters;
the rerun sensor parses `nwp_init_time` (`"none"` or `str(datetime)`), so that key and its format
stay unless the sensor changes in the same PR. (h) Solar's `day_run_missing` message loses its count
of half-hours beyond the run, and the solar tests assert the new text.

**What a reader gives up.** The asset body no longer names each forecaster's steps. A reader follows
`prepare` and `run` into the package, which read top to bottom, and the asset's seven steps are the
same for every forecaster.

### Direction for version 1.1 (recorded, not built)

**Production will take over training from `nged-ml-research`, and MLflow is being removed.** Then
the bundle stays as the artefact that training writes and serving reads. The manifest replaces the
MLflow model registry: it records the release, the refit month and time, the library versions,
production's own git commit, and the training scores. The cross-repository checks mostly go:
`require_servable_bundle`, each package's shared-constant checks, the old-key-name hints, and the
golden fixtures as cross-repository evidence. The `ServedForecaster` protocol may grow a `train`
step and replace `ml_core.BaseForecaster`. Then `build_input_matrix` and `build_inputs` must run on
bulk history as well as one origin. Version 1.1 also moves the bundles out of the image, so a weekly
refit needs no new image, and harmonises "effective capacity" in `delivery_rows`.

**PR b blocks none of that.** The protocol's attributes hold no per-run state. `prepare` receives
the origin as an argument and `power_window` is a function of it, so a bulk caller can call them
for many origins. The shared modules know nothing of Dagster, so a training job can import them.
The sites frame and the delivery step are the same for training and serving.

### One architecture, several bundles

**A registry entry is a deployment (one bundle, one asset), not an architecture, so one package can
serve several entries.** The maintainer expects the Grid Supply Point (GSP) and Bulk Supply Point
(BSP) forecasters to share one architecture with two sets of weights (not built in this work). They
become two registry entries that point at one package. Everything that differs per deployment is
keyed by the entry: the bundle directory (`entry.name`), the asset, the `experiment_name`, the
monitor slug, and the fingerprint. Two rules keep that true:

- The bundle kind names the architecture, and several entries may share one kind. The registry test
  asserts that names, slugs, and fingerprints are unique, and does not assert that kinds are. The
  kind cannot tell a GSP bundle from a BSP bundle, so the GSP and BSP work adds a check that an
  entry's bundle holds the expected sites (for example a `site_type` field in the site file).
- Nothing in a package hard-codes its site count or site list. Both packages read their sites from
  the bundle today, and the protocol's `sites` and `power_window` come from the bundle.

## Solution

### Walk through

**The happy path.** At 12:00 UTC the schedule that `defs/schedules.py` builds for the registry entry
`primary_substation` requests today's partition of `live_primary_substation_forecasts`, which
`live_forecast_asset` built from that entry. The asset joins `Settings().bundles_path` and the
entry's `name`, and calls the entry's `load_bundle`
(`substation_demand_forecaster.load_servable_bundle`). The loader calls
`forecaster_common.bundle.read_bundle_header(path=..., kind=KIND)` (built in PR a). That function
checks `bundle_format_version == "2"` and one component of kind `primary_substation_nn_v1`, reads
`config.json`, and returns a `BundleHeader` (`component_name`, `component`, `shared_files`,
`config`, `release`). The loader checks its own shared constants and the quantile levels with
`check_quantile_levels`, maps `primaries.json` to the standard sites frame, reads the standardisers
and weights, and returns a `PrimarySubstationBundle`, and `load_servable_bundle` then calls
`require_servable_bundle`. The asset refuses a partition before the refit time, reads the ENS rows
and the cleaned power that `weather` and `power_window` name, and chooses the weather run. It sends
the stale-bundle report and the weather checks, calls `prepare`, sends the input checks, calls
`run()`, and runs the output checks. Then `delivery_rows`, given the run `prepare` reports it used,
turns the megawatt quantiles into validated `PowerForecast` rows, `write_forecast` writes them, and
the asset returns the merged metadata. The solar asset is built by the same factory from the entry
`solar_farm`.

**The main branches.**

- *A missing or late day's run.* `choose_weather_run` returns an older run or `None`, and
  `weather_checks` returns the `day_run_missing` check, whose message names the package's
  `fallback`. The Primary package then runs on training-mean weather for what the run lacks, and
  the solar package fills daylight half-hours from its climatology. The asset sends the report
  through `report_degradation` with the entry's fingerprint, which holds no message text, so Sentry
  grouping is stable.
- *A package with no weather.* `weather` is `None`, and the asset skips the ENS read, the run
  choice, and the weather checks. The rows carry a null `nwp_init_time` and the metadata says
  `"none"`. The entry has no `ecmwf_ens` dependency, and the registry derives a rerun sensor only
  when the package declares weather, so a weatherless forecaster gets a job and a schedule but no
  sensor.
- *The rerun sensor.* `defs/schedules.py` builds one job and one schedule per registry entry, and a
  rerun sensor for each entry whose package declares weather, with explicit names (`<asset>_job`,
  `<asset>_schedule`, `rerun_<asset>_on_the_day_run`), because Dagster keys run history and sensor
  cursors by name.
  Hooks, cron, and the sensor's default status are as today.

**The main error paths.**

- A bundle that is missing, has another format version or kind, a wrong quantile level, or a
  missing key raises, and the run fails tagged `run_failed`. The Primary loader's kind check uses
  the shared `check`, so its wording matches the solar loader's.
- Every check runs under `guarded`, so a bug in a shared check is caught and reported and cannot
  stop the forecast. A forward pass that raises still leaves the input checks' Sentry events.
- A registry entry whose bundle directory is missing fails the run when the asset loads it, and
  fails the image check (PR c).

### What changes, file by file

**PR a (built, PR 1775).** `forecaster_common/bundle.py` holds `BUNDLE_FORMAT_VERSION`,
`BundleRelease` (`model_release`, `research_commit`, `refit_month`, `refit_time_utc`),
`BundleHeader`, `read_json`, `check`, `check_quantile_levels`, and `read_bundle_header(*, path,
kind) -> BundleHeader`. `PrimarySubstationBundle` and `SolarFarmBundle` carry `release:
BundleRelease`, and each package exports `KIND`. The loaders use the header and the shared checks,
and `verify_bundle.py`, the golden tests, and the loader tests follow.

**PR b.**

- `packages/forecaster_common/src/forecaster_common/`: new `served.py`, `weather_run.py`,
  `delivery.py`. The wind-speed expression and the `upsample_members` set-up stay where they are
  until the wind port.
- `packages/substation_demand_forecaster/`: `PrimarySubstationBundle` satisfies `ServedForecaster`
  (its `prepare` and `run`, its `degradation.py`, the mapping from `primaries.json` to the sites
  frame, `MODEL_NAME`, and `load_servable_bundle`). The
  asset's `contract_rows`, `_read_native_nwp`, and report functions move out of `defs/`.
- `packages/solar_forecaster/`: `SolarFarmBundle` satisfies `ServedForecaster`, with the mapping
  from `farms.json` to the sites frame and `MODEL_NAME`; `assemble` keeps its climatology clip.
- `src/nged_substation_forecast/defs/forecasters.py` (new): `LiveForecaster` (frozen) with `name`,
  `asset_name`, `experiment_name`, `model_name`, `load_bundle`, `deps`, and `description`, and
  `LIVE_FORECASTERS` holding the two entries (`experiment_name`
  `primary_substation_demand_forecaster` and `solar_farm_forecaster`). Functions derive the monitor
  slug, the fingerprint, and the job description from an entry.
- `defs/_live_forecast.py`: gains `report_degradation`, `report_bundle_staleness`, and
  `release_metadata`; loses what moved to `forecaster_common`. `defs/live_forecast_assets.py`
  (new) holds `live_forecast_asset(entry)`. The two per-forecaster asset modules are deleted.
- `defs/schedules.py`, `definitions.py`, `_sentry.py`: a factory returns the job, schedule, and
  rerun sensor per entry; the slug and fingerprint helpers live in `defs/forecasters.py`, and
  `_sentry.py` imports nothing from `defs/forecasters.py` (the module that imports every forecaster
  package), so its constants are removed and the callers use the helpers.
- Tests (see "Tests").

**PR c.** The smallest change that lets one bundles directory reach the image and the checks:

- `packages/contracts/src/contracts/settings.py`: `primary_substation_bundle_path` and
  `solar_bundle_path` become `bundles_path`, defaulting to `<local_artifacts_path>/bundles`. The
  asset reads `<bundles_path>/<entry.name>`.
- The `Dockerfile` copies one named build context `bundles` to `/app/bundles/` with a single
  `COPY --from=bundles`, keeps today's excludes (`--exclude=fixtures --exclude=**/*.pt`), and sets
  `BUNDLES_PATH`. `verify_bundle.py`'s `NOT_SHIPPED_*` checks still apply.
- `build_and_verify_image.sh` and `push_and_deploy_image.sh` take one bundles directory in place
  of two bundle directories. The build script stages real directories with `rsync --copy-links`,
  because a Docker build context does not follow symlinks that point outside it. `_image_tag.sh`
  keeps today's tag, `<commit>-d<demand model_release>-s<solar model_release>`, reading
  `<dir>/primary_substation/manifest.json` and `<dir>/solar_farm/manifest.json`. The tag therefore
  still names exactly two bundles, and the wind port adds one segment to it.
- `verify_bundle.py` takes a bundle path and a registry entry name, and checks the bundle against
  that entry's package. The build script runs it for each subdirectory of the bundles directory,
  naming the subdirectory as the entry.

### Reuse of existing code

- `forecaster_common` already holds the code the forecasters share, so that no forecaster package
  imports another; the new modules go there.
- `defs/_live_forecast.py` already holds the shared asset helpers (`guarded`, `retry_transient_io`,
  `write_forecast`, `refuse_a_forecast_before_the_refit_time`).
- `defs/schedules.py` already has `_rerun_on_the_day_run` and `_rerun_description`, parameterised by
  asset name; the factory wraps them.
- `forecaster_common.mixture_quantiles` stays the quantile read-out the packages call.
- No registry exists today. `defs/_tags.py` holds `PRODUCTION_LAYER_TAGS`, which is not
  per-forecaster.

### Design-philosophy check

- **Inherent stability.** Every degradation path stays: the same kinds, every check under
  `guarded`, and no raise for absent or stale input. A package with no weather skips the weather
  step without raising. Raising stays reserved for our own faults (an unservable bundle, a
  contract violation, a partition before the refit time). Because `guarded` swallows a bug in a
  shared check, the tests assert each moved check's message, not only its kind.
- **Telemetry names the fault.** The registry derives each deployment's fingerprint and monitor
  slug, and every message carries the asset name.
- **Design principle 2 (complexity belongs offline).** The serving path loses its copied helpers
  and gains no step.
- **Design principle 5 (everything around the model is general-purpose).** The scheduling,
  telemetry, weather-run choice, and delivery around each forecaster become general-purpose.
- Serves `H1` (a service that mostly runs itself) by making the third and later forecasters cheaper
  to add without a missed wiring step.

### Tests

**The safety net is the golden tests, run before and after each PR against the real bundles.**
`tests/test_substation_demand_forecaster_golden.py` and `tests/test_solar_forecaster_golden.py`
skip in CI. The implementer runs both, with the main checkout's data, before the first commit (to
record the baseline) and after each PR. After PR c, the run uses `BUNDLES_PATH` pointing at a
directory holding `primary_substation` and `solar_farm` symlinks to the same bundles. A run that
reports only skips counts as not run. Both must pass within their `max_relative` tolerance.

**Each package gets two kinds of golden test.** The existing stage-by-stage golden tests stay and
keep calling the package functions directly, which localises a failure to one stage. Each package
also gets one end-to-end golden test that drives `prepare`, `run()`, and `delivery_rows` and
compares the delivered rows with the fixtures, so the Primary multiplication moving into `run` is
inside what it pins. Two details apply to the Primary end-to-end test:

- `outputs_contract.parquet` is written before the MVA zero floor, so the test applies that floor
  to the fixture before comparing.
- The test needs a servable bundle, and `load_bundle` stays free of `require_servable_bundle` so
  that the stage-by-stage tests can load a bundle trained on real CAMS values. The deployed
  bundle's `config.json` holds `cams_columns_source` `"arm drop"`, the servable value, so the test
  loads it with `load_servable_bundle`. If the implementer finds a deployed bundle that is not
  servable, the test calls `load_bundle` instead, skips the servable check, and says why in a
  comment.

New tests, each failing on `main` today. PR a's tests (`test_bundle.py` for `read_bundle_header`)
are built.

- A test per package that `power_window` returns `(lo, hi]`: the lower bound is excluded and the
  upper bound included.
- `forecaster_common` tests for `weather_run`: `choose_weather_run` picks the freshest run with a
  row after its native origin and returns `None` for no run; each of the five faults appears in
  `describe_run_faults` for a constructed run; `weather_checks` returns the exact message for a
  missing run and an incomplete run, naming the `fallback` phrase.
- `delivery` tests: an `MVA` series is clipped at zero and a `MW` series is not;
  `max_fraction_of_capacity` clips the top quantile and a null leaves it; the window excludes the
  origin and the 14th day; the seven columns have today's dtypes; the MVA floor applies after the
  capacity multiplication (a negative fraction times capacity is floored at zero, a positive one is
  not changed); an empty quantiles frame raises with a message naming the forecaster; a
  `time_series_id` in the quantiles but not in `sites` raises. Fails on `main`: no module.
- `tests/test_forecasters.py`: every registry entry's `load_bundle` loads that package's synthetic
  bundle and the bundle's kind matches the package's `KIND`; every entry's `model_name` equals its
  package's `MODEL_NAME`; every entry has a job and a schedule in `definitions`, and a rerun sensor
  exactly when `"ecmwf_ens" in entry.deps`; for each entry, `"ecmwf_ens" in entry.deps` equals
  `bundle.weather is not None` on that entry's test bundle, so the two cannot drift apart; no two
  entries share a name, slug, or fingerprint; the derived slugs equal
  `live-primary-substation-forecasts` and `live-solar-forecasts`; with `ServedForecaster` marked
  `@runtime_checkable`, `isinstance(bundle, ServedForecaster)` holds for each loaded bundle; each
  bundle's `sites` validates against `ServedSites` without extra columns; the registry's entry names
  equal the two subdirectory names `_image_tag.sh` reads. The uniqueness test guards the third
  entry, since two entries cannot clash today.
- `tests/test_sentry.py`: the crontab drift guard and the failure-hook test iterate over the jobs
  and schedules that `definitions.py` loads, so a forecaster left out of the factory fails the test.
  Mutation check: deleting one entry's schedule from the factory output fails it.
- `tests/test_live_forecast_assets.py`, with a stub forecaster satisfying the protocol: a check that
  raises is caught by `guarded` and the forecast is still written; a `run` that raises after
  `prepare` still leaves the input checks' Sentry events sent; a stub with `weather=None` runs
  without reading `nwp`; a native run that passes the 9-hour test but contributes nothing to the
  summary does not raise, and the Primary `prepare` falls back to the freshest summarised run and
  reports the mismatch; a `prepare` that raises still leaves the weather checks' Sentry events; a
  `metadata` callable that raises leaves out its key and the forecast is still written. Fails on
  `main`: no generic asset. A further test has a stub `prepare` return a `weather_init_time`
  different from the run the asset chose, and asserts that `delivery_rows` and the `nwp_init_time`
  metadata carry the returned value.
- `substation_demand_forecaster/tests/test_degradation.py` and the solar equivalent: each moved
  check returns its exact message for a constructed input and `None` when nothing is degraded.
- PR c: `tests/test_image_tag.py` and `tests/test_verify_bundle.py` exist today and change: the
  first runs the tag script on one bundles directory and asserts the tag changes when either
  manifest's `model_release` changes, and the second checks a bundle against the named entry instead
  of two bundle paths. `packages/contracts/tests/test_settings.py` asserts the `bundles_path`
  default and that the old fields are gone.

Changed tests: every test that imports the moved functions or the two bundle-path settings (about 12
modules). About 15 to 20% of the two asset test modules' 1,550 lines change: they patch attributes
of the deleted modules (`report_asset_degradation`, `forecast`, `contract_rows`, `_read_native_nwp`,
`_read_cleaned_power`, `ASSET_NAME`, `choose_weather_run`), and `monkeypatch.setattr` raises on a
missing attribute. The patches move to the new homes. The golden tests call `_read_native_nwp`,
`choose_weather_run`, and `contract_rows` from the asset module and move to the shared equivalents.
`refuse_a_forecast_before_the_refit_time` takes `release: BundleRelease` in place of four release
fields, so its tests change too. Tests that pinned message wording or report order only to match
`main` are rewritten to the new wording, or deleted where they pin nothing else. The solar tests
assert the new `day_run_missing` text, which has no count of half-hours.

### Docs to update

- `docs/live_service/operations.md`: the bundle install steps, the golden-test commands
  (`BUNDLES_PATH`), the image-tag paragraph, and the degradation table's wording.
- `docs/live_service/aws.md`: the build and push commands take one bundles directory; the image path
  `/app/bundles/<name>`.
- `docs/live_service/setup.md`: the `BUNDLES_PATH` setting.
- `docs/live_service/sentry.md`: where the monitor slugs are derived.
- `docs/architecture/production-deployment.md` and `docs/architecture/overview.md`: the registry,
  the generic asset, and the bundles setting.
- `docs/architecture/why-dagster-not-airflow.md` and `docs/live_service/operations.md`: the wording
  that describes each asset's steps, which is now the generic asset's steps.
- `CLAUDE.md`: the package table (`forecaster_common` gains bundle reading, weather-run checks, and
  delivery) and the asset list's bundle-path settings.
- The three package READMEs, `scripts/README.md`, the golden-test docstrings, and the `_sentry.py`
  docstring.
- The `port-research-model` skill is rewritten afterwards, in its own PR, around this design.

### Verification commands

The green-before-push set from `implement-issue`, plus, for each PR:

```bash
BUNDLES_PATH=<dir of symlinks> uv run pytest \
  tests/test_substation_demand_forecaster_golden.py tests/test_solar_forecaster_golden.py
uv run dagster definitions validate -m nged_substation_forecast.definitions
uv run mkdocs build --strict
```

The golden run must report passes, not skips. PR c also runs
`scripts/deploy/build_and_verify_image.sh <bundles-dir>` with the deployed releases. Read the
changed docs pages' rendered HTML.

## Risks and open questions

1. **One PR or three?** Recommendation: three PRs, merged in order, each green and each running the
   golden tests. (a) The packages' bundle header (built, PR 1775). (b) The interface, the shared
   weather-run and delivery modules, the registry, the generic asset, schedules, and Sentry. (c)
   The bundles setting and the deploy scripts. PR b is the large one; it could split into the
   shared modules and the generic asset if review needs it.
2. **One site-file schema needs a research export.** The farms' file has no `unit`, and the two
   files name the H3 cell and the capacity differently (`primaries.json` holds `h3_res_5` and
   `capacity_mw`; `farms.json` holds `h3_cell` and `power_scale_mw`). Each loader maps its own
   file, and the farms' `unit` is `MW`. Ask research to export one site-file schema; a shared
   reader is worth writing only then. The research repository's change is not needed for version
   1.0.
3. **Names stored in `power_forecasts` stay as they are.** `experiment_name` and
   `power_fcst_model_name` are on every stored row, so renaming either splits one forecaster's
   history. The package name `substation_demand_forecaster` breaks the naming rule but equals the
   stored `power_fcst_model_name`. Recommendation: rename neither; the port skill records the
   stored names as fixed.
4. **`Settings` loses two fields for one (PR c only).** `contracts` holds `Settings`, which uses
   `extra="forbid"` and reads `.env`, so after PR c a `.env` that still holds
   `PRIMARY_SUBSTATION_BUNDLE_PATH` or `SOLAR_BUNDLE_PATH` makes every `Settings()` call raise. The
   workstation's `.env` holds both. PR c's description and the operations guide tell every operator
   to replace them with `BUNDLES_PATH`. Recommendation: keep `extra="forbid"`, because the loud
   failure stops a stale path being used.
5. **The Primary forecaster now checks a fallback run for incompleteness.** The change is behaviour
   decision (c) above; the alternative is a flag that skips the check for a fallback run, which
   keeps today's single report and adds a parameter.
6. **The registry lives in `defs/forecasters.py`.** It imports every forecaster package, and
   `forecaster_common` is imported by them, so putting it in `forecaster_common` would be an import
   cycle. The deploy scripts reach it through `uv run`, so it may import Dagster.
7. **Wind.** The wind port adds one registry entry and one package that satisfies
   `ServedForecaster`, with its loader, features, forward pass, and constants. It adds no asset
   module and does not touch `Settings`, `Dockerfile`, or `test_sentry.py`. The deploy scripts
   change only by one more image-tag segment. Its wind-speed interpolation goes into
   `forecaster_common`.

## Review log

### Simplicity review (Sonnet)

Accepted:

- `forecaster_common.bundle` cut from about 90 lines to about 45: no `BundleHeader` class, no
  shared error-converting context manager, no shared weights loader.
- The Primary substation loader keeps its exception types; the plan no longer changes a missing
  file from `FileNotFoundError` to `ValueError`.
- No new `solar_forecaster.forecast()` wrapper; the solar asset keeps its three calls.
- `tests/test_sentry.py` derives its lists from Dagster's loaded definitions, not from the registry
  alone.
- The bundles directory (PR c) is now an explicit decision for the maintainer (question 2).

Rejected:

- *Replace the registry with a schedules factory plus tests derived from Dagster.* The deploy
  scripts, `verify_bundle.py`, and the image tag also need the list of forecasters, and they run
  outside Dagster; the registry is the one place all three read.
- *Skip the renames.* The maintainer asked for the two packages to be harmonised so that the port
  skill can name one pattern; the renames are mechanical, and the golden tests and type checker
  catch a missed one.
- *Keep the four release fields separate and pass them as keyword arguments.* A `BundleRelease`
  field lets every shared asset helper take one argument; the tests build bundles through the
  loaders, so the change reaches few test lines.
- *Put the golden-test helpers in `tests/conftest.py`.* The repository already keeps shared test
  helpers in `tests/_*.py` modules, and `conftest.py` is for fixtures.

### Correctness review (Sonnet)

Accepted:

- A `.env` still holding the two old variables makes `Settings()` raise after PR c, because of
  `extra="forbid"`; question 4 now says so and says how operators switch.
- The day-run-missing and incomplete-run reports differ in more than a tail sentence; they stay in
  each asset, and only `report_degradation` and the stale-bundle call are shared. The plan's
  reason for unchanged Sentry grouping is corrected: the fingerprint holds no message text.
- The shared-module test asserted `ValueError` on a missing key, which contradicted keeping the
  conversion in each loader; the test now expects `KeyError`.
- `check_quantile_levels` takes a `name`; the two error-message changes in the loaders are stated.
- The registry gains `require_servable` and `count_time_series`, so `verify_bundle.py` needs no
  branch on the kind; the walk through names `require_servable_bundle` again.
- The build script runs the registry listing with `uv run`, and a test checks that the registry
  imports no Dagster.
- `rsync` needs `--copy-links`, and an anchored `/fixtures/` exclude to match the `Dockerfile`.
- Two "fails on `main`" claims were wrong (the `d3-s7` tag value, the wrong-directory bundle);
  the tests section now says which parts are new.
- `stamp_rows` appends seven columns, not nine, after the Primary substation capacity join and
  clamp, in today's order and dtypes.
- Missed callers and docs added: `test_settings.py`, `scripts/README.md`, golden-test docstrings,
  the asset tests' environment variables, and the `_sentry.py` docstring.
- The factory keeps names, hooks, cron, interval, default status, and descriptions explicitly.

Rejected: none.

### Maintainer discussion (2026-12-15)

The maintainer asked whether a common forecaster interface, sub-classed by each forecaster, would
help. The plan adds a structural interface (`ServedForecaster`, a `typing.Protocol`) and one
generic asset factory to PR b, and keeps bundle loading as shared functions rather than parent-class
methods. `ml_core.BaseForecaster` (train, predict, save, load on `AllFeatures`) stays as it is for
the R&D path; whether to retire it belongs to issue 1739.

### Interface correctness review (Sonnet)

Accepted:

- The protocol could not carry the cleaned-power window, which depends on the package's native
  origin; `InputWindow.power` now carries the window, computed by the package.
- Checks bound to values computed in `forecast` would make today's guarded computations unguarded;
  every check now computes inside `check()`, and metadata that a check computes travels in its
  `CheckOutcome`.
- One `forecast()` returning every check would lose the Primary substation asset's Sentry events
  when the forward pass raises on degraded input; the protocol now has two phases, `prepare` and
  `forecast`, and the input checks run between them.
- `deps` differ per asset and come from the entry; the generic asset logs each warning; assets are
  passed explicitly to `Definitions`; the metadata format of `nwp_init_time` is kept.
- The asset tests need more change than stated (about 15 to 20% of 1,550 lines); the plan now
  lists the patched attributes.
- `weather_run_days` was ambiguous; `InputWindow.oldest_weather_run` replaces it.

Rejected: none.

### Maintainer note (2026-12-15): GSP and BSP bundles

The GSP and BSP forecasters are expected to share one architecture with two sets of weights. The
plan now treats a registry entry as a deployment and lets several entries share one package and one
bundle kind (section "One architecture, several bundles"). Nothing for those forecasters is built in
this work.

### Maintainer discussion (2026-12-15, second round)

1. Optimise for elegance, not sameness: message wording, report order, Sentry text, run-metadata
   keys, and log lines may change; forecast values may not.
2. Share more, for many forecaster types: the weather-run choice and completeness checks, the
   delivery rows, one site-file schema, and a rule that a weather feature two forecasters need
   lives in `forecaster_common`; packages keep features, forward pass, and constants.
3. The solar power-climatology fill stays in `solar_forecaster`, and the Primary forecaster keeps
   its training-mean fallback with no climatology table in its bundle.
4. Version 1.1 direction (recorded, not built): production takes over training, the manifest
   replaces the MLflow registry, the cross-repository checks mostly go, and `ServedForecaster` may
   grow a `train` step.
5. PR c shrinks to one `bundles_path` setting; the tag letters, `tag_letter`, and the registry loop
   in `verify_bundle.py` go. Bundles stay baked into the image for version 1.0, with one `COPY
   --from=bundles`, and moving them out is version 1.1 (this settles the former question 2).
6. Kept: three PRs, the registry, the two-phase `prepare` and `forecast`, lazily computed checks
   under `guarded`, degradations as data, and the stored names.

### Simplicity review, second draft (Sonnet)

1. Megawatts convention and shared clamp: partly accepted. Each package's `run` returns
   megawatts; solar's `assemble` and climatology table are not rewritten. `delivery_rows` keeps
   the one shared clamp, reading `capacity_mw`, `unit`, and `max_fraction_of_capacity` from the
   standard sites frame. Solar's climatology clip in `assemble` is removed if the golden tests
   pass, and kept otherwise. Rejected part: the review's proposal to drop the shared clamp,
   because the maintainer wants one place for it and version 1.1 harmonises effective capacity
   there.
2. Checks as a dictionary of callables: accepted. `Degradation`, `CheckOutcome`, and
   `DegradationCheck` are deleted; metadata comes only from the prepared and served forecasts.
3. `InputWindow` replaced by `weather` and `power_window`: accepted, with one `fallback` phrase in
   `WeatherNeeds` feeding one message template per kind.
4. `prepare` returns `PreparedForecast(checks, metadata, run)`: accepted. The protocol has five
   members, with no generic parameter, and the forecast still runs in two phases.
5. Smaller registry entry: accepted. Six fields; the monitor slug, fingerprint, and job
   description are derived; `kind` and `model_name` are package constants; `count_time_series` is
   dropped; `require_servable_bundle` runs at the end of the Primary `load_bundle`; the registry
   lives in `defs/`, and the "imports without Dagster" test and its risk are gone. The fingerprint
   strings change once (behaviour change (e)).
6. No shared `read_sites`: partly accepted. Each loader maps its own file to the standard sites
   frame, defined once in `forecaster_common/served.py`; the research export of one site-file
   schema stays an open question. Added to the frame: `max_fraction_of_capacity`, so the shared
   clamp needs no sixth protocol member.
7. `choose_weather_run` instead of a parity test: accepted in substance. `summarise_runs` takes
   many runs and returns summaries, so it cannot call `choose_weather_run` itself; the Primary
   `prepare` calls `choose_weather_run` on the native rows, and no parity test is written.
8. PR c reduced: accepted. One setting, one `COPY`, the `BUNDLES_PATH` docs, and the smallest
   script changes. The image tag keeps today's scheme (two segments, read from two fixed
   subdirectories), and `verify_bundle.py` takes a bundle path and an entry name.
9. Folded into 3.

### Maintainer decision (2026-12-15, third round)

Question 2 is resolved: bundles stay baked into the image for version 1.0, with one
`COPY --from=bundles`; moving them out is version 1.1.

### Correctness review, third draft (Sonnet)

1. Order of the generic asset: accepted. The weather-run choice, the stale-bundle report, and the
   weather checks run before `prepare`. The Primary `prepare` uses the asset's run only if the
   summary holds it, else the freshest summarised run or `None`, and reports the mismatch. A test
   covers a run that passes the 9-hour test but contributes nothing.
2. Solar's climatology clip: accepted. It stays in `assemble`. The `capacity_mw` mapping is stated
   per file, and risk 2 names which file holds which keys.
3. Golden tests: accepted. Both drive `prepare`, `run()`, and `delivery_rows` end to end.
4. Guarded metadata: accepted. Metadata values may be callables evaluated under `guarded`; the
   Primary `incomplete_history_runs` is one.
5. Folded into 1.
6. Weatherless forecasters: accepted. Step 3 is conditional, `nwp_init_time` is null, and the
   registry derives the rerun sensor only for forecasters with weather.
7. Empty `run()` result: accepted. `delivery_rows` raises, naming the forecaster; a test covers it.
8. Unknown `time_series_id`: accepted. `delivery_rows` raises before an inner join; a test covers
   it.
9. Solar's missing-run message: accepted. It loses its count of half-hours; behaviour change (h).
10. `_sentry.py` import cycle: accepted. The helpers live in `defs/forecasters.py`.
11. `test_image_tag.py` and `test_verify_bundle.py`: accepted, listed as changed. A test ties the
    registry's entry names to the two subdirectory names `_image_tag.sh` reads.
12. Docs list: accepted. Two pages added; the skill stays deferred.
13. Dockerfile excludes and symlinks: accepted. Today's excludes stay, and the build script stages
    real directories.
14. Protocol check: accepted. A `@runtime_checkable` protocol with an `isinstance` assertion
    replaces the `ty` assignment; the uniqueness test is described as a guard for the third entry.
15. Float64 quantiles: accepted. The Float32 cast happens only in `delivery_rows`, and a test pins
    the MVA floor after the multiplication.

### Final review before PR b (Sonnet)

1. `LiveForecaster` gains `model_name`, so the entry has seven fields; the field lists and the
   entry test follow.
2. `PreparedForecast` gains `weather_init_time`, the run the forecast used. The asset passes that
   value, not its own choice, to `delivery_rows` and to the `nwp_init_time` metadata. The Primary
   mismatch check stays.
3. `describe_run_faults` keeps today's full ENS lead window, and the `lead_hours` parameter is gone.
4. The rerun sensor and the `ecmwf_ens` dependency derive from `"ecmwf_ens" in entry.deps`. A test
   asserts that this equals `bundle.weather is not None` for each entry.
5. Golden tests: the stage-by-stage tests stay, and each package gains one end-to-end test. The
   Primary test applies the MVA zero floor to the fixture first. `require_servable_bundle` stays out
   of `load_bundle`; the package exports `load_servable_bundle`, which the registry uses. The
   deployed bundle's `cams_columns_source` is `"arm drop"`, so it is servable.
6. The clause saying `assemble` loses its climatology clip is deleted; the clip stays.
7. `sites` is a property on each bundle class returning `primaries` or `farms` selected and
   renamed to the `ServedSites` columns only; the fields keep their names.
8. `power_window` returns `(lo, hi]`, as `_read_cleaned_power` reads today.
9. `tests/_golden.py` and `tests/_bundle_test_data.py` are cut from PR b.
10. `max_fraction_of_capacity` stays, and the plan says it changes no value today. The wind-speed
    expression and the `upsample_members` set-up move to the wind port, not PR b.
11. "The Primary `forecast` multiplies" becomes "`run`", and
    `refuse_a_forecast_before_the_refit_time` changes signature to take `release: BundleRelease`.
