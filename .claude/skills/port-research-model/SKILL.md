---
name: port-research-model
description: >-
  How to port a forecasting neural network from the `nged-ml-research` repository into this
  repository's production code: how the one generic live forecast asset runs every forecaster
  through the `ServedForecaster` protocol, the order of work between research and production, the
  format-2 bundle and the `manifest.json` fields production checks (run `verify_bundle.py` on every
  export), the naming rule and the stored names that never change, the steps of a port (a package
  with `bundle.py`, `degradation.py`, and `serving.py`, one `LiveForecaster` registry entry, the
  build-script entry list, golden tests, docs) and what a port does not write, the rules every
  production forecaster follows (one neural network per forecast type, degrade never raise, checks
  under `guarded`, NGED's 13 delivery quantiles, a `model_release` bump per refit, anonymised
  generator data), one architecture serving several deployments such as GSP and BSP, and the traps
  the Primary substation and solar ports met. Load before planning or implementing the serving of
  a new research model, a new bundle kind, or a new deployment of an existing package, before
  asking research to export a bundle, and before reviewing such a port.
---

# Port a research model into production

**A port re-implements the inference recipe of one research neural network in production, as a
package that one generic Dagster asset drives.** Production imports nothing from `nged-ml-research`.
Research exports a bundle, a directory that carries the weights, the standardisers, every constant
of the recipe, and golden fixtures. Production rebuilds every input column from its own `nwp` and
`cleaned_power_time_series` tables, so the golden fixtures are the only defence against a difference
between research's features and production's features.

**Two ports have shipped, and both run through the same asset code.** Primary substation neural net
v1 is served by `packages/substation_demand_forecaster`, and Solar farm neural net v1 by
`packages/solar_forecaster`. Read the solar package first, because it is the smaller of the two and
has no power input. [Issue 1768 (Serve the wind forecast for the three metered wind farms from the
wind bundle)](https://github.com/openclimatefix/nged-substation-forecast/issues/1768) tracks the
wind port, under [issue 1733 (Serve the wind and solar neural-network forecasts in the live
service)](https://github.com/openclimatefix/nged-substation-forecast/issues/1733). **Treat both
ports as worked examples, not as templates.** Where a port's design breaks a [design
principle](https://openclimatefix.github.io/nged-substation-forecast/design-philosophy/design-principles/),
raise the design with the maintainer in the plan instead of copying the design.

## How the live service runs a forecaster

**A port writes a package and one registry entry; the shared code does everything else.** The
registry `LIVE_FORECASTERS` in `src/nged_substation_forecast/defs/forecasters.py` holds one
`LiveForecaster` per deployment. From each entry, `defs/live_forecast_assets.py` builds the asset,
`defs/schedules.py` builds the job, the 12:00 UTC schedule, and the rerun sensor, and the entry
derives its own Sentry monitor slug and degradation fingerprint from `asset_name`. An entry holds
seven fields: `name`, `asset_name`, `experiment_name`, `model_name`, `load_served`, `deps`, and
`description`.

**The package's side of the boundary is the `ServedForecaster` protocol** in
`packages/forecaster_common/src/forecaster_common/served.py`. A package satisfies the protocol with
a frozen dataclass wrapping its bundle, such as `ServedSolarFarms` or `ServedPrimaries`, and exposes
a `load_served(path)` that reads the bundle and wraps it. The protocol has five members:

- `release`: the bundle's `BundleRelease` (`model_release`, `research_commit`, `refit_month`,
  `refit_time_utc`);
- `weather`: a `WeatherNeeds` naming the `nwp` columns, the sites' H3 cells, how many days of
  older runs to read, and the fallback phrase the messages use ("the climatology table",
  "training-mean weather"), or `None` for a forecaster that reads no weather;
- `sites`: the standard `ServedSites` frame, with `time_series_id`, `capacity_mw`, `unit` (`MW` or
  `MVA`), and `max_fraction_of_capacity` (null for no upper bound);
- `power_window(nwp_init_time)`: the window `(lo, hi]` of cleaned power to read, or `None`;
- `prepare(...)`: builds the inputs and returns a `PreparedForecast` holding the input checks, the
  run metadata, the run whose weather the forecast actually uses, and a `run` closure.

**The generic asset runs every forecast in the same order, so every input degradation reaches Sentry
before the neural network runs.** `forecast_partition` loads the bundle from
`<BUNDLES_PATH>/<entry.name>`, refuses a partition whose 12:00 UTC origin is before
`refit_time_utc`, reads the weather and chooses the freshest usable run with
`forecaster_common.weather_run.choose_weather_run`, and reads the cleaned power. The asset then runs
the shared checks (`bundle_stale`, `day_run_missing`, and `day_run_incomplete`), calls `prepare`,
runs the package's input checks and metadata, calls `run`, and runs the output checks and metadata
that `run` returns in its `ServedForecast`. Last, `forecaster_common.delivery.delivery_rows` bounds
the quantiles, keeps the 671 half-hours after the origin, stamps the identifying columns, casts to
Float32, and validates `PowerForecast`, and the asset writes the rows and checks in to Sentry.

**A check is a callable that returns a message or `None`, keyed by its kind of degradation.** The
kind names the Sentry issue. The asset runs every check, and every callable metadata value, under
`guarded`, so a bug in a check is reported and the forecast still runs. A check therefore computes
its values inside the callable, never before returning the dictionary.

## The rules every production forecaster follows

- **One neural network per forecast type, with no if-then switching between forecasting models.**
  One neural network is trained to cover every case. A climatology table for half-hours no weather
  run covers, or the training mean for a missing weather input, is a degradation fallback under the
  inherent-stability rules, not a second forecasting model.
- **Degrade, never raise, on input the outside world gets wrong.** A missing or incomplete ENS run
  gives a forecast from an older run, from climatology, or from training means, with a `WARN`-level
  degradation report. Raise only on our own faults: a missing or unservable bundle (the loader
  raises `ValueError`), a partition before the bundle's refit time, and output that breaks the
  `PowerForecast` contract. See [inherent
  stability](https://openclimatefix.github.io/nged-substation-forecast/design-philosophy/inherent-stability/).
- **Every degradation check and every computed metadata value runs under `guarded`.** Return them
  from `prepare` or `run` as callables, and the generic asset does the rest.
- **Serve NGED's 13 delivery quantiles**, `contracts.common.DELIVERY_QUANTILES`: 0.01, 0.02, 0.05,
  0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.95, 0.98, and 0.99. The loader calls
  `forecaster_common.bundle.check_quantile_levels` on the bundle's `quantile_levels` and raises on
  any difference. `run` returns the quantiles in megawatts (or megavolt-amperes).
- **Every refit raises `model_release` by one.** Research sets the number in `manifest.json`, the
  forecast rows carry the number as `power_fcst_model_version`, and the image tag carries the number
  of every bundle in the image.
- **Never publish an NGED generator's time series with its name or ID.** The fixtures of a solar or
  wind bundle hold real metered generator output, so fixtures never go in git: they stay in the
  private data folder. The solar port's charts label the sites "Farm 1" to "Farm N" and carry no
  calendar dates.

## The order of work

1. **Research and production agree the bundle before production writes a loader.** Research exports
   each bundle from an experiment in `nged-ml-research`. Ask for the format-2 layout below, with
   fixtures at several origins (at least one origin with a missing input, and a weekend or a holiday
   where the recipe reads a calendar), not one.
2. **Run `scripts/deploy/verify_bundle.py` on every export, before writing the plan and again before
   deploying.** Both served bundles failed its library check when first deployed: a manifest
   recorded `torch` 2.14.1 against a lockfile of 2.15.0, and the solar manifest
   neither recorded a `holidays` version nor listed `holidays` as not applicable. A manifest of the
   wrong shape otherwise fails only at the image build, after the code is written. Run the script
   with `uv run python scripts/deploy/verify_bundle.py <bundle-dir> <entry name>` once the registry
   entry exists, and check the manifest by hand against the fields below until then.
3. **Plan with `plan-issue`.** A new bundle kind is a complex issue: the port changes what gets
   stored (new rows in `power_forecasts`), touches the production serving path, adds degradation
   rules, and admits more than one defensible design (what goes in `forecaster_common`). A new
   deployment of an existing package (see "One architecture, several deployments") is smaller, but
   still stores new rows.
4. **Implement with `implement-issue`, and write the golden test and its tolerance rule first.**
   Build against a provisional bundle if research's release bundle is not ready, but do not merge
   until the golden test has passed against the release bundle.
5. **Follow the steps of a port below**, then run `scripts/deploy/build_and_verify_image.sh` with
   the release bundle.
6. **After the first live run, check the run's metadata** in the Dagster UI: `n_rows`,
   `n_time_series`, `nwp_init_time`, `model_release`, `research_commit`, and `refit_month`. The
   rerun sensor starts stopped, so the operator switches the sensor on when switching on the
   schedule.

## The bundle, format version 2

**A bundle is a plain directory with its own `README.md`, which describes the recipe step by step.**
`forecaster_common.bundle.read_bundle_header(path=, kind=)` reads the parts every bundle shares and
raises unless the format version is `BUNDLE_FORMAT_VERSION` (`"2"`), the manifest holds exactly one
component, and that component's `kind` is the package's `KIND`. The bundle's files:

- `manifest.json`, whose fields production reads or checks: `bundle_format_version`,
  `model_release`, `refit_month`, `refit_time_utc` (the refit's look-ahead boundary, not the time
  of the export), `training_cutoff_utc`, `research_git.commit`, `components.<name>.kind`, the seeds
  and files of each component, `shared_files` (including `config`), `fixture_origins`, and `sha256`,
  the hash of every other file. For libraries, the manifest records `torch` in `library_versions`.
  Each of `holidays` and `pvlib` is either recorded in `library_versions` or listed in
  `libraries_not_applicable`. A manifest that records `holiday_calendar_sha256` and
  `holiday_calendar_years` is checked on the England bank-holiday calendar instead of the `holidays`
  version. A one-stage component lists `seeds` and `files` directly (the Primary substation bundle);
  a component of several stages lists them under `stages.<stage>` (the solar bundle).
- `config.json`: every constant. `shared` holds the constants of the contract and the grid, and
  `components.<name>.<stage>` holds each stage's constants, among them `quantile_levels`.
- A site file, such as `farms.json` or `primaries.json`, with each site's `time_series_id`,
  location, H3 cell, and power scale. Each package maps its own site file to the `ServedSites`
  frame, because the two files name the H3 cell and the capacity differently; a shared reader is
  worth writing only once research exports one site-file schema.
- `components/<kind>/`, or `components/<kind>/<stage>/` for a component of several stages:
  `columns.json` (the input columns in order), `standardisers.json`, and `weights/seed<N>.npz`. The
  `seed<N>.pt` copies are for research only, and the image leaves them out.
- `fixtures/<name>/origin=<date>/`: the raw ENS members, the half-hourly members, the ENS summary,
  the input matrix with a `raw__<column>` and a `std__<column>` for every input column, each seed's
  raw outputs and quantiles, and the contract rows in megawatts. The image leaves the fixtures out.
- `reference_check.py`: the research repository's standalone forward pass and quantile read-out,
  which reproduces the fixtures from the `raw__` columns. The script does not rebuild the `raw__`
  columns, so only production's golden test checks production's features.

## Naming

**Derive every name from the model's display name, which states the site type, "neural net", and a
version: "Solar farm neural net v1".** Write the display name in full in prose, never a bare "v1".

| Name | Rule | Solar | Primary substation |
|---|---|---|---|
| Display name | `<Site type> neural net v<N>` | Solar farm neural net v1 | Primary substation neural net v1 |
| Bundle kind (`KIND`) | `<site_type>_nn_v<N>` | `solar_farm_nn_v1` | `primary_substation_nn_v1` |
| Package, and `MODEL_NAME` | `<forecast type>_forecaster` | `solar_forecaster` | `substation_demand_forecaster` |
| Registry entry `name`, and the bundle directory under `BUNDLES_PATH` | `<site_type>` | `solar_farm` | `primary_substation` |
| `experiment_name` | `<site type>_forecaster` | `solar_farm_forecaster` | `primary_substation_demand_forecaster` |
| Asset | `live_<forecast type>_forecasts` | `live_solar_forecasts` | `live_primary_substation_forecasts` |
| Job, schedule, and sensor (derived) | `<asset>_job`, `<asset>_schedule`, `rerun_<asset>_on_the_day_run` | `live_solar_forecasts_schedule` | `live_primary_substation_forecasts_schedule` |
| Sentry cron monitor (derived) | the asset name in kebab case | `live-solar-forecasts` | `live-primary-substation-forecasts` |
| Sentry fingerprint root (derived) | `nged-<monitor slug>-degraded` | `nged-live-solar-forecasts-degraded` | `nged-live-primary-substation-forecasts-degraded` |
| Power scale in the site file | `power_scale_mw`, in megawatts | `power_scale_mw` | `capacity_mw` |
| Stage names | what the stage does, in snake case | `weather_to_power`, `calibrator`, `climatology` | one stage, so none |
| Package degradation kinds | the input fault, in snake case | `climatology_rows` | `weather_run_not_summarised`, `history_runs_missing`, `history_run_incomplete`, `primaries_without_readings`, `expected_weather_uncovered` |

By the rule, a wind port takes `wind_farm_nn_v1`, `wind_forecaster`, `wind_farm`,
`wind_farm_forecaster`, and `live_wind_forecasts`. The shared kinds `bundle_stale`,
`day_run_missing`, and `day_run_incomplete` come from the generic asset, so a package never
re-implements them. Settle every name inside the bundle before research exports the release bundle:
the loader keeps no fallback for an old name, and renaming the Primary bundle's keys forced a
re-export.

**`experiment_name` and `power_fcst_model_name` never change once rows are stored.** Both are on
every row of `power_forecasts`, so renaming either splits one forecaster's history in two. The
package name `substation_demand_forecaster` and the field `capacity_mw` break the naming rule, and
stay, because the package name is the stored `power_fcst_model_name`. Follow the solar column for a
new port.

## The steps of a port

**A new bundle kind takes these steps, in this order.** Each step names the file a reviewer should
see in the diff.

1. **A package, `packages/<forecast type>_forecaster/`,** with `MODEL_NAME` in `__init__.py` and
   these modules beside its features and forward pass:
    - `bundle.py`: a `KIND` constant and a loader that starts with `read_bundle_header(path=path,
      kind=KIND)`, reads the rest of the bundle once into a frozen dataclass, calls
      `check_quantile_levels`, and raises `ValueError` on any constant the code does not implement;
    - `degradation.py`: the package's own checks, each a function returning a message or `None`.
      The asset puts its name in front of the message, so the message starts with a verb phrase
      ("forecast from ...", "filled ...");
    - `serving.py`: the adapter dataclass satisfying `ServedForecaster`, and `load_served(path)`.
2. **Shared code goes in `forecaster_common`.** A weather feature that two forecasters need lives
   there, as `sun_position`, `nwp_ens_processing`, and `mixture_quantiles` already do, and no
   forecaster package imports another. The wind port moves the 10 m wind-component names, the
   wind-speed expression, and the shared `upsample_members` call there, and adds wind-speed
   interpolation.
3. **One `LiveForecaster` entry in `LIVE_FORECASTERS`,** with an operator `description` constant
   beside the two existing descriptions. The description renders in the Dagster UI, so write it in
   full: what the asset reads and writes, how the forecast is made, when the asset runs, each kind
   of degradation, and what raises. `deps` lists `ecmwf_ens` for a forecaster that reads weather,
   which also gives the entry its rerun sensor, and `clean_nged_power_data` for one that reads
   power.
4. **The entry's name in `ENTRIES` in `scripts/deploy/build_and_verify_image.sh` and in
   `scripts/deploy/_image_tag.sh`,** where the new bundle adds a segment to the image tag
   (`<commit>-d<demand release>-s<solar release>` today). Update the tag format in
   `push_and_deploy_image.sh`'s header and in `tests/test_image_tag.py`.
   `test_the_script_and_the_tag_script_cover_exactly_the_registry_entries` fails if either script
   misses an entry.
5. **The bundle at `<BUNDLES_PATH>/<entry.name>`,** on the workstation and in the bundles directory
   the image build reads.
6. **Tests.** A synthetic bundle writer, `tests/_<kind>_bundle_test_data.py`, added to
   `_WRITE_BUNDLE` in `tests/test_forecasters.py`, whose registry tests then cover the new entry.
   The golden test, `tests/test_<package>_golden.py`, reading the bundle at
   `Settings().bundles_path / <entry name>`. The new asset key in `tests/test_asset_layer_tags.py`,
   and the new slug in `test_the_monitor_slugs_are_the_ones_sentry_already_watches`. A case in
   `tests/test_verify_bundle.py` for the new manifest's library fields. Grep the repository for
   `solar_farm` to find any other list of entries, such as the comments in the `Dockerfile`, in
   `verify_bundle.py`, and in the `bundles_path` description in `contracts/settings.py`.
7. **Docs,** listed under "The docs a port updates".

**A port does not write an asset module, a schedule, a sensor, Sentry monitor code, a `Settings`
field, or a `Dockerfile` instruction.** The generic asset, `defs/schedules.py`, the registry's
derived slug, the single `bundles_path` setting, and the one `COPY --from=bundles` cover a new entry
already. A diff that adds any of them is copying an old port's design.

## One architecture, several deployments

**A registry entry is a deployment, one bundle and one asset, not an architecture, so one package can
serve several entries.** The Grid Supply Point (GSP) and Bulk Supply Point (BSP) forecasters are
expected to share one architecture with two sets of weights. Each becomes a registry entry with its
own `name`, `asset_name`, and `experiment_name`, pointing at one package's `load_served`, with its
own bundle under `BUNDLES_PATH`. The bundle kind names the architecture, so several entries may share
one kind; the registry test requires unique names, assets, and experiments, and does not require
unique kinds.

**Two rules keep a package servable by several entries.** First, nothing in the package hard-codes
its site count or site list: the sites, the weather cells, and the power window all come from the
bundle. Second, because the kind cannot tell a GSP bundle from a BSP bundle, the GSP and BSP work
adds a check that an entry's bundle holds the expected sites, for example from a `site_type` field
in the site file.

## The docs a port updates

**Two docs map a production neural network to its training code in `nged-ml-research`, and a port
writes both.** The package `README.md` names the display name, says the research repository trains
the neural network, and links the released-bundles table. The released-bundles table maps each
`model_release` to its refit month, refit time, research experiments, and research commit. The two
tables today are [Released
bundles](https://openclimatefix.github.io/nged-substation-forecast/live_service/operations/#released-bundles)
for the Primary substations and [Released solar
bundles](https://openclimatefix.github.io/nged-substation-forecast/live_service/operations/#released-solar-bundles).
Add the release-0 row in the port's PR, not in a later PR.

A port also updates these docs:

- `docs/live_service/operations.md`: a section for the daily forecast with its degradation table,
  an "Installing a new … bundle" subsection listing how the new bundle differs from the
  Primary substation steps, the image tag format, and backfilling;
- `docs/live_service/aws.md`: the bundles directory's entries and the image tag;
- `docs/live_service/sentry.md`: the new cron monitor, in "The daily forecast check-in";
- `docs/architecture/production-deployment.md`: a section for the new forecast;
- `CLAUDE.md`: the package table and the list of production assets;
- `docs/roadmap/live-service.md`, where the page names the forecast type's status.

## Traps the ports met

**Report every input degradation before the step that can raise.** A check that runs after a raise
never reaches Sentry, so the operator sees a traceback instead of its cause. The Primary substation
`prepare` builds its input matrix lazily, so the history-run reports (`history_runs_missing` and
`history_run_incomplete`) run before the build that a malformed history run can make raise.

**`functools.cache` keeps no exception.** When several checks, metadata values, and `run` share one
build that can raise, a cached function that raises runs again for every reader. Memoise the outcome
instead: the Primary `prepare` caches a function that returns the built inputs or the exception, and
each reader re-raises the stored exception.

**An upper bound must leave a NaN quantile NaN.** Polars orders NaN above every number, so a clip at
`max_fraction_of_capacity` would replace a NaN with the cap and hide a broken forward pass from the
`PowerForecast` validation. `delivery_rows` excludes NaN from the clip; keep that exclusion in any
bound a package applies itself.

**A Docker `COPY --exclude` pattern is anchored at the build context's root.** The `Dockerfile`
leaves out `*/fixtures` and `**/*.pt`; a bare `fixtures` would match only a top-level directory and
copy every entry's fixtures into the image. The build script's staging step leaves fixtures and
`.pt` weights out as well, and `tests/test_build_and_verify_image.py` tests that staging step; no
test reads the `Dockerfile`'s patterns.

**`Settings` rejects an unknown key in the `.env` file but ignores an unknown exported environment
variable.** A `.env` file holding an old per-forecaster bundle path stops the Dagster code location
loading, while the same name exported in the shell is silently ignored, so the command reads the
default bundles directory. Check both when a bundle seems not to load.

**Check the manifest's shape against the code before asking research for changes.**
`read_bundle_header`, the package loader, and `verify_bundle.py` read `components.<name>.kind`,
`libraries_not_applicable`, and `research_git` as an object with a `commit` key. The first wind
export, by the wind plan's account, had no component kind, no `libraries_not_applicable`, and
`research_git` as a plain string, and needed a re-export. Read the loader, not memory, before
telling research what the bundle needs.

**Export from an environment that matches production's lockfile.** The image build compares `torch`
(without the local label, so a CUDA wheel matches a CPU wheel of the same release), `holidays`, and
`pvlib` with the manifest, as step 2 of "The order of work" describes.

**Each recipe measures lead from its own origin, and a wrong offset fails no type check.** The
Primary substation neural net treats the 00Z run as available at 09:00 UTC (the native origin) and
relabels the rows to the 12:00 UTC contract origin. The wind neural network measures lead from the
09:00 UTC time stamp of the 00Z run, so its lead is the contract lead minus 9 hours. The solar
neural network was trained on leads strictly above 12 hours. A wrong offset shifts every input by
hours.

**Match the read-out arithmetic step for step,** because each step changes the last digits the
golden test compares:

- where the output is centred: solar centres on `pl_mean` through a float32 round trip, wind on a
  constant in `standardisers.json`;
- the order of the widening factor and the log-standard-deviation clamp: wind multiplies the
  standard deviation by `k` after the clamp, and only a test row beyond the clamp catches `k`
  applied before it;
- the post-processing order: each seed is clamped and sorted, the seeds are averaged, and the mean
  is clamped and sorted again before scaling to megawatts;
- the read-out of the Gaussian mixture, by float64 bisection of its cumulative distribution
  function, in `forecaster_common.mixture_quantiles`;
- the interpolation of ENS to half-hours, which is shared code. A recipe trained on a different
  interpolant needs a decision from the maintainer, and the new interpolation code must degrade
  rather than raise.

**Each input column group can carry its own standardiser rule.** The Primary substation recipe uses
float32 with a clip at ±5 for the lag-free columns, float64 for the lag values, and no clip for the
trailing-weather columns. A missing value silently becomes the training mean unless a check reports
it.

**Interpolate each ENS member to half-hours, then average.** Averaging the members first put wind
speed up to 4.2 m/s off research's values.

**Take the sun position from `pvlib`'s solar position algorithm in `forecaster_common`.** The NOAA
approximation in `ml_core` did not match research's values to 1e-5.

**Mask the input rows past a stale run's last lead as missing.** A stale weather run leaves input
rows past its last lead, and those rows need the same masking as a missing input: a trailing-weather
column read as 0 °C standardised to about −2 standard deviations before the Primary substation port
masked it.

**Test the site order.** The wind site file is not in `time_series_id` order, and the names of the
one-hot input columns follow neither the IDs nor the sites' anonymised labels. Test the mapping from
site to input column.

**The golden test needs a hard tolerance and the fixture's own inputs.**

- Write a hard bound, never a rule that skips rows above a tolerance. A skip rule hid 141 failing
  rows out of 4,026 (3.5%) on the provisional solar bundle. The solar bound: every quantile column
  within 5e-4 of `power_scale_mw` on every row, and within 2e-5 on at least 95% of daylight rows.
- Compare standardised inputs by standardising the fixture's own `raw__` columns, because
  production's ENS summaries are Float32 and cannot match research's at 1e-9.
- Read weather only up to the fixture's run. A test that reads the live `nwp` table goes stale once
  the table holds a later run.
- Call the package functions, not the asset, for fixture origins before the bundle's refit time,
  which the asset refuses.
- Drop the fixture's origin row if it has one: `PowerForecast` keeps valid times strictly after the
  origin, so production writes 671 rows per site where the wind fixtures hold 672.
- A perturbation test that scales every mixture weight and renormalises tests nothing. Perturb one
  component.
- The golden test skips without the private fixtures, and CI has none. Add convention tests and an
  oracle that run without private data, and treat a run that reports only skips as untested.

**A change to `forecaster_common` or the generic asset reaches every forecaster.** Run every
package's golden tests by hand after such a change, not only the tests of the forecaster the change
was made for.

**Sync with `uv sync --all-packages`.** This repository has no `gpu` dependency group, so the
research repository's `uv sync --group gpu` fails here.

## Lessons from the Primary substation port

**Most of the redone work in the Primary substation port was in the bundle, not in production's
code.** The port took 3 weeks, from opening the PR on 2026-11-18 to merging it on 2026-12-08.
[PR #1707 (Serve the Primary substation neural net v1 forecast for the 16 Primaries in the live
service)](https://github.com/openclimatefix/nged-substation-forecast/pull/1707) went through about
14 review rounds. Research exported the bundle five times: experiment 705 wrote format 1, experiment
727 re-exported the bundle as format 2, experiment 741 renamed keys a review asked to drop,
experiment 774 refitted the bundle and set `model_release` to 1, and experiment 786 rebuilt the
bundle on production's `torch` 2.15.0. Each re-export traces to a manifest field or a name that
nobody settled before the first export.

**Two decisions the Primary substation port reversed late are now settled for every forecaster.**
The forward pass runs on the CPU build of `torch`. A missing weather run gives a forecast from the
freshest usable older run, with a rerun sensor that reruns the day once the day's run lands, and
the generic asset implements that policy for every entry that reads weather.

**Settle these decisions with the maintainer before research exports the release bundle:**

- **the manifest fields**: `refit_time_utc`, `model_release`, the quantile levels, the library
  versions or the holiday-calendar hash, `libraries_not_applicable`, and every name inside the
  bundle;
- **the fallback for weather that no run covers**: the solar bundle carries a climatology table,
  and the Primary substation forecast takes the training mean. [Issue 1776 (Train the
  weather-to-power neural networks to forecast with missing weather
  input)](https://github.com/openclimatefix/nged-substation-forecast/issues/1776) may replace both;
- **the environment research exports from**: export from an environment whose `torch`, `holidays`,
  and `pvlib` versions match production's lockfile, or `verify_bundle.py` rejects the bundle.

**Write down each research convention as the port finds it.** Every convention in the traps above
that the Primary substation port met was found by a reviewer or by an earlier research experiment,
not read from the bundle's `README.md`. A list kept in the plan stops the next reviewer finding the
same convention again.

**Run the golden tests by hand on every refit and after every merge of `main`.** CI has no fixtures
and skips the golden tests, which are the one end-to-end check of the forecast that this repository
has.
