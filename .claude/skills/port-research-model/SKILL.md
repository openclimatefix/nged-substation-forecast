---
name: port-research-model
description: >-
  How to serve, in this repository's live service, a forecasting neural network that the
  `nged-ml-research` repository exports as a bundle: a new forecast type (wind is next), a second
  deployment of an existing package (the GSP and BSP forecasters will share one architecture with
  two weight sets), or a monthly refit. Covers the production rules every forecaster follows, how
  the generic live forecast asset drives a package through the `ServedForecaster` protocol, the
  order of work between research and production, what to ask research to export (the format-2
  bundle and the `manifest.json` fields production checks), the names that are stored and never
  change, the steps of a port and the files it touches, what a port does not write, and the traps
  that fail silently or late. Load before planning, implementing, or reviewing such a port, before
  asking research to export or re-export a bundle, and before installing a refitted bundle.
---

# Port a research neural network into the live service

**A port is a forecaster package plus one registry entry; the generic live forecast asset does the
rest.** The research repository, `nged-ml-research`, trains each neural network and exports it as a
bundle: a directory of weights, standardisers, constants, and test fixtures. This repository serves
the bundle without importing any research code. The asset in
`src/nged_substation_forecast/defs/live_forecast_assets.py` reads the weather and the power, runs
every degradation check, writes the forecast, and checks in to Sentry for every forecaster. The
package owns only its bundle, its input columns, and its neural network. Three kinds of work use
this skill:

- **a new forecast type**, such as the wind forecaster of
  [issue 1768 (Serve the wind forecast for the three metered wind farms from the wind
  bundle)](https://github.com/openclimatefix/nged-substation-forecast/issues/1768), under
  [issue 1733 (Serve the wind and solar neural-network forecasts in the live
  service)](https://github.com/openclimatefix/nged-substation-forecast/issues/1733): a new package
  and a new registry entry;
- **a new deployment of an existing package**, such as the Grid Supply Point (GSP) and Bulk Supply
  Point (BSP) forecasters, which are planned to share one architecture with two sets of weights: a
  new registry entry and no new package;
- **a refit**: a new bundle in an existing deployment, with no code change.

**The bundle's golden fixtures are the only record of research's input columns that production can
test against.** Production rebuilds every input column from its own `nwp` and
`cleaned_power_time_series` tables, so the golden tests are where a difference between research's
input columns and production's shows up.

**The three served packages are worked examples, not templates.** `packages/solar_forecaster/`
serves Solar farm neural net v1, which reads weather only and falls back on a climatology table.
`packages/wind_forecaster/` serves Wind farm neural net v2, which reads weather only and was trained
with missing weather, so the wind package masks the rows whose weather is missing instead of
falling back on a climatology table. `packages/substation_demand_forecaster/` serves Primary
substation neural net v1, which reads weather and cleaned power. Read the solar or wind package
first, because each is smaller than the demand package and has no power input. Where copying a
design from any of the three packages would break a
[design principle](https://openclimatefix.github.io/nged-substation-forecast/design-philosophy/design-principles/),
raise the design with the maintainer in the plan instead of copying it.

## The production rules every forecaster follows

**These rules hold for every forecaster, and a port that breaks a rule needs the maintainer's
agreement first.**

- **One neural network per forecast type, trained for every case.** Production never switches
  between neural networks. A degradation fallback, such as the solar climatology table or the
  Primaries' training-mean weather, is not a second forecasting model.
- **Degrade, never raise, when an input is absent or stale, and record the degradation.** A missing
  or incomplete weather run, a missing history run (an earlier daily 00Z run that feeds the
  trailing-weather columns), or a site with no recent reading still produces a forecast, and a check
  names the fault in Sentry. Raising is kept for our own faults: a bundle the code cannot serve, a
  partition before the refit time, output that fails the `PowerForecast` contract.
- **Every check, and every metadata value given as a callable, runs under `guarded` and must never
  be able to fail the forecast.** `guarded` in `defs/_live_forecast.py` catches and reports a bug
  in a check, as [How the live service runs a forecaster](#how-the-live-service-runs-a-forecaster)
  describes, so a check that raises loses its report but not the forecast. A plain metadata value
  is passed through as it is, so give any metadata value whose computation can raise as a callable
  instead.
- **The forecast delivers the 13 quantile levels of National Grid Electricity Distribution (NGED)**,
  `DELIVERY_QUANTILES` in `contracts.common`. The loader checks the bundle's levels with
  `forecaster_common.bundle.check_quantile_levels`.
- **The forward pass runs on the CPU build of `torch`.** The lockfile pins the `2.15.0+cpu` wheel.
- **`model_release` rises by one on every refit, and stays the same on a re-export with identical
  weights.** The rows carry `model_release` as `power_fcst_model_version`, the only column of
  `power_forecasts` that tells one refit's rows from another's within a deployment.
- **Never publish an NGED metered generator's time series with the generator's name or ID**, in a
  docs chart, a PR body, a golden-test printout pasted into an issue, or anywhere else outside the
  private data store. The `dataviz` skill's section "Anonymising an NGED metered generator's time
  series" says how to label the sites and which dates to leave out.
- **Bundle fixtures hold NGED data and never go in git.** The golden tests read them from the
  bundles directory on the workstation.
- **`experiment_name` and `power_fcst_model_name` never change once rows exist under them.** Both
  names are stored on every `power_forecasts` row, and a rename splits one forecaster's history in
  two.

## How the live service runs a forecaster

**`forecast_partition` runs the same steps for every registry entry, and the package supplies only
the bundle-specific parts.** Each `LiveForecaster` entry in
`src/nged_substation_forecast/defs/forecasters.py` names a deployment: one bundle at
`<Settings.bundles_path>/<entry.name>/`, one Dagster asset, one job, one 12:00 UTC schedule, one
rerun sensor if the forecaster reads weather, and one Sentry cron monitor. `defs/schedules.py`
builds the job, the schedule, and the sensor from the entry, so a port writes none of them. For one
partition, the asset:

1. loads the bundle with `entry.load_served`, which returns an object satisfying
   `forecaster_common.served.ServedForecaster`;
2. refuses the partition, by raising `Failure`, when its 12:00 UTC origin is before the bundle's
   `refit_time_utc`;
3. reads the `nwp` table as the package's `weather` property specifies, chooses the freshest usable
   00Z run with `forecaster_common.weather_run.choose_weather_run`, and reads the cleaned power in
   the package's `power_window`;
4. runs the `bundle_stale`, `day_run_missing`, and `day_run_incomplete` checks;
5. calls the package's `prepare`, which builds the inputs and returns its own input checks,
   metadata, the run it actually used, and a `run` closure, then runs those checks;
6. calls `run`, which runs the neural network and returns the quantiles in megawatts with any
   output checks, then runs those checks;
7. turns the quantiles into `PowerForecast` rows with `forecaster_common.delivery.delivery_rows`,
   which clips each quantile, keeps the 671 half-hours of the 14-day window, stamps the identifying
   columns, casts the quantiles to Float32, and validates the rows against `PowerForecast`;
8. writes the rows, retrying a transient storage fault, and checks in to Sentry when the partition
   is today.

**`delivery_rows` bounds an MVA series below at zero, and leaves an MW series with no lower bound.**
Real power can be negative, so an MW series can be too. `delivery_rows` also clips every series from
above at `max_fraction_of_capacity` times `capacity_mw`, wherever the bundle sets an upper bound. A
recipe that clamps an MW forecast at zero therefore does the clamp in its own package.

**The two-phase `prepare` and `run` exist so that every input degradation reaches Sentry before the
neural network runs.** With the two phases, a forward pass that raises on degraded input still
leaves a Sentry event naming the cause.

**The package's side of the interface, in
`packages/forecaster_common/src/forecaster_common/served.py`, has five members:**

- `release`: the bundle's `BundleRelease` (`model_release`, `research_commit`, `refit_month`, and
  `refit_time_utc`);
- `weather`: `None` for a forecaster that reads no weather, or else a `WeatherNeeds` holding the
  `nwp` `columns`, the sites' H3 `cells`, `oldest_run_days` (how many days of older runs to read),
  and two whole sentences that end the shared degradation messages:
  `day_run_missing_sentence`, which says what replaces weather that the run used does not reach or
  that no usable run supplies, and `day_run_incomplete_sentence`, which says what the forecaster
  does with a run that has faults;
- `sites`: a `ServedSites` frame with `time_series_id`, `capacity_mw`, `unit` (`MW` or `MVA`), and
  `max_fraction_of_capacity` (null for no upper bound);
- `power_window(nwp_init_time)`: the window `(lo, hi]` of cleaned power to read, or `None`;
- `prepare(...)`: returns a `PreparedForecast` with the input checks, the metadata, the run whose
  weather the forecast uses, and the `run` closure.

**A check is a callable that returns a message or `None`, keyed by its kind of degradation.** The
kind names the Sentry issue. A check computes its values inside the callable, never before the
dictionary is returned, so that `guarded` catches a bug in the computation. The asset puts its own
name in front of the message, so the message reads on from the asset name, as in
"`live_solar_forecasts` for the 2026-12-16 partition filled …".

## The order of work between research and production

**Settle every name and manifest field with the maintainer before research exports the release
bundle.** Agreeing a manifest field or a name after the first export forces a re-export of the
bundle. Work in this order:

1. **Agree the decisions before any export:**
    - the neural network's prose name and bundle kind (see [The
      names](#the-names-a-deployment-carries-and-the-two-that-are-stored)), the registry entry's
      name, asset name, and `experiment_name`;
    - the `manifest.json` fields in the next section, and `model_release` (0 for the first
      release);
    - the research environment's `torch`, `holidays`, and `pvlib` versions, which must match this
      repository's lockfile as [the library check](#bundle-and-manifest) compares them;
    - the fallback for weather that no run covers: the solar bundle carries a climatology table,
      the Primary substation forecast takes the training mean, and the wind neural network was
      trained with missing weather, so its bundle carries a fill value per weather input and a
      widening constant of its own for masked rows.
      [Issue 1776 (Train the weather-to-power neural networks to forecast with missing weather
      input)](https://github.com/openclimatefix/nged-substation-forecast/issues/1776) may replace
      the climatology table and the training mean the same way.

2. **Research exports the bundle**, with its `README.md`, its `reference_check.py`, and golden
   fixtures at several origins: at least one origin with a missing input, and a weekend or a
   holiday where the recipe reads a calendar.
3. **Check the export's manifest** as [What to ask research to
   export](#what-to-ask-research-to-export) describes, before writing code.
4. **Plan with `plan-issue`.** A new bundle kind is a complex issue on each of the five triggers:
   the port stores new rows in `power_forecasts`, touches the production serving path, adds
   degradation rules, admits more than one defensible design, such as what goes in
   `forecaster_common`, and spans code whose callers cannot be named without searching: the generic
   asset, `forecaster_common`, and the deploy scripts. A new deployment of an existing package is
   smaller, but still stores new rows.
5. **Implement with `implement-issue`, and write the golden test and its tolerance rule first.**
   Build against a provisional bundle if research's release bundle is not ready, but do not merge
   until the golden test passes against the release bundle.
6. **Keep a list in the plan of every research convention the port discovers**: an origin offset, a
   clip, a float32 round trip, a column order. The bundle's `README.md` rarely states these
   conventions. Reviewers and earlier research experiments find the conventions instead. A written
   list stops the next reviewer finding the same convention again.
7. **Pass the golden tests on the workstation**, then follow the steps of [A port, step by
   step](#a-port-step-by-step).

## What to ask research to export

**A bundle is a format-2 directory whose `manifest.json` names exactly one component.**
`forecaster_common.bundle.read_bundle_header` reads these fields, and raises `KeyError` for any
one of them that is absent, which every package's loader turns into a `ValueError`:

- `bundle_format_version`: the string `"2"`;
- `components`: one entry, whose `kind` is the package's `KIND` constant, for example
  `"solar_farm_nn_v1"`;
- `model_release`, `refit_month` (`YYYY-MM`), and `refit_time_utc`, the refit's look-ahead boundary
  (every training row's origin is at or before `refit_time_utc`);
- `research_git`: an object with a `commit` key, not a plain string;
- `shared_files`: the path to `config.json` under the key `config`, and the path to the site file.

**`refit_time_utc` must carry an explicit UTC offset, `+00:00` or `Z`.** The asset's refit-time
guard compares `refit_time_utc` with the partition's timezone-aware origin, and Python cannot
compare a time with no timezone against a time that has a timezone. `read_bundle_header` therefore
raises `ValueError` for a time with no offset or a non-zero offset, and `verify_bundle.py` reports
that bundle as one `[FAIL]` line.

`read_bundle_header` reads only the `config` key of `shared_files`. The package reads the key of
its own site file itself: `farms` for the solar package, `primaries` for the Primary substation
package.

**`scripts/deploy/verify_bundle.py` reads three more fields and two optional holiday-calendar
fields:**

- `sha256`: the digest of every file in the bundle, fixtures and `.pt` checkpoints included. The
  script reads `sha256` with no default, so a manifest without the field stops the script with a
  `KeyError` traceback rather than a fault line;
- `library_versions`: at least `torch`, and `holidays` and `pvlib` unless the next field lists them.
  The script treats an absent field as empty and reports each library missing from it as a fault;
- `libraries_not_applicable`: `holidays` or `pvlib` where the recipe reads no calendar or no sun
  position. The script treats an absent field as an empty list;
- `holiday_calendar_sha256` and `holiday_calendar_years`, optional: a manifest recording both is
  checked on the England bank-holiday calendar rather than on the `holidays` version.

**Beyond the manifest, the bundle holds a `config.json`, a site file, one component folder, and the
fixtures:**

- `config.json`: every constant of the recipe, with the constants of the contract and the grid
  under `shared`, and the component's constants, among them `quantile_levels`, under
  `components.<name>` for a one-stage component (the Primary substation package reads
  `config["components"][name]["quantile_levels"]`) or under `components.<name>.<stage>` for a
  component of several stages;
- the site file, such as `farms.json` or `primaries.json`: each site's `time_series_id`, H3 cell,
  and capacity;
- the component folder: each stage's `columns.json` (the input columns in order),
  `standardisers.json`, and `weights/seed<N>.npz`, plus any file the recipe needs, such as the
  Primary substation `offset_knots` file or the solar `climatology/<time_series_id>.parquet` tables.
  A one-stage component lists its `seeds` and its `files` directly in the manifest. A component of
  several stages lists only each stage's `seeds` under `stages.<stage>`, and the solar loader
  derives each path, such as `components/<name>/<stage>/weights/seed<N>.npz`, from the stage name
  and the seed. The `seed<N>.pt` copies are for research only, and the image leaves them out;
- `fixtures/<name>/origin=<date>/`: the input matrix with a `raw__<column>` and a `std__<column>`
  for every input column, each seed's quantiles and the seeds' mean, and the contract rows in
  megawatts. The image leaves the fixtures out;
- `reference_check.py`: research's standalone forward pass, which reproduces the fixtures from the
  `raw__` columns. The script does not rebuild the `raw__` columns, so only production's golden
  test checks production's input columns.

**Read the existing loaders, not memory, before telling research what a bundle needs**, because
the shape of the bundle's files is whatever each package's `bundle.py` reads.

**Each package maps its own site file to `ServedSites`, because the site files name the H3 cell
and the capacity differently.** A shared site-file reader is worth writing only once research
exports one site-file schema.

**Run `verify_bundle.py` on every export once the registry entry exists, before the image build runs
it for you.** The script checks the digest of every file the image ships, skipping `fixtures/` and
`.pt` files, and reports any file on disk that the manifest does not list. The script then checks
the library versions, and loads the bundle with the entry's `load_served`. Run it from the
repository root, with the bundle directory and the registry entry's name:

```bash
uv run python scripts/deploy/verify_bundle.py <bundles-dir>/solar_farm solar_farm
```

**Before the registry entry exists, check the manifest by hand against the fields above, or call
`bundle_faults(path)` and `library_faults(path)` from `verify_bundle.py` directly.** The script
exits 1 for an entry name the registry does not hold. The script reads the installed libraries, so
it checks the export against this repository's lockfile.

## The names a deployment carries, and the two that are stored

**Every name a deployment carries comes from its registry entry, and two of those names are stored
on the forecast rows forever.** The names of the three existing deployments show the pattern:

| Name | Where it is used | Primary substation | Solar farm | Wind farm |
|---|---|---|---|---|
| Prose name | docs, PRs, docstrings | Primary substation neural net v1 | Solar farm neural net v1 | Wind farm neural net v2 |
| Bundle `kind` | `manifest.json`, the package's `KIND` | `primary_substation_nn_v1` | `solar_farm_nn_v1` | `wind_farm_nn_v2` |
| `LiveForecaster.name` | bundles subdirectory, `verify_bundle.py` argument | `primary_substation` | `solar_farm` | `wind_farm` |
| `asset_name` | asset, `<asset>_job`, `<asset>_schedule` | `live_primary_substation_forecasts` | `live_solar_forecasts` | `live_wind_forecasts` |
| Rerun sensor (derived) | `rerun_<asset>_on_the_day_run` | `rerun_live_primary_substation_forecasts_on_the_day_run` | `rerun_live_solar_forecasts_on_the_day_run` | `rerun_live_wind_forecasts_on_the_day_run` |
| Monitor slug (derived) | the Sentry cron monitor, the asset name in kebab case | `live-primary-substation-forecasts` | `live-solar-forecasts` | `live-wind-forecasts` |
| Fingerprint root (derived) | `nged-<monitor slug>-degraded` | `nged-live-primary-substation-forecasts-degraded` | `nged-live-solar-forecasts-degraded` | `nged-live-wind-forecasts-degraded` |
| `experiment_name` (stored) | every row's `experiment_name` | `primary_substation_demand_forecaster` | `solar_farm_forecaster` | `wind_farm_forecaster` |
| `model_name` (stored) | every row's `power_fcst_model_name`, the package's `MODEL_NAME` | `substation_demand_forecaster` | `solar_forecaster` | `wind_forecaster` |

**Follow the solar column for a new port.** The Primary substation package name,
`substation_demand_forecaster`, breaks the pattern, and stays because the package's `MODEL_NAME`,
which is stored as `power_fcst_model_name`, equals the package name. The wind kind ends in `v2`,
not `v1`, because an earlier wind bundle that production never served already took
`wind_farm_nn_v1` with a different list of inputs.
No loader accepts an older name for a manifest key or a `config.json` key, or an older kind
string: a bundle exported with one fails to load with a `ValueError`. Settle every name before the
release export.

**Write the version with the network's name every time:** "Solar farm neural net v1", never a bare
"v1".

**The bundle kind names the architecture, and the entry names the deployment.** Several entries
may share one kind and one package, so a GSP and a BSP entry would share `model_name` and differ in
`name`, `asset_name`, and `experiment_name`. `tests/test_forecasters.py` asserts that
names, asset names, and experiment names are unique, and does not assert that kinds are. The kind
cannot tell a GSP bundle from a BSP bundle, so the GSP and BSP work needs a check that an entry's
bundle holds the expected sites. Nothing in a package may hard-code its site count or site list:
the sites come from the bundle.

## A port, step by step

**A new forecast type writes one package, one registry entry, the lists that enumerate the bundles,
the tests, and the docs.** In order:

1. **The package**, `packages/<name>_forecaster/`, importing nothing from the research repository
   or from another forecaster package. The workspace takes in every directory under `packages/`,
   but the package must also be added to the root `pyproject.toml`, in `[project]`
   `dependencies` and in `[tool.uv.sources]`, or `defs/forecasters.py` cannot import the package in
   the image. The package holds:
    - `__init__.py`: `MODEL_NAME`, the stored `power_fcst_model_name`;
    - `bundle.py`: `KIND`, the recipe constants the code implements, and `load_bundle`, which calls
      `read_bundle_header`, checks every constant with `check`, and reads every file once into a
      frozen dataclass. The solar `load_bundle` turns a missing key or file into `ValueError`; the
      Primary substation `load_bundle` turns a missing key into `ValueError` and lets
      `FileNotFoundError` through;
    - the input columns and the forward pass, in as many modules as the recipe needs (`inputs.py`
      and `forecast.py` for the farms; `features/`, `ens_summary.py`, and `neural_network.py` for
      the Primaries);
    - `degradation.py`: the package's own checks, each a `*_message` function returning a sentence
      or `None`. The weather-run checks are shared and do not belong here;
    - `serving.py`: a frozen `Served<Sites>` dataclass satisfying `ServedForecaster`, a
      `weather_needs` function, `load_served(path)`, `prepare_forecast`, and `run_forecast`, which
      returns quantiles in megawatts;
    - `README.md` and unit tests under `tests/`.

    **Look for an existing helper before writing a weather expression.** A weather input that two
    forecasters need lives in `forecaster_common`, as `sun_position`, `nwp_ens_processing`, and
    `mixture_quantiles` already do. `forecaster_common.nwp_ens_processing` holds the wind-component
    names: `WIND_COMPONENTS_10M`, the 10 m pair the solar and demand forecasters read, and
    `WIND_COMPONENT_COLUMNS`, the four 10 m and 100 m components the wind forecaster reads.
    `weather_utils.wind.wind_feature_expressions` derives wind speed and bearing at 10 m or 100 m,
    and casts both to Float32, which may not match research's last digits. Decide in the plan
    whether to reuse `wind_feature_expressions`.

    **A forecaster with a climatology fallback follows the solar pattern:** its
    `day_run_missing_sentence` says that the forecast used the climatology table, and a check like
    `climatology_rows` reports the half-hours that took the table although a weather run covered
    them. `solar_forecaster/serving.py` keys the check, and `solar_forecaster/degradation.py`
    computes the half-hours and writes the message. Whether to move a climatology reader and its
    check to `forecaster_common` when a second forecaster needs them is a decision for the
    maintainer.

2. **The registry entry** in `defs/forecasters.py`, with a full `description`. The description is
   the operator's documentation in the Dagster UI: what the asset reads and writes, when it runs,
   one bullet per degradation kind, and what raises, as the existing descriptions do. `deps`
   lists `ecmwf_ens` for a forecaster that reads weather, and `clean_nged_power_data` for a
   forecaster that reads power. Listing `ecmwf_ens` also gives the entry its rerun sensor.

3. **The lists that enumerate bundles**, which nothing derives from the registry:
    - `ENTRIES` in `scripts/deploy/build_and_verify_image.sh`
      (`test_the_script_covers_exactly_the_registry_entries` fails if `ENTRIES` differs from the
      registry);
    - `image_tag` in `scripts/deploy/_image_tag.sh`, whose tag
      `<commit>-d<release>-s<release>-w<release>` gains a letter and a release for the new bundle
      (`tests/test_image_tag.py` fails until the tag names every entry's release), and the
      description of that tag in the header of `scripts/deploy/push_and_deploy_image.sh`;
    - the entry names listed in the `Dockerfile` comment, in the `bundles_path` description in
      `packages/contracts/src/contracts/settings.py`, in the docstring of `verify_bundle.py`, and in
      `scripts/README.md`. Grep the repository for `solar_farm` to find any other list.

4. **The tests:**
    - a synthetic bundle writer, `tests/_<kind>_bundle_test_data.py`, added to `_WRITE_BUNDLE` in
      `tests/test_forecasters.py`, whose registry tests then cover the new entry;
    - an asset-level test that runs the generic asset on the synthetic bundle and a tiny `nwp`
      table, as `tests/test_solar_forecast_assets.py` and
      `tests/test_live_primary_substation_forecasts.py` do;
    - the new asset in the production set of `tests/test_asset_layer_tags.py`, and the new monitor
      slug in `test_the_monitor_slugs_are_the_ones_sentry_already_watches` in
      `tests/test_forecasters.py`;
    - no edit to `tests/test_build_and_verify_image.py` or `tests/test_image_tag.py`: both loop over
      `LIVE_FORECASTERS`, so the registry entry adds the new bundle's cases;
    - a case in `tests/test_verify_bundle.py` for the new manifest's library fields;
    - a golden test, `tests/test_<package>_golden.py`, as in [Golden tests](#golden-tests).

5. **The docs, and the descriptions in code that name every served forecast.** Grep the whole
   repository, not only `docs/`, for the asset name (`live_solar_forecasts`), the monitor slug
   (`live-solar-forecasts`), and the entry name (`solar_farm`), because some files name only one of
   the three. The files that name every served forecast are:
    - `docs/live_service/operations.md`: the new asset in "The schedules", and a section for the
      new daily forecast holding its degradation table, a subsection saying how installing the
      new bundle differs from the Primary substation steps, and a released-bundles table whose
      release-0 row the port's PR adds;
    - `docs/live_service/aws.md`: the bundles directory's entries and the image tag;
    - `docs/live_service/sentry.md`: the new cron monitor, in "The daily forecast check-in";
    - `docs/architecture/production-deployment.md`: a section for the new forecast;
    - `docs/architecture/overview.md`, which lists the live assets;
    - `docs/design-philosophy/inherent-stability.md`, which names the cron monitors' slugs;
    - `docs/architecture/why-dagster-not-airflow.md`, which names every rerun sensor;
    - the description of `Settings.sentry_monitor_forecasts` in
      `packages/contracts/src/contracts/settings.py`, which names every live forecast asset;
    - the assets list and the packages table in `CLAUDE.md`;
    - `docs/roadmap/live-service.md`, if the page names the forecast type's status.

    **The package `README.md` maps the production neural network to its training code.** The README
    gives the prose name, says the research repository trains the neural network, and links the
    released-bundles table, which maps each `model_release` to its refit month, refit time, research
    experiments, and research commit. The three tables are
    [Released bundles](https://openclimatefix.github.io/nged-substation-forecast/live_service/operations/#released-bundles)
    for the Primaries,
    [Released solar bundles](https://openclimatefix.github.io/nged-substation-forecast/live_service/operations/#released-solar-bundles),
    and
    [Released wind bundles](https://openclimatefix.github.io/nged-substation-forecast/live_service/operations/#released-wind-bundles).

6. **After the first production run:**
    - check the run's metadata in the Dagster UI: `n_rows`, `n_time_series`, `nwp_init_time`,
      `model_release`, `research_commit`, and `refit_month`;
    - switch on the schedule and the rerun sensor: `defs/schedules.py` sets no default status, so
      the schedule and the sensor both start stopped;
    - on the Sentry monitor's page, set who is told about a missed check-in. The first check-in
      creates the cron monitor from `FORECAST_MONITOR_CONFIG`.

**A new deployment of an existing package** is steps 2 to 6 with no new package, plus the site
check described in the previous section.

**A refit** changes no code. Check that `model_release` is one higher than the last row of the
released-bundles table, run `verify_bundle.py` and the golden tests on the new bundle, build and
deploy a new image as `docs/live_service/operations.md` describes, and add a row to the table.

## What a port does not write

**The generic asset and `forecaster_common` already own every part listed below, so a port that
writes any of these parts has duplicated shared code:**

- the Dagster asset, job, schedule, rerun sensor, or Sentry monitor configuration;
- a `Settings` field or a `Dockerfile` `COPY` line for the bundle;
- the choice of weather run, or the `day_run_missing`, `day_run_incomplete`, and `bundle_stale`
  checks;
- the refit-time guard, the retries, or the write;
- the clip, the 14-day window, or the stamping of the delivery rows;
- the member summary of the European Centre for Medium-Range Weather Forecasts ensemble (ENS), the
  sun position, or the read-out of quantiles from a Gaussian mixture, which `forecaster_common`
  provides;
- a second forecasting model for degraded cases.

## Traps

**Each trap below fails silently or late.**

### Bundle and manifest

**The library check compares `torch` without its local label, `holidays` and `pvlib` exactly, and
skips what the manifest exempts.** A CUDA wheel and a CPU wheel of one `torch` release therefore
match. `holidays` is skipped when the manifest records a holiday-calendar digest, and a library in
`libraries_not_applicable` is not compared. Listing `torch` in `libraries_not_applicable` is itself
a fault and does not skip the `torch` check. The check reports a fault for a library both recorded
and listed, or neither recorded nor listed.

**A refit's `refit_time_utc` is the look-ahead boundary, not the time of the export.** The asset
refuses a partition whose origin is before `refit_time_utc`, so a manifest carrying the export time
refuses honest backfills of the days between the refit and the export.

### Matching research's arithmetic

**Each recipe measures lead from its own origin, and a wrong offset passes every type check.**
The shared choice of weather run treats the 00Z run as available at 09:00 UTC (`USABLE_AFTER`). The
Primary substation recipe forecasts from that 09:00 UTC native origin and relabels to the 12:00 UTC
contract origin. Solar farm neural net v1 measures lead from the 00Z initialisation, and is trained
on leads strictly above 12 hours. A recipe that measures lead from the 09:00 UTC native origin has a
lead 9 hours shorter than the lead from the 00Z initialisation, and 3 hours longer than the lead
from the 12:00 UTC contract origin. A wrong offset shifts every input by hours.

**Interpolate each ENS member to half-hours, then average.** Call `upsample_members` and then
`summarise_members`, in that order. Averaging the members first puts wind speed up to 4.24 m/s away
from research's values.

**Take the sun position from `forecaster_common.sun_position`, which uses pvlib's solar position
algorithm.** The National Oceanic and Atmospheric Administration (NOAA) approximation in `ml_core`
does not match research's values to 1e-5.

**Match each of these steps of research's arithmetic exactly, because each step changes the last
digits the golden test compares:**

- where the output is centred: solar centres the mixture on `pl_mean` after a float32 round trip,
  and the wind bundle centres it on a constant in `standardisers.json`;
- whether a widening factor multiplies the standard deviation before or after the
  log-standard-deviation clamp: the wind recipe multiplies the standard deviation by `k` after the
  clamp. Only a test row beyond the clamp tells the two orders apart;
- the post-processing order: each seed clamped and sorted, the seeds averaged, the mean sorted
  again, then scaled to megawatts;
- the read-out of a Gaussian mixture, by float64 bisection in `mixture_quantiles`;
- the interpolation to half-hours, which is shared. A recipe trained on a different interpolant
  needs the maintainer's decision, and new interpolation code must degrade rather than raise.

**Each group of input columns can carry its own standardiser rule.** The Primary substation recipe
uses float32 with a clip at ±5 for the lag-free columns, float64 for the lag values, and no clip for
the trailing-weather columns. A missing value standardised to zero becomes the training mean, which
is a degradation the package must report.

**Mask the input rows past a stale run's last lead as missing.** An older run leaves rows past its
last lead, and a trailing-weather column read there as 0 °C standardises to about −2 standard
deviations.

**Test the mapping from site to input column.** A site file need not be in `time_series_id` order.
One-hot column names need follow neither the IDs nor the anonymised labels, and the wind bundle's
one-hot column names follow neither.

### Degradation code

**Report every input degradation before any step that can raise.** The asset already runs its
checks before `prepare` and the package's input checks before `run`. Inside `prepare`, build the
inputs lazily, on first read by a check, a metadata value, or `run`, so a history run whose rows
make the build raise has been reported by name first. `prepare_forecast` in
`substation_demand_forecaster/serving.py` is the pattern.

**`functools.cache` keeps no exception, so memoise the outcome.** A cached build that raises runs
again for every reader. Cache a function that returns the result or the exception, and have each
reader re-raise it, as `inputs()` in the Primary `prepare_forecast` does.

**A bound must leave a NaN quantile NaN.** Polars orders NaN above every number, so
`when(value > bound)` and `pl.min_horizontal(value, bound)` turn NaN into the upper bound, and
`pl.max_horizontal(value, 0.0)` turns NaN into zero. Each hides a broken forward pass from the
`PowerForecast` validation. `clip(upper_bound=...)` and `clip(lower_bound=...)` leave NaN as NaN.
`delivery_rows` excludes NaN from its upper bound explicitly, and a package's own clamp, such as a
clamp of an MW series at zero, uses `clip(lower_bound=0.0)` or `when(value < 0.0)`.
`mixture_quantiles` returns NaN at every level of a row whose raw output holds a NaN or an
infinite value, so a package needs no guard of its own around the read-out.

### Golden tests

**Write a hard bound on every row, never a rule that skips rows above a tolerance.** On a
provisional solar bundle, a skip rule hides 141 failing rows of 4,026 (3.5%). The solar bounds:
every quantile within 5e-4 × `power_scale_mw` of the fixture on every row, and within 2e-5 ×
`power_scale_mw` on at least 95% of the daylight rows where the neural network ran.

**Compare the standardised inputs by standardising the fixture's own `raw__` columns.**
Production's ENS summaries are Float32 and cannot match research's to 1e-9.

**Read weather only up to the fixture's run.** A test that reads the whole `nwp` table goes stale
once the table holds a later run.

**Call the package functions, not the asset, for a fixture origin before the bundle's refit time**,
which the asset refuses.

**Drop the fixture's origin row.** `delivery_rows` keeps valid times strictly after the origin, so
production writes 671 rows per site where a fixture may hold 672, as the wind fixtures do.

**Perturb one mixture component, not all of them.** Scaling every weight and renormalising leaves
the mixture unchanged and tests nothing.

**A golden-test run that reports only skips has tested nothing.** The tests skip without the
private fixtures, and CI has none. Add convention tests and an oracle that run without private
data. Run the golden tests by hand on every refit, after every merge of `main`, and for every
package after a change to `forecaster_common` or the generic asset, which reaches every forecaster.

### Deployment

**`COPY --exclude` patterns in the `Dockerfile` are anchored at the build context's root.**
`*/fixtures` matches `<entry>/fixtures` and nothing deeper, and `**/*.pt` is needed to reach a
checkpoint at any depth. `build_and_verify_image.sh` also strips `fixtures` and `*.pt` at any depth
when it stages the bundles, so a pattern written as if unanchored fails only in a build run
without the script. `tests/test_build_and_verify_image.py` tests the staging step, and
`tests/test_dockerfile.py` checks only the destination path. No test reads the `--exclude` patterns.

**`Settings` rejects an unknown key in `.env` but ignores an unknown exported environment
variable.** A stray `.env` key stops the Dagster code location loading, and the only alarm is the
missed Sentry check-ins. A misspelt exported `BUNDLES_PATH` raises nothing and reads the bundles
from `<LOCAL_ARTIFACTS_PATH>/bundles`.

**Sync with `uv sync --all-packages`.** This repository has no `gpu` dependency group, so the
research repository's `uv sync --group gpu` fails here.

## See also

- [Operating the live service](https://openclimatefix.github.io/nged-substation-forecast/live_service/operations/):
  each forecast's degradation table, installing a bundle, and the released-bundles tables.
- [Inherent stability](https://openclimatefix.github.io/nged-substation-forecast/design-philosophy/inherent-stability/):
  the rules behind degrade-never-raise and `guarded`.
- [Production deployment](https://openclimatefix.github.io/nged-substation-forecast/architecture/production-deployment/):
  why the bundles are baked into the image.
