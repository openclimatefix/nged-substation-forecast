---
name: port-research-model
description: >-
  How to port a forecasting neural network from the `nged-ml-research` repository into this
  repository's production code: the order of work between research and production, the format-2
  bundle layout and the `manifest.json` fields production checks, the naming rule for the bundle
  kind, package, asset, `experiment_name`, and Sentry monitor, the rules every production
  forecaster follows (one neural network per forecast type, degrade never raise, NGED's 13 delivery
  quantiles, a `model_release` bump per refit, anonymised generator data), the docs a port updates,
  and the traps the Primary substation, solar, and wind ports met. Load before planning or
  implementing the serving of a new research model or a new bundle kind, before asking research to
  export a bundle, and before reviewing such a port.
---

# Port a research model into production

**A port re-implements the inference recipe of one research neural network in production.**
Production imports nothing from `nged-ml-research`. Research exports a bundle, a directory that
carries the weights, the standardisers, every constant of the recipe, and golden fixtures.
Production rebuilds every input column from its own `nwp` and `cleaned_power_time_series` tables, so
the golden fixtures are the only defence against a difference between research's features and
production's features. Two ports have shipped: Primary substation neural net v1
(`packages/substation_demand_forecaster`) and Solar farm neural net v1
(`packages/solar_forecaster`). [Issue 1768 (Serve the wind forecast for the three metered wind farms
from the wind bundle)](https://github.com/openclimatefix/nged-substation-forecast/issues/1768)
tracks a wind port. Read the solar code first, because the solar port is more recent and the wind
plan copies its structure. **Treat both ports as worked examples, not as templates.** Where a port's
design breaks a [design
principle](https://openclimatefix.github.io/nged-substation-forecast/design-philosophy/design-principles/),
or makes the next port edit the same list in several places, raise the design with the maintainer in
the plan instead of copying it.

## The rules every production forecaster follows

- **One neural network per forecast type, with no if-then switching between forecasting models.**
  One neural network is trained to cover every case. A climatology table for half-hours no weather
  run covers, or the training mean for a missing weather input, is a degradation fallback under the
  inherent-stability rules, not a second forecasting model.
- **Degrade, never raise, on input the outside world gets wrong.** A missing or incomplete ENS run
  gives a forecast from an older run, from climatology, or from training means, with a `WARN`-level
  degradation report tagged `degraded_asset:<asset>`. The asset raises only on our own faults: a
  missing or unservable bundle, a partition before the bundle's refit time, and output that breaks
  the `PowerForecast` contract. See [inherent
  stability](https://openclimatefix.github.io/nged-substation-forecast/design-philosophy/inherent-stability/).
- **Serve NGED's 13 delivery quantiles**, `contracts.common.DELIVERY_QUANTILES`: 0.01, 0.02, 0.05,
  0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.95, 0.98, and 0.99. The loader checks the bundle's
  `quantile_levels` against that tuple and raises on any difference.
- **Every refit raises `model_release` by one.** Research sets the number in `manifest.json`, the
  forecast rows carry the number as `power_fcst_model_version`, and the image tag carries the number
  of every bundle in the image.
- **Never publish an NGED generator's time series with its name or ID.** The fixtures of a solar or
  wind bundle hold real metered generator output, so the fixtures stay in the private data folder,
  never in git. The solar port's charts label the sites "Farm 1" to "Farm N" and carry no calendar
  dates.

## The order of work

1. **Research and production agree the bundle layout before production writes a loader.** Research
   exports each bundle from an experiment in `nged-ml-research`. Ask for the format-2 layout below,
   with fixtures at several origins (at least one origin with a missing input, and a weekend or a
   holiday where the recipe reads a calendar), not one.
2. **Check the exported `manifest.json` against `scripts/deploy/verify_bundle.py` and the solar
   loader (`solar_forecaster/bundle.py`) before writing the plan.** A manifest of the wrong shape
   fails only at the image build, after the code is written.
3. **Plan with `plan-issue`.** A port is a complex issue: the port changes what gets stored (new
   rows in `power_forecasts`), touches the production serving path, adds degradation rules, admits
   more than one defensible design (whether to share code with the earlier ports), and spans code
   whose callers you could not name without searching (the deploy scripts and the tests that list
   every asset).
4. **Implement with `implement-issue`, and write the golden test and its tolerance rule first.**
   Build against a provisional bundle if research's release bundle is not ready, but do not merge
   until the golden test has passed against the release bundle.
5. **Write the package, then the asset.** The package reads the bundle once into a frozen dataclass,
   builds the input columns, runs each seed, reads out the quantiles, and averages the seeds. The
   asset lives in `src/nged_substation_forecast/defs/<x>_forecast_assets.py` and uses the helpers in
   `defs/_live_forecast.py`. The asset chooses the weather run, calls the package, writes the rows,
   and sends one degradation report per kind.
6. **Extend the image and the deploy scripts** (the files are listed under the traps below), and run
   `scripts/deploy/build_and_verify_image.sh` with the release bundle.
7. **Update the docs in the same PR**, including the first row of the released-bundles table.
8. **After the first live run, check the run's metadata** in the Dagster UI: `n_rows`,
   `n_time_series`, `nwp_init_time`, `model_release`, `research_commit`, and `refit_month`. The
   rerun sensor starts stopped, so the operator switches the sensor on when switching on the
   schedules.

## The bundle, format version 2

**A bundle is a plain directory with its own `README.md`, which describes the recipe step by step.**
The bundle's files:

- `manifest.json`, whose fields production reads or records: `bundle_format_version` (the string
  `"2"`), `model_release`, `refit_month`, `refit_time_utc`, `training_cutoff_utc`,
  `research_git.commit`, `library_versions` (which must record `torch`), `libraries_not_applicable`,
  `components.<name>.kind`, the seeds and files of each component, `shared_files`,
  `fixture_origins`, and `sha256`, the hash of every other file. A one-stage component lists `seeds`
  and `files` directly (the Primary substation bundle); a component of several stages lists them
  under `stages.<stage>` (the solar bundle).
- `config.json`: every constant. `shared` holds the constants of the contract and the grid, and
  `components.<name>.<stage>` holds each stage's constants, among them `quantile_levels`.
- A site file, such as `farms.json` or `primaries.json`, with each site's `time_series_id`,
  location, H3 cell, and power scale.
- `components/<kind>/`, or `components/<kind>/<stage>/` for a component of several stages:
  `columns.json` (the input columns in order), `standardisers.json`, and `weights/seed<N>.npz`. The
  `seed<N>.pt` copies are for research only, and the image leaves them out.
- `fixtures/<name>/origin=<date>/`: the raw ENS members, the half-hourly members, the ENS summary,
  the input matrix with a `raw__<column>` and a `std__<column>` for every input column, each seed's
  raw outputs and quantiles, and the contract rows in megawatts. The image leaves the fixtures out.
- `reference_check.py`: the research repository's standalone forward pass and quantile read-out,
  which reproduces the fixtures from the `raw__` columns. The script does not rebuild the `raw__`
  columns, so only production's golden test checks production's features.

**Each forecaster package carries its own bundle loader for now.** Under the v1.1 epic (issue 1720),
[issue 1766 (Examine how to reduce duplication and complexity across the forecaster
packages)](https://github.com/openclimatefix/nged-substation-forecast/issues/1766) looks at sharing
as much bundle-loading code as possible across the forecasters. Code needed by two forecasters goes
in `forecaster_common`, and no forecaster package imports another.

## Naming

**Derive every name from the model's display name, which states the site type, "neural net", and a
version: "Solar farm neural net v1".** Write the display name in full in prose, never a bare "v1".

| Name | Rule | Solar | Primary substation |
|---|---|---|---|
| Display name | `<Site type> neural net v<N>` | Solar farm neural net v1 | Primary substation neural net v1 |
| Bundle kind | `<site_type>_nn_v<N>` | `solar_farm_nn_v1` | `primary_substation_nn_v1` |
| Package, and `MODEL_NAME` | `<forecast type>_forecaster` | `solar_forecaster` | `substation_demand_forecaster` |
| `experiment_name` | `<site type>_forecaster` | `solar_farm_forecaster` | `primary_substation_demand_forecaster` |
| Asset | `live_<forecast type>_forecasts` | `live_solar_forecasts` | `live_primary_substation_forecasts` |
| Schedule, job, and sensor | `<asset>_schedule`, `<asset>_job`, `rerun_<asset>_on_the_day_run` | `live_solar_forecasts_schedule` | `live_primary_substation_forecasts_schedule` |
| Sentry cron monitor | the asset name in kebab case | `live-solar-forecasts` | `live-primary-substation-forecasts` |
| Bundle path setting, environment variable, image path | `<x>_bundle_path`, `<X>_BUNDLE_PATH`, `/app/<x>_bundle` | `solar_bundle_path` | `primary_substation_bundle_path` |
| Power scale in the site file | `power_scale_mw`, in megawatts | `power_scale_mw` | `capacity_mw` |
| Stage names | what the stage does, in snake case | `weather_to_power`, `calibrator`, `climatology` | one stage, so none |
| Degradation kinds | the input fault, in snake case | `day_run_missing`, `day_run_incomplete`, `climatology_rows`, `bundle_stale` | all but `climatology_rows`, plus four |

The wind plan on branch `serve-wind-forecast-1768` uses `wind_farm_nn_v1`, `wind_forecaster`,
`wind_farm_forecaster`, and `live_wind_forecasts`. The Primary substation names predate the rule in
two places, the package name and the `capacity_mw` field; follow the solar column for a new port.
Settle every name inside the bundle before research exports the release bundle: the loader keeps no
fallback for an old name, and renaming the Primary bundle's keys forced a re-export.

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
  the steps that differ for installing the new bundle, the image tag format, and backfilling;
- `docs/live_service/aws.md`: the build and push arguments, the tag, and the image paths;
- `docs/live_service/sentry.md`: the new cron monitor;
- `docs/architecture/production-deployment.md`: a section for the new asset;
- `CLAUDE.md`: the package table and the list of production assets;
- `docs/roadmap/live-service.md`, where the page names the forecast type's status.

## Traps the ports met

**Check the manifest's shape against the code before asking research for changes.**
`verify_bundle.py` and the loader read `components.<name>.kind`, `libraries_not_applicable`, and
`research_git` as an object with a `commit` key. The first wind export, by the wind plan's account,
had no component kind, no `libraries_not_applicable`, and `research_git` as a plain string, and
needed a re-export. Read the loader, not memory, before telling research what the bundle needs.

**The image build checks library versions against the manifest.** The build compares `torch`
(without the local label, so a CUDA wheel matches a CPU wheel of the same release), `holidays`, and
`pvlib` with the manifest. A bundle that reads no calendar or no sun position lists `holidays` or
`pvlib` in `libraries_not_applicable`. A manifest that records `holiday_calendar_sha256` is checked
on the England bank-holiday calendar instead of the `holidays` version.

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
  function;
- the interpolation of ENS to half-hours, which is shared code. A recipe trained on a different
  interpolant needs a decision from the maintainer, and the new interpolation code must degrade
  rather than raise.

**Refuse partitions by the refit time, not the export time.** The asset refuses a partition whose
origin is before `refit_time_utc`. The Primary substation asset once used the manifest's
`created_utc`, the time of the re-export, which refused honest backfills of the months between the
refit and the re-export.

**Each input column group can carry its own standardiser rule.** The Primary substation recipe uses
float32 with a clip at ±5 for the lag-free columns, float64 for the lag values, and no clip for the
trailing-weather columns. A missing value silently becomes the training mean unless the asset
reports it.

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

**A new bundle ripples through every file that enumerates forecasters.** The image tag names the
code and every bundle, `<commit>-d<demand release>-s<solar release>`, so the tag format changes in
`scripts/deploy/_image_tag.sh`, `build_and_verify_image.sh`, `push_and_deploy_image.sh`,
`verify_bundle.py` (the kind and its loader), the `Dockerfile` (a named build context and the bundle
path variable), `docs/live_service/aws.md`, and `docs/architecture/production-deployment.md`. These
tests enumerate assets, schedules, or kinds: `tests/test_image_tag.py`,
`tests/test_verify_bundle.py`, `tests/test_asset_layer_tags.py`, and `tests/test_sentry.py`. The
crontab drift guard and the failure hook in `test_sentry.py` pass when a new schedule is left out,
so the new job runs unguarded without a failing test.

**A rename in shared code reaches every forecast asset.** The solar port renamed the Sentry monitor
config to `FORECAST_MONITOR_CONFIG`, which touched the demand asset.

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

**Settle these decisions with the maintainer before research exports the release bundle:**

- **the manifest fields**: `refit_time_utc`, `model_release`, the quantile levels, the library
  versions or the holiday-calendar hash, `libraries_not_applicable`, and every name inside the
  bundle;
- **the library for the forward pass**: the Primary substation issue planned NumPy with SciPy and no
  `torch`, and the maintainer chose the CPU build of `torch` part-way through;
- **the policy for a missing weather run**: the first Primary substation plan retried and then wrote
  nothing, and the maintainer reversed the plan to forecast from the freshest usable older run and
  add a rerun sensor. That reversal was the largest late change;
- **the environment research exports from**: export from an environment whose `torch`, `holidays`,
  and `pvlib` versions match production's lockfile, or the image build rejects the bundle.

**Write down each research convention as the port finds it.** Every convention in the traps above
that the Primary substation port met was found by a reviewer or by an earlier research experiment,
not read from the bundle's `README.md`. A list kept in the plan stops the next reviewer finding the
same convention again.

**Run the golden tests by hand on every refit and after every merge of `main`.** CI has no fixtures
and skips the golden tests, which are the one end-to-end check of the forecast that this repository
has.
