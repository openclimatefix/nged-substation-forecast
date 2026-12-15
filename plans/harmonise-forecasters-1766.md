# Plan: harmonise the solar and Primary substation forecasters (issue 1766)

**The problem.** The two forecasters that serve a research bundle, `substation_demand_forecaster`
(Primary substation neural net v1) and `solar_forecaster` (Solar farm neural net v1), were built one
after the other and copy each other without sharing code. Each bundle loader repeats about 40 lines
of manifest handling. Each live asset repeats about 75 lines of degradation reports, row stamping,
and run metadata. The bigger cost is outside the packages: adding a forecaster means editing about
12 places by hand (the Dagster definitions, the schedules, the Sentry constants, two `Settings`
fields, the `Dockerfile`, three deploy scripts, and four tests), and two tests in
`tests/test_sentry.py` keep passing when a new forecaster is left out. The wind forecaster planned in
PR 1769 has written no code yet, so this is the cheapest moment to fix the design before a third
copy is made.

**The solution.** Four changes, each keeping every number the golden tests compare identical:

1. A shared bundle header in a new `forecaster_common.bundle` module of about 45 lines. Its
   `read_bundle_header` reads `manifest.json`, checks the format version and the single component
   and its kind, reads `config.json`, and returns the component's manifest entry, the config, and
   a `BundleRelease` (release number, research commit, refit month, refit time) that every bundle
   carries. Each package keeps its own reading of its own files on top.
2. One package shape: `KIND`, `MODEL_NAME`, `load_bundle(path)`, and a `<Name>Bundle` class with a
   `release` field.
3. A forecaster registry, `nged_substation_forecast.forecasters.LIVE_FORECASTERS`, holding one
   `LiveForecaster` entry per forecaster. The schedules, jobs, rerun sensors, Sentry names, the
   asset helpers in `defs/_live_forecast.py`, `scripts/deploy/verify_bundle.py`, and the tests that
   list forecasters all read the registry. The degradation reports and row stamping that both
   assets copy move into `defs/_live_forecast.py`, parameterised by the registry entry.
4. One bundles directory. The image carries every bundle under `/app/bundles/<name>/`, and
   `Settings` holds one `bundles_path` instead of one path per forecaster. The build script takes
   one bundles directory, copies each registered bundle into one Docker build context (leaving out
   the fixtures and the `.pt` weights), and builds the image tag from the registry.

After this, a new forecaster adds one package, one asset module, and one registry entry, and the
operator drops its bundle into the bundles directory.

## Verdict, size and departures

**Verdict: worth implementing, wider than the issue body.** Issue 1766 asks for a written
comparison, then a PR per worthwhile piece. The maintainer has asked (2026-12-15) for the solar and
Primary substation forecasters to be harmonised now, before the wind port writes code, with the
wind plan as the third caller to design against. The code survey behind this plan is the issue's
written comparison; its findings are summarised under "What is shared and what stays separate".

**Size: complex.** The five triggers:

- **What gets stored:** no change. Every `power_forecasts` row keeps its `experiment_name`,
  `power_fcst_model_name`, and values; the golden tests pin the values.
- **The production serving path:** yes. Both live assets, both loaders, the image layout, and the
  deploy scripts change.
- **A degradation rule:** yes, in mechanism only. The degradation reports move into shared helpers;
  every kind, message, and fingerprint stays the same.
- **More than one defensible design:** yes (how far to share the loader, where the registry lives,
  how the image carries N bundles).
- **Callers you could not name without searching:** yes (about 25 modules and 10 docs pages).

**Reviews:** both plan reviews (simplicity, then correctness) and the three diff reviews in
`implement-issue`. Every sub-agent runs on Sonnet, at the maintainer's request on 2026-12-15 while
credits are low.

**Departures from the issue body:**

- The issue scopes the examination to the two packages, the two assets, and the deploy path. This
  plan adds the Dagster wiring, `Settings`, and the tests that list forecasters, because those are
  where most of the per-forecaster cost sits.
- The issue suggests "a PR per piece". This plan proposes three PRs from one branch series (see
  "Risks and open questions", question 1), each green on its own.
- The issue asks whether the ENS summary wrappers share anything. They share about 5 lines of
  `upsample_members` set-up and the wind-speed expression. This plan leaves them separate, because
  the remaining steps (derived variables, null cleaning, origin offset, horizon, one run or many)
  differ, and the wind port adds its own interpolation choice.

## What is shared and what stays separate

| Piece | Decision | Why |
|---|---|---|
| Manifest header: read, format version, one component, kind, `config.json`, release fields | Shared: `forecaster_common.bundle.read_bundle_header` | Same code in both loaders; wind needs the same |
| `read_json`, `check`, quantile-level check | Shared in `forecaster_common.bundle` | Identical |
| The `KeyError` to `ValueError` wrapper in each `load_bundle` | Separate | Three lines each, and the two differ in which errors they convert; unifying would change the Primary substation loader's exception type for a missing file |
| Loading `seed<N>.npz` into tensors | Separate | Four lines each, with a different path rule |
| Shared-constant checks, site table, standardisers, stages, climatology | Separate | Different keys and meaning per recipe |
| Forward pass and read-out | Separate | Different networks; a shared seed-average helper would have to keep each package's float32 or float64 arithmetic, which the golden tests pin. The solar asset keeps calling its three stage functions |
| ENS summary wrappers | Separate | See departures |
| Asset reports: `report_degradation`, day-run-missing, incomplete run, stale bundle | Shared in `defs/_live_forecast.py`, with a per-asset consequence sentence | Same code, different tail sentence |
| Row stamping and common run metadata | Shared: `stamp_rows`, `release_metadata` | Same nine columns and seven keys |
| Asset bodies | Separate | Different inputs and steps; a template-method base would hide the order of the steps from the reader |
| Schedules, jobs, rerun sensors | Built per registry entry by one factory | Same code with a different asset name |
| Golden-test scaffolding: fixture discovery, origin parse, `max_relative` | Shared in `tests/_golden.py`, following the existing `tests/_*.py` helper modules | Same code |
| Bundle test writers: `write_json`, the manifest scaffold | Shared in `tests/_bundle_test_data.py` | Same code |

## Solution

### Walk through

**The happy path.** At 12:00 UTC the schedule that `defs/schedules.py` builds for the registry entry
`primary_substation` requests today's partition of `live_primary_substation_forecasts`. The asset
reads `Settings().bundles_path`, joins the entry's `name` (`"primary_substation"`), and calls
`substation_demand_forecaster.load_bundle`. That loader first calls
`forecaster_common.bundle.read_bundle_header(path, kind=KIND)`, which reads `manifest.json`, checks
`bundle_format_version == "2"`, checks there is one component of kind `primary_substation_nn_v1`,
reads `config.json`, and returns the component's name and manifest entry, the parsed
`config.json`, and a `BundleRelease`. The loader then checks its own shared constants and the
quantile levels (through `check_quantile_levels`), reads `primaries.json`, the standardisers, and
the weights as today, and returns a `PrimarySubstationBundle`
whose `release` field is the header's `BundleRelease`. The asset passes `bundle.release` to
`refuse_a_forecast_before_the_refit_time`, builds the inputs, and calls the package's `forecast()`
exactly as today. It then calls `stamp_rows(quantiles, forecaster=entry, release=bundle.release,
nwp_init_time=..., power_fcst_init_time=...)`, which adds the nine columns every `PowerForecast`
row carries and validates the frame, writes the rows with `write_forecast`, and returns
`MaterializeResult` metadata that starts from `release_metadata(...)` and adds the asset's own
keys. The solar asset follows the same path with the entry `solar_farm`, and still calls its three
stage functions (`weather_to_power_quantiles`, `calibrate`, `assemble`).

**The main branches.**

- *A missing or late day's run.* Each asset still chooses its weather run as today. The
  day-run-missing report becomes `report_day_run_missing(context, forecaster=entry, ...,
  consequence=...)` in `defs/_live_forecast.py`. The shared function builds the common sentence
  (run date, age in missed runs, the 09:00 UTC native origin), and the asset passes the tail that
  says what it did (training mean for the Primaries, climatology for the farms). The message text
  reaching Sentry is unchanged, so existing Sentry issues keep grouping.
- *The rerun sensor.* `defs/schedules.py` builds one job, one schedule, and one rerun sensor per
  registry entry with a factory, keeping today's names (`<asset>_job`, `<asset>_schedule`,
  `rerun_<asset>_on_the_day_run`) so the Dagster UI and the AWS runbook's step 16 do not change.
- *Building the image.* `scripts/deploy/build_and_verify_image.sh <bundles-dir>` lists the
  registry with `python scripts/deploy/forecasters.py` (one line per entry: bundle directory name,
  kind, tag letter), checks that `<bundles-dir>` holds exactly those directories, and copies each
  into a staging directory with `rsync --exclude fixtures/ --exclude '*.pt'`. The staging copy
  resolves symlinks, so an operator can point the bundles directory at research's export folders.
  The build passes the staging directory as the one build context `bundles`; the `Dockerfile` has
  one `COPY --from=bundles . /app/bundles/`. The tag is `<commit>-d<release>-s<release>`, built
  from the registry's tag letters in registry order, so today's tag format is unchanged.
  `verify_bundle.py` then runs in the image once per registry entry, choosing the loader from the
  entry rather than from an if/else on the kind.

**The main error paths.**

- A bundle that is missing, has another format version or kind, a wrong quantile level, or a
  missing key raises the same exception as today, and the run fails tagged `run_failed`.
- Every report still runs under `guarded`, so a bug in a shared report helper is caught and
  reported as today and cannot stop the forecast.
- A bundles directory with a missing or an unregistered subdirectory fails the build script before
  `docker build`, with the directory named.

### What changes, file by file

**`packages/forecaster_common/src/forecaster_common/bundle.py`** (new, about 45 lines):

- `BUNDLE_FORMAT_VERSION = "2"`, moved from both packages.
- `BundleRelease` (frozen): `model_release`, `research_commit`, `refit_month`, `refit_time_utc`.
- `read_json`, `check(name, found, expected)`, `check_quantile_levels(levels)`.
- `read_bundle_header(path, kind) -> tuple[str, dict, dict, BundleRelease]`: the component's name
  and manifest entry, the parsed `config.json`, and the release. A plain tuple, because each
  loader unpacks it once.

**`packages/substation_demand_forecaster/src/substation_demand_forecaster/`:**

- `bundle.py`: `Bundle` becomes `PrimarySubstationBundle`; the four release fields become
  `release: BundleRelease`; `PRIMARY_SUBSTATION_NN_V1_RECIPE` becomes `KIND`; `_read_bundle` uses
  `read_bundle_header` and `check_quantile_levels`; `_read_json` and `_check` go. The `KeyError`
  wrapper, its "experiment 741" hint, and the uncaught `FileNotFoundError` stay as they are.
  `require_servable_bundle` stays (see question 5).
- `__init__.py`: keeps `MODEL_NAME`.
- `features/*.py`, `neural_network.py`: the `Bundle` type annotation renamed.

**`packages/solar_forecaster/src/solar_forecaster/`:**

- `bundle.py`: `SolarBundle` becomes `SolarFarmBundle`; release fields become `release`;
  `SOLAR_FARM_NN_V1_KIND` becomes `KIND`; uses the shared header and checks.

**`src/nged_substation_forecast/forecasters.py`** (new, outside `defs/` so the deploy script can
import the registry without importing Dagster definitions):

- `LiveForecaster` (frozen): `name` (`"primary_substation"`, `"solar_farm"`), `asset_name`,
  `experiment_name`, `model_name`, `kind`, `load_bundle`, `tag_letter`, `monitor_slug`,
  `degraded_fingerprint`, `job_description`.
- `LIVE_FORECASTERS: Final[tuple[LiveForecaster, ...]]`, and `bundle_path(forecaster, settings)`.
- The values are today's: `experiment_name` `primary_substation_demand_forecaster` and
  `solar_farm_forecaster`, slugs `live-primary-substation-forecasts` and `live-solar-forecasts`,
  fingerprints from `_sentry.py`, tag letters `d` and `s`.

**`src/nged_substation_forecast/defs/_live_forecast.py`:** new `report_degradation`,
`report_day_run_missing`, `report_incomplete_run`, `report_bundle_staleness` (the `guarded` call
both assets copy), `read_forecast_nwp` (the `_read_native_nwp` wrapper), `stamp_rows`, and
`release_metadata`. Existing helpers that take a bundle's four release fields take a
`BundleRelease`.

**`defs/primary_substation_forecast_assets.py` and `defs/solar_forecast_assets.py`:** drop the
copied helpers and call the shared ones; read their constants (`ASSET_NAME`, `EXPERIMENT_NAME`)
from their registry entry. The asset docstrings keep their full operator text.

**`defs/schedules.py`, `definitions.py`, `_sentry.py`:** a factory `live_forecast_jobs(forecaster)`
returns the job, schedule, and rerun sensor; `definitions.py` collects them for every registry
entry. `_sentry.py` keeps `FORECAST_MONITOR_CONFIG`; the per-forecaster slug and fingerprint
constants move into the registry.

**`packages/contracts/src/contracts/settings.py`:** `primary_substation_bundle_path` and
`solar_bundle_path` become `bundles_path`, defaulting to `<local_artifacts_path>/bundles`
(question 4).

**`Dockerfile`, `scripts/deploy/_image_tag.sh`, `build_and_verify_image.sh`,
`push_and_deploy_image.sh`, `verify_bundle.py`, new `scripts/deploy/forecasters.py`:** as in the
walk through. `push_and_deploy_image.sh` takes the same one bundles directory, so both scripts
derive the same tag.

### Reuse of existing code

- `forecaster_common` already holds the code the forecasters share and exists so that no forecaster
  package imports another; the new `bundle` module goes there.
- `defs/_live_forecast.py` already holds the shared asset helpers; the moved reports join them.
- `defs/schedules.py` already has `_rerun_on_the_day_run` and `_rerun_description`, parameterised
  by asset name; the factory wraps them.
- No registry exists today. `defs/_tags.py` holds `PRODUCTION_LAYER_TAGS`, which is not
  per-forecaster.

### Design-philosophy check

- **Inherent stability.** The change is to production code, so every degradation path stays as
  it is: the same kinds, the same messages, the same fingerprints, every report under `guarded`.
  Raising stays reserved for our own faults (an unservable bundle, a contract violation, a
  partition before the refit time).
- **Design principle 2 (complexity belongs offline).** The serving path gets shorter: one
  `forecast()` call per asset.
- **Design principle 5 (everything around the model is general-purpose).** The registry makes the
  scheduling, telemetry, and deployment around each forecaster general-purpose, which is the
  principle's aim.
- **Design principle 16 (a failure names its own cause).** Kept: the registry carries each
  forecaster's fingerprint and monitor slug, and the shared reports put the asset name in every
  message.
- Serves `H1` (a service that mostly runs itself) by making the third and later forecasters cheaper
  to add without a missed wiring step.

### Tests

**The safety net is the golden tests, run before and after each PR against the real bundles.**
`tests/test_substation_demand_forecaster_golden.py` and `tests/test_solar_forecaster_golden.py`
skip in CI. The implementer runs both, in the main checkout's data, before the first commit (to
record the baseline) and after each PR, with `BUNDLES_PATH` pointing at a directory holding
`primary_substation` and `solar_farm` symlinks to the bundles in the main checkout's `.env`. A run
that reports only skips counts as not run.

New tests, each failing on `main` today:

- `packages/forecaster_common/tests/test_bundle.py`: `read_bundle_header` raises `ValueError` on a
  wrong format version, two components, a wrong kind, a missing key, and a missing file, and returns
  the four release fields. Fails on `main`: the module does not exist.
- `tests/test_forecasters.py`: every registry entry's `load_bundle` loads that package's synthetic
  bundle and its `kind` matches the bundle's; every entry has a job, a schedule, and a rerun sensor
  in `definitions`; no two entries share a name, tag letter, slug, or fingerprint. Fails on `main`:
  no registry.
- `tests/test_sentry.py`: the crontab drift guard and the failure-hook test iterate over the
  jobs and schedules that `definitions.py` actually loads, selecting the jobs whose asset is a
  registry entry's `asset_name`, and assert one job, one schedule, and one sensor per entry.
  Deriving the lists from Dagster's definitions, not from the registry alone, means the test checks
  what the code location serves. Mutation check: deleting one entry's schedule from the factory
  output fails the test, where today a third forecaster left out passes.
- `tests/test_image_tag.py`: the tag for a bundles directory with releases 3 and 7 is
  `<commit>-d3-s7`; a missing subdirectory and an extra subdirectory each exit 2. Fails on `main`:
  the script takes two positional arguments.
- `tests/test_verify_bundle.py`: the loader is chosen from the registry; a bundle under the other
  forecaster's directory fails.
- The degradation messages: the existing asset tests in `tests/test_live_primary_substation_forecasts.py`
  and `tests/test_solar_forecast_assets.py` assert the report kinds and message text, so they pin
  the moved reports. Where a message is not asserted today, add an assertion before moving the
  report, so the move is checked.

Changed tests: every test that imports `Bundle`, `SolarBundle`, the two kind constants,
`write_solar_bundle`, or the two bundle-path settings (about 12 modules). The two loader test
suites lose the cases the shared module's tests now cover. Golden-test scaffolding moves into
`tests/_golden.py`.

### Docs to update

- `docs/live_service/operations.md`: the bundle install steps and the golden-test commands
  (`BUNDLES_PATH`), the image tag paragraph, and the asset sections' mention of image paths.
- `docs/live_service/aws.md`: the build and push commands take one bundles directory; the image
  path `/app/bundles/<name>`.
- `docs/live_service/setup.md`: the `BUNDLES_PATH` setting.
- `docs/live_service/sentry.md`: where the monitor slugs are defined.
- `docs/architecture/production-deployment.md`: the registry and the one bundles directory.
- `docs/architecture/overview.md` where it names the bundle paths.
- `CLAUDE.md`: the package table (`forecaster_common` gains bundle reading; `solar_forecaster` row
  already present), the asset list's bundle-path settings.
- The three package READMEs.
- The `port-research-model` skill (PR 1773) is rewritten afterwards, in its own PR, around this
  design.

### Verification commands

The green-before-push set from `implement-issue`, plus:

```bash
BUNDLES_PATH=<dir of symlinks> uv run pytest tests/test_substation_demand_forecaster_golden.py \
    tests/test_solar_forecaster_golden.py   # must report passes, not skips
scripts/deploy/build_and_verify_image.sh <bundles-dir>   # with the deployed releases
uv run dagster definitions validate -m nged_substation_forecast.definitions   # every job, schedule and sensor loads
uv run mkdocs build --strict   # and read the changed pages' rendered HTML
```

## Risks and open questions

1. **One PR or three?** Recommendation: three PRs, merged in order, each green and each running
   the golden tests. (a) The packages: `forecaster_common.bundle` and the renames. (b) The
   registry, the shared asset helpers, schedules, Sentry, and their tests. (c) The bundles
   directory: `Settings`, `Dockerfile`, deploy scripts, `verify_bundle.py`, and the AWS runbook.
   Each PR is reviewable in GitHub's UI; one PR would be about 1,500 changed lines.
2. **Is the bundles directory (PR c) worth its cost now?** The simplicity review recommends leaving
   it out: today each bundle costs 2 `Dockerfile` lines, one `Settings` field, and one script
   argument, so wind would add about 5 small edits by hand. PR c changes the operator's procedure
   (two environment variables become one, in the local `.env` and the AWS task definition) and adds
   a staging copy to the build. Recommendation: do PR c, because the maintainer's aim is that a new
   forecaster edits no deploy file, and the deploy scripts and image tag must change for a third
   bundle anyway. If the maintainer prefers the smaller change, PR c becomes: the deploy scripts
   and the image tag read the registry, and the `Dockerfile` and `Settings` keep one entry per
   bundle.
3. **Names stored in `power_forecasts` stay as they are.** `experiment_name`
   (`primary_substation_demand_forecaster`, `solar_farm_forecaster`) and `power_fcst_model_name`
   (`substation_demand_forecaster`, `solar_forecaster`) are on every stored row, so renaming either
   splits the history of one forecaster across two names. The package name
   `substation_demand_forecaster` also breaks the naming rule but equals the stored
   `power_fcst_model_name`. Recommendation: rename neither; the port skill records the stored
   names as fixed and states the rule for new forecasters. Alternative: rename the package to
   `primary_substation_forecaster` and keep `MODEL_NAME` as is, so package and stored name differ.
4. **`Settings` loses two fields for one (PR c only).** `contracts` holds `Settings`, so this is a
   change to a
   contract package, though not to a Patito schema. Recommendation: make the change; nothing
   outside this repository reads these settings. The local `.env` and the AWS task definition's
   environment change from two variables to one, which the runbook covers.
5. **`require_servable_bundle`.** The Primary substation loader accepts a bundle whose
   `cams_columns_source` is `arm replay`, which production cannot serve, and a second call refuses
   it. Recommendation: keep the split for now, because the research arm `replay` is still loaded
   by tests; fold it into `load_bundle` once no test needs it.
6. **The asset bodies stay separate.** A shared skeleton (a template method taking hooks for
   "read", "build", "forecast") would remove about 8 call lines per asset and hide the order of the
   steps behind indirection. Recommendation: keep each asset body explicit.
7. **The registry lives in `src/nged_substation_forecast/forecasters.py`, not `forecaster_common`.**
   The registry imports every forecaster package, and `forecaster_common` is imported by them, so
   putting it there would be an import cycle. The deploy script imports the registry from the
   image, so `nged_substation_forecast/__init__.py` must stay free of Dagster imports (it is today).
8. **The wind plan changes.** The wind port will add one registry entry, one package with `KIND`,
   `load_bundle`, and `WindFarmBundle`, and one asset module, and will not touch the
   deploy scripts, `Settings`, `Dockerfile`, or `test_sentry.py`. The wind-only pieces the wind
   session listed (a `std_scale` on `mixture_quantiles`, the PCHIP interpolation, a centre
   constant) stay in the wind PR.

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
