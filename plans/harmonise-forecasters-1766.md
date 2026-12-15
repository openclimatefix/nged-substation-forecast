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

**The solution.** Five changes, each keeping every number the golden tests compare identical:

1. A shared bundle header in a new `forecaster_common.bundle` module of about 45 lines. Its
   `read_bundle_header` reads `manifest.json`, checks the format version and the single component
   and its kind, reads `config.json`, and returns the component's manifest entry, the config, and
   a `BundleRelease` (release number, research commit, refit month, refit time) that every bundle
   carries. Each package keeps its own reading of its own files on top.
2. One package shape: `KIND`, `MODEL_NAME`, `load_bundle(path)`, and a `<Name>Bundle` class with a
   `release` field.
3. A forecaster interface, `forecaster_common.served.ServedForecaster`, a `typing.Protocol` that
   each loaded bundle satisfies. The bundle says which inputs it needs, `prepare(...)` builds the
   inputs and returns the input degradation checks, and `forecast(...)` returns the quantiles in
   megawatts and any output checks. Degradations are returned as data; packages hold no Dagster
   or Sentry code.
4. A forecaster registry, `nged_substation_forecast.forecasters.LIVE_FORECASTERS`, holding one
   `LiveForecaster` entry per forecaster, and one generic asset factory,
   `defs/live_forecast_assets.py`, that builds every live forecast asset from its entry: load the
   bundle, read the inputs it declares, call `prepare`, run the input checks under `guarded`, call
   `forecast`, run its checks, stamp and write the rows. The schedules, jobs, rerun sensors, Sentry names,
   `scripts/deploy/verify_bundle.py`, and the tests that list forecasters all read the registry.
5. One bundles directory. The image carries every bundle under `/app/bundles/<name>/`, and
   `Settings` holds one `bundles_path` instead of one path per forecaster. The build script takes
   one bundles directory, copies each registered bundle into one Docker build context (leaving out
   the fixtures and the `.pt` weights), and builds the image tag from the registry.

After this, a new forecaster adds one package and one registry entry, and the operator drops its
bundle into the bundles directory.

**Maintainer decisions (2026-12-15).** Three PRs (question 1). PR c's bundles directory goes ahead
(question 2). The names stored on `power_forecasts` rows stay as they are (question 3). The
forecaster interface and the generic asset factory join PR b, after a further correctness review of
that part of the plan.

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
| Asset reports: `report_degradation` and the stale-bundle call | Shared in `defs/_live_forecast.py`, taking the registry entry | Same code; only the asset name, the fingerprint, and the stale-bundle consequence sentence differ |
| Asset reports: day-run-missing and incomplete run | Separate | The two assets' messages differ in more than a tail (the no-run sentence, the H3 cells named, solar's count of half-hours beyond the run), and the incomplete-run reports find their faults differently; a shared function would need several text parameters |
| Row stamping and common run metadata | Shared: `stamp_rows`, `release_metadata` | Same seven columns and seven keys |
| Asset bodies | Separate | Different inputs and steps; a template-method base would hide the order of the steps from the reader |
| Schedules, jobs, rerun sensors | Built per registry entry by one factory | Same code with a different asset name |
| Golden-test scaffolding: fixture discovery, origin parse, `max_relative` | Shared in `tests/_golden.py`, following the existing `tests/_*.py` helper modules | Same code |
| Bundle test writers: `write_json`, the manifest scaffold | Shared in `tests/_bundle_test_data.py` | Same code |

## The forecaster interface (PR b)

**The interface sits between the Dagster asset and the forecaster package.** The asset knows
Dagster, Delta, Sentry, and the delivery contract; the package knows its bundle, its features, and
its neural network. Today each asset mixes both; after PR b each package's bundle class satisfies
one `typing.Protocol`, and one generic asset drives every package the same way. The protocol is
structural, not a parent class: each bundle class satisfies it by having the right attributes and
methods, and each loader is composed from the shared functions of PR a. A parent class holding the
bundle loading was rejected, because beyond the manifest header the loaders share nothing, and a
template method would hide each loader's order behind hooks.

**The forecast runs in two phases, so every input degradation reaches Sentry before the neural
network runs.** Today the Primary substation asset sends its seven reports before the forward pass,
so a forward pass that raises on degraded input still leaves a Sentry event naming the cause. A
single `forecast()` returning every check afterwards would lose those events, which breaks the rule
that telemetry names the fault. The protocol therefore splits the work at the same point:
`prepare` builds the inputs and returns the input checks, the asset runs those checks, then
`forecast` runs the neural network and returns any output checks.

**`forecaster_common/served.py`** (new, no Dagster, no Delta reads):

- `Degradation` (frozen): `kind` (for example `"day_run_missing"`) and `message`. The message
  omits the asset name; the asset prepends `f"{asset_name} "`, which reproduces today's text,
  because every message today, including the stale-bundle report's, starts with that prefix.
- `CheckOutcome` (frozen): `degradation` (`Degradation | None`) and `metadata` (the run-metadata
  keys the check contributes, such as `incomplete_history_runs`).
- `DegradationCheck` (frozen): `what` (completing "Could not ...", as `guarded` takes today) and
  `check: Callable[[], CheckOutcome]`. **Every check computes its values inside `check()`, never
  in `prepare` or `forecast`,** so a bug in that computation is caught by `guarded` as today. A
  check that fails under `guarded` contributes no metadata, and the Sentry event carries its stack
  trace.
- `InputWindow` (frozen): `oldest_weather_run` (the earliest 00Z run to read, today 14 days before
  the day's run for the Primaries and 13 for the farms), `weather_columns`, `h3_cells`, and
  `power` (`tuple[datetime, datetime] | None`: the half-open window of cleaned power to read for
  `time_series_ids`, computed from the package's own native origin; `None` for solar).
- `PreparedForecast[InputsT]` (frozen, generic): `weather_init_time` (`datetime | None`),
  `inputs` (the package's own input object, opaque to the asset), `checks`
  (`tuple[DegradationCheck, ...]`), and `metadata` (plain values computed outside any check, which
  today are computed unguarded too, such as `missing_history_runs` and
  `n_primaries_without_readings`).
- `ServedForecast` (frozen): `quantiles` (a frame of `time_series_id`, `valid_time`, and the 13
  delivery quantile columns in megawatts or megavolt-amperes, after every scaling, clamp, and
  window filter the package applies), `checks`, and `metadata`.
- `ServedForecaster[InputsT]` (`typing.Protocol`):
    - `release: BundleRelease` and `time_series_ids: tuple[int, ...]`;
    - `stale_bundle_consequence: str`, the sentence the stale-bundle report ends with;
    - `input_window(nwp_init_time) -> InputWindow`;
    - `prepare(*, nwp_init_time, weather, cleaned_power) -> PreparedForecast[InputsT]`, where
      `weather` is the native ENS rows the asset read and `cleaned_power` is `None` when the
      window's `power` is `None`;
    - `forecast(prepared: PreparedForecast[InputsT]) -> ServedForecast`.

**Each package's two phases hold what its asset does today between the reads and the write.**

- *Primary substation.* `prepare` runs `summarise_runs`, chooses the weather run,
  `build_input_matrix`, and `build_expected_rows`, and returns the seven checks the asset sends
  before the forward pass today, in today's order: `day_run_missing`, `history_runs_missing`,
  `history_run_incomplete`, `day_run_incomplete`, `primaries_without_readings`, and
  `expected_weather_uncovered` (the stale-bundle report is sent by the asset). `forecast` runs the
  network's `forecast`, scales to megawatts, joins the capacity, clamps the MVA Primaries, and
  filters to the 14-day window, as `contract_rows` does today, and returns no checks. The report
  functions move into a new `substation_demand_forecaster/degradation.py` as functions returning a
  `CheckOutcome`.
- *Solar farm.* `prepare` runs `choose_weather_run` and `build_inputs` and returns the
  `day_run_missing` and `day_run_incomplete` checks. `forecast` runs the three stage functions and
  the Float32 cast, and returns the `climatology_rows` check and the `n_daylight_rows` and
  `n_climatology_rows` metadata. Solar's two input reports therefore reach Sentry before the
  forward pass, where today they follow it.

**The generic asset, `defs/live_forecast_assets.py`, builds one asset per registry entry.**
`live_forecast_asset(entry)` returns an `@asset` with `name=entry.asset_name` (so the asset keys,
and with them the stored materialisations and the rerun sensor's reads, are unchanged),
`description=entry.description` (today's operator docstring, word for word),
`tags=PRODUCTION_LAYER_TAGS`, `partitions_def=ecmwf_ens_partitions`, and `deps=entry.deps`
(`["ecmwf_ens", "clean_nged_power_data"]` for the Primaries, `["ecmwf_ens"]` for the farms). Neither
asset has a retry policy or `op_tags` today. `definitions.py` passes the built assets explicitly,
because `load_assets_from_modules` finds only module-level names. The body:

1. loads the bundle with `entry.load_bundle`, then `entry.require_servable` if set;
2. calls `refuse_a_forecast_before_the_refit_time(bundle.release, ...)`;
3. calls `bundle.input_window(nwp_init_time)` and reads the ENS rows and, if the window has one,
   the cleaned power, each under its own `retry_transient_io` call with today's `what` text;
4. calls `bundle.prepare(...)`;
5. sends the stale-bundle report, then runs each of `prepared.checks` under `guarded`; for each
   `Degradation`, logs `context.log.warning` with the prefixed message and calls
   `report_degradation` with the entry's fingerprint;
6. calls `bundle.forecast(prepared)` and runs its checks the same way;
7. stamps the rows with `stamp_rows`, writes them with `write_forecast` (which checks in to the
   entry's monitor for today's partition), and returns `release_metadata(...)` merged with every
   phase's and every check's metadata. `nwp_init_time` in the metadata keeps today's format,
   `"none"` or `str(datetime)`, because the rerun sensor parses it.

**Behaviour changes, stated for review.** (a) The order of Sentry events within one run changes:
the stale-bundle report comes first, and solar's two input reports move before its forward pass.
Each event is fingerprinted by kind, so grouping does not change. (b) The Primary substation
asset's `incomplete_history_runs` metadata comes from its check's `CheckOutcome`; if that check
raises, the key is missing, where today the faults are filled in before the report runs.

**What a reader gives up.** The asset body no longer names each forecaster's steps; a reader
follows `prepare` and `forecast` into the package, which read top to bottom. The asset's seven
steps are the same for every forecaster.

### One architecture, several bundles

**A registry entry is a deployment (one bundle, one asset), not an architecture, so one package can
serve several entries.** The maintainer expects the Grid Supply Point (GSP) and Bulk Supply Point
(BSP) forecasters to share one architecture with two sets of weights, one trained on both GSPs and
one on both BSPs (2026-12-15; not built in this work). The design must let that be two registry
entries pointing at one package, with no second package. The plan already keys everything that
differs per deployment by the entry: the bundle directory (`entry.name`), the asset, the
`experiment_name`, the image-tag letter, the monitor slug, and the fingerprint. Three further rules
keep that true:

- **The bundle kind names the architecture, and several entries may share one kind.** The
  registry test asserts that names, tag letters, slugs, and fingerprints are unique, and does not
  assert that kinds are. `verify_bundle.py` checks each bundle directory against its own entry's
  kind, which cannot tell a GSP bundle from a BSP bundle. The GSP and BSP work therefore adds a
  check that each entry's bundle holds the expected sites (for example a `site_type` field in the
  bundle's site file, compared with the entry); until then `verify_bundle.py` prints each bundle's
  `time_series_ids` so the operator can see which sites it holds.
- **Nothing in a package hard-codes its site count or its site list.** Both packages read their
  sites from the bundle's site file today (`primaries.json`, `farms.json`); the plan keeps that,
  and the protocol's `time_series_ids` and `input_window` come from the bundle.
- **Text that names the site type comes from the bundle, not the package.** The Primary
  substation messages say "the Primaries' H3 cells" and "Primaries without readings"; a GSP
  deployment of the same package would need "the GSPs'". PR b moves those words into one
  constant per package; making them a bundle field is left to the GSP and BSP work, because the
  research export for those bundles does not exist yet.

The package name then names the architecture rather than one site type. The skill rewrite records
this as part of the naming rule.

## Solution

### Walk through

**The happy path.** This paragraph describes the state after PR a and PR b; the section above gives
the asset's seven steps. At 12:00 UTC the schedule that `defs/schedules.py` builds for the registry
entry `primary_substation` requests today's partition of `live_primary_substation_forecasts`, which
`live_forecast_asset` built from that entry. The asset reads `Settings().bundles_path`, joins the
entry's `name` (`"primary_substation"`), and calls `substation_demand_forecaster.load_bundle`. That
loader first calls `forecaster_common.bundle.read_bundle_header(path, kind=KIND)`, which reads
`manifest.json`, checks `bundle_format_version == "2"`, checks there is one component of kind
`primary_substation_nn_v1`, reads `config.json`, and returns the component's name and manifest
entry, the parsed `config.json`, and a `BundleRelease`. The loader then checks its own shared
constants and the quantile levels (through `check_quantile_levels`), reads `primaries.json`, the
standardisers, and the weights as today, and returns a `PrimarySubstationBundle` whose `release`
field is the header's `BundleRelease`. The asset calls the entry's `require_servable`
(`require_servable_bundle`), passes `bundle.release` to `refuse_a_forecast_before_the_refit_time`,
reads the inputs the bundle's `input_window` declares, and calls `bundle.prepare(...)`, which builds
the input matrix. The asset sends the stale-bundle report and the input checks, then calls
`bundle.forecast(prepared)`, which runs the network and scales, joins, clamps, and filters the
quantiles as `contract_rows` does today. The asset then calls `stamp_rows(quantiles,
forecaster=entry, release=bundle.release, nwp_init_time=..., power_fcst_init_time=...)`. That
function appends the seven columns every `PowerForecast` row carries after the quantile columns, in
today's order and dtypes (`ml_flow_experiment_id` null Int32, `nwp_init_time`,
`power_fcst_model_name`, `experiment_name`, `power_fcst_model_version` Int16,
`power_fcst_init_time`, `fold_id="live"`), and validates the frame. The asset writes the rows with
`write_forecast`, and returns `MaterializeResult` metadata that starts from `release_metadata(...)`
and adds the asset's own keys from `forecast.metadata`. The solar asset is built by the same factory
from the entry `solar_farm`; its `forecast` calls the three stage functions
(`weather_to_power_quantiles`, `calibrate`, `assemble`).

**The main branches.**

- *A missing or late day's run.* Each package's `prepare` still chooses its weather run as
  today and returns a `day_run_missing` check that builds today's message. The generic asset runs
  the check under `guarded` and sends the result through
  `report_degradation(forecaster=entry, kind=..., message=..., settings=...)`. The Sentry
  fingerprint stays `[the forecaster's fingerprint, kind, environment]`, which holds no message
  text, so existing Sentry issues keep grouping.
- *The rerun sensor.* `defs/schedules.py` builds one job, one schedule, and one rerun sensor per
  registry entry with a factory, keeping today's names (`<asset>_job`, `<asset>_schedule`,
  `rerun_<asset>_on_the_day_run`, each set with an explicit `name=`), because Dagster keys run
  history and sensor cursors by name and the AWS runbook's step 16 names them. The factory keeps
  `hooks={sentry_capture_failure}`, the `0 12 * * *` cron in UTC, `minimum_interval_seconds=600`,
  the sensor's stopped default, and passes today's descriptions explicitly.
- *Building the image.* `scripts/deploy/build_and_verify_image.sh <bundles-dir>` lists the
  registry with `uv run --frozen python scripts/deploy/forecasters.py` (one line per entry: bundle
  directory name, kind, tag letter), checks that `<bundles-dir>` holds exactly those directories,
  and copies each into a staging directory with `rsync -a --copy-links --exclude /fixtures/
  --exclude '*.pt'`. `--copy-links` resolves symlinks, so an operator can point the bundles
  directory at research's export folders; the anchored `/fixtures/` matches the `Dockerfile`'s
  top-level `--exclude=fixtures`. A stray file in the staging copy still fails `verify_bundle.py`,
  which rejects any shipped file the manifest does not list.
  The build passes the staging directory as the one build context `bundles`; the `Dockerfile` has
  one `COPY --from=bundles . /app/bundles/`. The tag is `<commit>-d<release>-s<release>`, built
  from the registry's tag letters in registry order, so today's tag format is unchanged.
  `verify_bundle.py` then runs in the image once per registry entry. It calls the entry's
  `load_bundle`, then the entry's `require_servable` hook if the entry has one (the Primary
  substation entry's is `require_servable_bundle`), and prints a summary built from
  `bundle.release` and the entry's `count_time_series(bundle)`, so no branch names a kind.

**The main error paths.**

- A bundle that is missing, has another format version or kind, a wrong quantile level, or a
  missing key raises the same exception type as today, and the run fails tagged `run_failed`.
  Two messages change wording: the Primary substation kind check now uses the shared `check`
  ("bundle component kind is ...") instead of "bundle recipe ... is not implemented", and the
  solar loader reads `config.json` before checking its stage names, so a bundle with both faults
  reports the config fault first. The loader tests' `match=` strings are updated to the shared
  wording.
- Every report still runs under `guarded`, so a bug in a shared report helper is caught and
  reported as today and cannot stop the forecast.
- A bundles directory with a missing or an unregistered subdirectory fails the build script before
  `docker build`, with the directory named.

### What changes, file by file

**`packages/forecaster_common/src/forecaster_common/bundle.py`** (new, about 45 lines):

- `BUNDLE_FORMAT_VERSION = "2"`, moved from both packages.
- `BundleRelease` (frozen): `model_release`, `research_commit`, `refit_month`, `refit_time_utc`.
- `read_json`, `check(name, found, expected)`, `check_quantile_levels(levels, name)` (`name` keeps
  the solar loader's per-stage messages).
- `read_bundle_header(path, kind) -> tuple[str, dict, dict, BundleRelease]`: the component's name
  and manifest entry, the parsed `config.json`, and the release. A plain tuple, because each
  loader unpacks it once. A missing key or file raises `KeyError` or `FileNotFoundError`, which each
  package's `load_bundle` converts as today.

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
  `experiment_name`, `model_name`, `kind`, `load_bundle`, `require_servable` (optional),
  `count_time_series`, `tag_letter`, `monitor_slug`, `degraded_fingerprint`, `job_description`,
  `description` (the asset's operator docstring).
- The module imports the two forecaster packages and nothing from Dagster or `_sentry.py`, because
  `verify_bundle.py` imports it inside the image and `_sentry.py` imports Dagster and `sentry_sdk`.
  The slug and fingerprint strings move here, and `_sentry.py` reads them from here.
- `LIVE_FORECASTERS: Final[tuple[LiveForecaster, ...]]`, and `bundle_path(forecaster, settings)`.
- The values are today's: `experiment_name` `primary_substation_demand_forecaster` and
  `solar_farm_forecaster`, slugs `live-primary-substation-forecasts` and `live-solar-forecasts`,
  fingerprints from `_sentry.py`, tag letters `d` and `s`.

**`src/nged_substation_forecast/defs/_live_forecast.py`:** new `report_degradation`,
`report_bundle_staleness` (the `guarded` call both assets copy), `stamp_rows`, and
`release_metadata`. Existing helpers that take a bundle's four release fields take a
`BundleRelease`.

**`defs/primary_substation_forecast_assets.py` and `defs/solar_forecast_assets.py`:** deleted.
Their read helpers move into `defs/_live_forecast.py`, their forecasting steps and report
functions into the packages (see "The forecaster interface"), and their docstrings into the
registry entries' `description`. **`defs/live_forecast_assets.py`** (new) holds
`live_forecast_asset(entry)` and builds the assets from `LIVE_FORECASTERS`.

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
  Because `guarded` would swallow a bug in a shared report helper, the tests assert each moved
  report's message, not only its kind.
  Raising stays reserved for our own faults (an unservable bundle, a contract violation, a
  partition before the refit time).
- **Design principle 2 (complexity belongs offline).** The serving path loses its copied helpers
  and gains no step.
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
record the baseline, with today's two bundle-path variables) and after each PR. After PR c, the
run uses `BUNDLES_PATH` pointing at a directory holding `primary_substation` and `solar_farm`
symlinks to the same bundles, with the two old variables removed from the `.env` (question 4).
`Path.glob` follows the symlinks to `fixtures/<kind>/origin=*`. A run that reports only skips
counts as not run.

New tests, each failing on `main` today:

- `packages/forecaster_common/tests/test_bundle.py`: `read_bundle_header` raises `ValueError` on a
  wrong format version, two components, and a wrong kind, raises `KeyError` on a missing key, and
  returns the four release fields. Fails on `main`: the module does not exist.
- `tests/test_forecasters.py` also imports `nged_substation_forecast.forecasters` in a fresh
  interpreter and asserts `dagster` is not in `sys.modules`. Fails if the registry ever imports
  `_sentry.py`, which would break `verify_bundle.py` in the image.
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
- `tests/test_image_tag.py`: the tag for one bundles directory with releases 3 and 7 is
  `<commit>-d3-s7`; a missing subdirectory and an extra subdirectory each exit 2. The tag value
  already holds on `main`; the new signature and the two directory checks fail on `main`.
- `tests/test_verify_bundle.py`: `main` runs every registry entry's `load_bundle` and
  `require_servable` hook. The existing `test_a_bundle_at_the_other_assets_path_fails` already
  covers a bundle in the wrong directory and is kept.
- `packages/substation_demand_forecaster/tests/test_degradation.py` and the solar equivalent: each
  degradation function returns the exact message today's asset sends (copied from today's code
  into the test before the move) for a constructed input, and `None` when nothing is degraded.
  Fails on `main`: the functions do not exist.
- `tests/test_live_forecast_assets.py`, with a stub forecaster satisfying the protocol: a check
  whose `check()` raises is caught by `guarded` and the forecast is still written; a `forecast`
  that raises after `prepare` still leaves the input checks' Sentry events sent. Fails on `main`:
  no generic asset.
- `tests/test_forecasters.py` also assigns each loaded synthetic bundle to a variable typed
  `ServedForecaster`, so `ty` checks that both bundle classes satisfy the protocol.
- The degradation messages: the existing asset tests in `tests/test_live_primary_substation_forecasts.py`
  and `tests/test_solar_forecast_assets.py` assert the report kinds and message text, so they pin
  the moved reports. Where a message is not asserted today, add an assertion before moving the
  report, so the move is checked.

Changed tests: every test that imports `Bundle`, `SolarBundle`, the two kind constants,
`write_solar_bundle`, or the two bundle-path settings (about 12 modules), including
`packages/contracts/tests/test_settings.py:90-93` and the bundle environment variables set in
`tests/test_solar_forecast_assets.py:75` and `tests/test_live_primary_substation_forecasts.py:168`.
About 15 to 20% of the two asset test modules' 1,550 lines change: they patch attributes of the
deleted modules (`module.report_asset_degradation`, `module.forecast`, `module.contract_rows`,
`module._report_degradation`, `module._read_native_nwp`, `module._read_cleaned_power`,
`module.ASSET_NAME`, `module.choose_weather_run`), and `monkeypatch.setattr` raises on a missing
attribute. The patches move to the new homes; patching a package function works because `prepare`
and `forecast` look their helpers up in module globals at call time. The golden tests call
`_read_native_nwp`, `choose_weather_run`, and `contract_rows` from the asset module today and move
to the package and `_live_forecast.py` equivalents. The two asset test modules (1,148 and 402 lines)
keep testing the assets by name through the generic factory; the functions they import from the
deleted asset modules (`contract_rows`, `choose_weather_run`, `primaries_without_readings`, and
others) are imported from their new homes. The two loader test suites lose the cases the shared
module's tests now cover. Golden-test scaffolding moves into `tests/_golden.py`.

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
- `scripts/README.md`, which documents the deploy scripts' arguments.
- The golden-test module docstrings and `skipif` reasons, which name the two bundle-path variables.
- The `_sentry.py` docstring that names the slug constants.
- The `port-research-model` skill (PR 1773) is rewritten afterwards, in its own PR, around this
  design.

### Verification commands

The green-before-push set from `implement-issue`, plus:

```bash BUNDLES_PATH=<dir of symlinks> uv run pytest
tests/test_substation_demand_forecaster_golden.py \ tests/test_solar_forecaster_golden.py   # must
report passes, not skips scripts/deploy/build_and_verify_image.sh <bundles-dir>   # with the
deployed releases uv run dagster definitions validate -m nged_substation_forecast.definitions   #
every job, schedule and sensor loads uv run mkdocs build --strict   # and read the changed pages'
rendered HTML ```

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
   change to a contract package, though not to a Patito schema. `Settings` sets `extra="forbid"`
   and reads `.env`, so once PR c merges, a `.env` that still holds `PRIMARY_SUBSTATION_BUNDLE_PATH`
   or `SOLAR_BUNDLE_PATH` makes every `Settings()` call raise. The workstation's `.env` holds both
   today. PR c's description and the operations guide therefore tell every operator to replace the
   two lines with `BUNDLES_PATH` when pulling PR c; the AWS task definition sets the paths through
   the image's environment, which the `Dockerfile` change covers. Recommendation: make the change
   and keep `extra="forbid"`, because the loud failure is what stops a stale path being used.
   Alternative: keep the two old fields, ignored, for one release.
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
8. **The wind plan changes.** The wind port will add one registry entry and one package with
   `KIND`, `load_bundle`, and a `WindFarmBundle` that satisfies `ServedForecaster`, and no asset
   module, and will not touch the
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
