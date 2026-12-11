# Plan: serve the solar forecast for the six metered solar farms (issue 1755)

**The problem.** The live service forecasts only the 16 Primaries. NGED also needs a 14-day
probabilistic forecast for the six metered solar farms, `time_series_id` 21, 22, 23, 29, 30, and 31.
Research has a solar neural network (network PLP, retrained on production's own half-hourly ECMWF
ensemble (ENS) inputs as arm PM of research experiment 745), and research experiment 785 exports a
monthly bundle of it. Production has no code that builds the network's 18 inputs, runs the network,
or writes its forecast.

**The solution.** A new package, `solar_forecaster`, loads the solar bundle, builds the 18 inputs
from the `nwp` table with the shared `forecaster_common` code of PR 1754, runs each seed's network,
reads the 13 delivery quantiles off each Gaussian mixture, and applies the night rule and the
quantile cap. A new daily asset, `live_solar_forecasts`, runs the package at 12:00 UTC and writes
671 half-hourly rows per farm to `power_forecasts`. Where no ENS run covers a half-hour, the asset
writes the bundle's climatology quantiles instead and reports the degradation. The asset reads no
power data, because the solar network has no power input. Golden tests compare every stage with the
bundle's fixtures.

This plan sits on top of PR 1754's branch (`shared-forecaster-package-1753`), whose plan file
`plans/shared-forecaster-package-1753.md` is deleted before PR 1754 merges. This PR is retargeted at
`main` once PR 1754 merges.

## Verdict, size, and departures

**Verdict: worth implementing, as the maintainer agreed on 2026-12-11.** Issue 1733 was split into
three pieces: the shared-package refactor (issue 1753, PR 1754), the solar bundle layout (agreed with
research experiment 785 on 2026-12-11, restated below), and this serving code. The decisions that
bind it are in the comments on issue 1733: the solar decisions (issuecomment-7628334714) and the
quantile cap of 1.025 (issuecomment-7630162104).

**Size: complex.** The five triggers:

- **What gets stored:** yes. New rows in `power_forecasts`, under a new `experiment_name`, and a new
  bundle in the image.
- **The production serving path:** yes. A new live asset, schedule, sensor, and Sentry cron
  monitor, plus a second bundle in the image build.
- **A degradation rule:** yes. A new forecaster's degradation ladder, including a climatology
  fallback that demand does not have.
- **More than one defensible design:** yes. For example, whether the `defs/` helpers are shared or
  copied, and whether the fallback replaces a row or a whole forecast.
- **Callers that cannot be named without searching:** no for the new package. Yes for the `defs/`
  helpers this plan moves into a shared module.

**Reviews:** both plan reviews (simplicity with Sonnet, then correctness with Opus), and all three
diff reviews in `implement-issue`.

**Departures from issue 1733's TODO list:**

- **Golden fixtures carry the 13 levels.** They come from the bundle's own fixtures, read off the
  mixture, not from experiment 666's 11 stored levels.
- **The per-refit scale lives in the bundle's `farms.json`.** It is not computed in production.
- **Wind is out of scope.** It waits for research experiment 784.
- **`forecast_type` is ignored.** The agreed layout's `manifest.json` field `forecast_type`
  duplicates the component `kind`, which both loaders already check. Production reads `kind` only,
  and the field stays in the bundle unused.

## Solution

### The bundle, as agreed with research

The agreed layout is restated here so this plan stands alone. It follows the demand bundle's format
2, with one component, `solar_plp`.

- **`manifest.json`:**
    - format version `"2"`;
    - the component `kind`, `"solar_plp"`, the value production checks;
    - `model_release`, which starts at 0 and forms a sequence separate from demand's;
    - `refit_month`, `refit_time_utc`, and `training_cutoff_utc`;
    - `research_git`, and the pinned production commit;
    - `library_versions`: torch 2.15.0, pvlib, numpy, scipy, polars, Python, and the `uv.lock`
      hash;
    - the seeds, 100 to 119;
    - the fixture origins, the export checks, and the SHA-256 hash of every file.
- **`config.json`:**
    - the origins and the lead rule;
    - the ENS variables;
    - the physics-lite and Faiman constants (U0 25, U1 6.84, gamma −0.004, 1000 W/m², clip 0 to 1);
    - the Magnus constants (17.625, 243.04);
    - the daylight rule and its SPA constants;
    - the mixture read-out constants (3 components, log standard-deviation clamp of −6 to 1,
      40 bisection steps over −2 to +2 around `pl_mean`, the 13 levels);
    - `quantile_cap` 1.025, in `config.json` under `components.solar_plp`, as agreed with
      experiment 785. The issue 1733 decision comment says "the bundle manifest"; the agreed layout
      puts the cap in `config.json`, and production reads it there;
    - the input standard-deviation floor, 1e-6.
- **`farms.json`:** for each farm:
    - `time_series_id`, an anonymous label, and the unit;
    - latitude and longitude as stored (float32 values cast to float64);
    - `h3_cell`, the nearest store cell;
    - `capacity_scale_mw`;
    - `effective_capacity_mw`.
- **`components/solar_plp/`:**
    - `columns.json`, the 18 columns in order;
    - `standardisers.json`;
    - `weights/seed<N>.npz`;
    - `climatology/<time_series_id>.parquet`: one file per farm, with month, half-hour of day, `n`,
      and the columns `p1` to `p99` in MW.
- **`fixtures/solar_plp/origin=<date>/`:**
    - `ens_native`, `ens_halfhourly`, `input_matrix`, `outputs_native`, and `outputs_contract`;
    - at least four origins, one of them forecast from the previous day's run, so that the
      fixtures reach the climatology fallback.

### Walk through

#### The happy path

1. **The schedule triggers the asset.** `live_solar_forecasts_schedule` fires at 12:00 UTC and
   requests today's partition of `live_solar_forecasts`. The partitions are `ecmwf_ens_partitions`,
   one per day. `partition_nwp_init_time` turns the partition key into the day's 00Z run.
2. **The asset loads and checks the bundle.** `solar_forecaster.bundle.load_bundle` reads
   `Settings().solar_bundle_path`. It checks four facts:
    - the format version is `"2"`;
    - the component `kind` is `"solar_plp"`;
    - the 13 quantile levels equal `DELIVERY_QUANTILES`;
    - each seed has one weights file;
    - each farm's climatology table holds all 576 (month, half-hour) rows with finite values.

    The climatology keys follow research's builder: `month` is the month of the half-hour's UTC end
    label, and `half_hour` is 0 for the period ending 00:30 UTC through 47 for the period ending
    00:00 UTC. Research reports all 576 cells present for every farm, with at least 26 readings
    each. A gap is therefore a malformed bundle: it is rejected at load, which the image build's
    `verify_bundle.py` runs, so the gap fails the build rather than a forecast months later.

    A wrong value raises `ValueError`, which is our deployment fault. The shared refit-time guard
    then refuses a partition whose 12:00 UTC origin is before `refit_time_utc`, with a Dagster
    `Failure`, before anything is read.
3. **The asset reads the ENS rows.** `_read_native_nwp` reads the `nwp` table: the six farms'
   `h3_cell`s, runs from 13 days before the day's run up to the day's run, and the eight ENS
   columns. The read is retried on a passing storage fault.
    - A run 13 days old still covers the first day of the forecast. A run 14 days old covers no
      forecast half-hour within the trained lead of 347.5 hours, so it is never read.
    - The day's run is normally the freshest usable run, where a usable run has rows after its
      09:00 UTC native origin in the farms' cells.
4. **`solar_forecaster.inputs.build_inputs` builds the input matrix from the freshest usable
   run.** It takes the native rows, the bundle, and that run's `init_time`, and works in this
   order:
    1. `forecaster_common.ens_summary.upsample_members` interpolates each member to half-hours at
       each farm's coordinates, through production's `_upsample_nwp_to_half_hourly`.
    2. Per member, the code derives the 10 m wind speed as `hypot(u, v)`, the Faiman cell
       temperature, and the physics-lite power. The order matters: research found that averaging
       before deriving moves wind speed by up to 4.2 m/s.
    3. `forecaster_common.ens_summary.summarise_members` takes the mean and population standard
       deviation of shortwave, temperature, wind speed, physics-lite power, and cell temperature.
       It takes the means of longwave, precipitation, surface pressure, and dew point.
    4. The code derives relative humidity by the Magnus formula, from the ensemble-mean
       temperature and dew point.
    5. `forecaster_common.sun_position.solar_position`, evaluated at each half-hour's end label
       minus 15 minutes, gives `elevation_deg`, `azimuth_sin`, `azimuth_cos`, and the daylight flag
       (apparent zenith below 90 degrees).
    6. `lead_hours` is the end label minus the weather run's `init_time`.
    7. The 18 columns are assembled in `columns.json` order and standardised in float64 with the
       bundle's standardisers.

    The rows come from a grid built independently of the ENS rows: every farm times every
    half-hour end label in the forecast window (12:30 UTC on the day to 11:30 UTC 14 days later,
    671 per farm). The sun position and daylight flag are computed on that grid. The summary is
    left-joined onto it, so a stale run, a truncated run, or no run at all still gives all 4,026
    rows. `summarise_members` is called with `origin_offset` of 12 hours and `horizon` of 347.5
    hours from the weather run, the window research trained on. The weather run's half-hours
    outside that window stay null, so they are uncovered.

    The result, `InputMatrix`, holds the keys (`time_series_id`, `valid_time`), the raw and
    standardised arrays, the daylight flag, the lead, and a `covered` flag. `covered` is true where
    the lead is at most 347.5 hours and every input is finite. The physics-lite power and cell
    temperature are derived in Float64, cast before deriving, as research does.
5. **`solar_forecaster.forecast.network_quantiles` runs the network on the covered daylight rows
   only.** For each seed:
    1. A float32 forward pass runs through two `Linear(64)` and GELU layers, then `Linear(9)`.
    2. `forecaster_common.mixture_quantiles.mixture_quantiles` reads the 13 levels off the mixture
       with the bundle's constants. Each residual quantile is added to the row's raw `pl_mean`,
       because the mixture is centred on the mean physics-lite power.
    3. The quantiles are clamped to 0 to `quantile_cap` and sorted.

    The seeds' quantiles are then averaged level by level and sorted again. The function returns
    fractions of each farm's capacity scale.
6. **`solar_forecaster.forecast.assemble` puts every half-hour into one quantile frame.**
    - **Covered daylight rows** take the network's quantiles times `capacity_scale_mw`.
    - **Uncovered daylight rows** take the climatology row for that farm, month, and half-hour of
      day. The climatology values are clipped at 0 and sorted.
    - **Night rows** take zero at every level, whatever their coverage. Night is decided by the sun
      position alone, so a missing ENS run cannot make night rows non-zero.
7. **The asset writes the forecast.** `contract_rows` keeps the valid times strictly after the
   12:00 UTC origin and before 14 days after it: 671 rows per farm, 4,026 rows in all. Each row
   carries:
    - `experiment_name="solar_plp_forecaster"`, `power_fcst_model_name=solar_forecaster.MODEL_NAME`
      (`"solar_forecaster"`), and `power_fcst_model_version=model_release`;
    - `fold_id="live"`;
    - `nwp_init_time` set to the weather run, or null when no usable run exists.

    `write_power_forecasts` replaces that `power_fcst_init_time`'s rows under
    `(experiment_name, "live")` in one Delta commit, retried on a passing storage fault. For
    today's partition only, the asset then checks in to the Sentry cron monitor
    `live-solar-forecasts`.
8. **The run's metadata records what happened:**
    - `nwp_init_time` and `power_fcst_init_time`;
    - `n_rows` and `n_time_series`;
    - `model_release`, `research_commit`, and `refit_month`;
    - `n_climatology_rows`, the count of daylight rows filled from the climatology table;
    - `n_daylight_rows`.

#### The main branches off the happy path

- **The day's run is missing, and an older run is usable.** The run is missing when it is absent,
  or has no rows after its native origin in the farms' cells.
    - The freshest usable run up to 13 days old provides the weather. Its leads run past 347.5
      hours for the last k days of the forecast, where k is the run's age in days, so those
      daylight rows come from the climatology table.
    - The asset reports `day_run_missing`, naming the run used, its age in missed runs, and the
      count of climatology rows.
    - The sensor `rerun_live_solar_forecasts_on_the_day_run` reruns today's partition once
      `ecmwf_ens` materialises the day's run.
- **No run in the 14 runs read is usable.** Every daylight row comes from the climatology table,
  `nwp_init_time` is null, and `day_run_missing` says "no usable run". The forecast is still written
  and still checks in. This follows the rule that production degrades rather than skipping the day,
  which the maintainer confirmed on 2026-12-02.
- **A backfill.** A backfill reads runs initialised up to its own day only, so it sees the weather
  the live run saw. It sends no check-in, and does not retry a run more than 36 hours old. This
  behaviour is the same as demand's, through the shared helpers.
- **The bundle is stale.** The rule is demand's: the day's run falls 2 or more months after the
  refit month, or 1 month after it and past the 7th. The asset forecasts with the old bundle and
  reports `bundle_stale`.

#### The main error-handling paths

- **The day's run is incomplete.** This covers fewer than 51 members, a missing stamp, a short run,
  a missing cell, or a non-finite value, judged with the same tests demand uses. The upsampler runs
  non-strict, and the summary uses the members present. Any daylight row left with a non-finite
  input is uncovered and takes climatology. The asset reports `day_run_incomplete`, naming each
  fault.
- **A passing storage fault in a read or the write.** The shared retry helper retries every 30
  minutes, 8 times in all, and sends one `retrying_asset` warning. Retries are the same as demand's.
- **A bug in a warning report.** Every report runs under the shared `_guarded` catch-all, so the
  forecast is still written. The bug reaches Sentry with its stack trace.
- **Raises.** The asset raises on four faults, which reach Sentry as `run_failed`:
    - a missing bundle;
    - an unknown format version, component kind, or quantile level;
    - a partition before the refit time;
    - output that fails the `PowerForecast` contract.

    All four are our own deployment faults or bugs, not misbehaviour in the outside world.

### What changes, file by file

#### New package `packages/solar_forecaster/`

- **`pyproject.toml`.** Depends on `contracts`, `forecaster_common`, `numpy`, `polars`, and `torch`
  at the version `forecaster_common` pins. That pin moves from 2.14.1 to 2.15.0 in PR 1757 (Move
  the torch pin from 2.14.1 to 2.15.0), which this PR must follow. Added to the workspace in the root `pyproject.toml`,
  with `uv.lock` updated.
- **`src/solar_forecaster/__init__.py`.** `MODEL_NAME = "solar_forecaster"`.
- **`src/solar_forecaster/bundle.py`:**
    - `SolarBundle`, a frozen dataclass, holding:
        - `model_release`, `research_commit`, `refit_month`, and `refit_time_utc`;
        - `farms`, a Polars frame with `farm_index`, `time_series_id`, `h3_index`, `latitude`,
          `longitude`, `capacity_scale_mw`, and `unit`;
        - `column_names`;
        - `standardiser_mean` and `standardiser_std`, as float64 arrays;
        - `config`, the `components.solar_plp` section of `config.json` as a plain dict, from
          which the read-out constants are passed to `mixture_quantiles` as keyword arguments and
          the physics constants to the input functions;
        - `quantile_cap` and `trained_lead_hours`;
        - `seeds`, and `weights`, as tensors loaded from `.npz` files;
        - `climatology`, one Polars frame over all farms.
    - `load_bundle(path)` performs the four checks in walk-through step 2.
    - `months_past_refit` and `bundle_is_stale` take the refit month. They are shared with demand
      through the new `defs/_live_forecast.py` below, so the bundle class only has to expose
      `refit_month` and `refit_time_utc`.
- **`src/solar_forecaster/inputs.py`:**
    - `SOURCE_COLUMNS` and `WIND_COMPONENTS`;
    - `physics_lite(...)` and `faiman_cell_temperature(...)`, plain numpy or Polars expressions;
    - `relative_humidity(...)`;
    - `InputMatrix`;
    - `build_inputs(native, bundle, weather_init_time, nwp_init_time) -> InputMatrix`.
- **`src/solar_forecaster/forecast.py`:**
    - `forward(weights, x)`;
    - `network_quantiles(bundle, matrix) -> np.ndarray`, returning fractions of the scale, shape
      (rows, 13), NaN for rows not run;
    - `assemble(bundle, matrix, network_quantiles) -> pl.DataFrame`, which applies the climatology
      fallback, the night zeros, and the scaling to MW.
- **`README.md`.** What the package does, the module order, and how to run the golden tests. The
  README stays short, because the docs pages below hold the operational detail.
- **`tests/`.** Unit tests on synthetic data (see "Tests").

#### Shared live-forecast helpers: new `src/nged_substation_forecast/defs/_live_forecast.py`

These helpers move out of `defs/primary_substation_forecast_assets.py`, so the two assets share them
rather than copying them. PR 1754 deferred this move until the solar asset existed, so that the
helpers' arguments would come from a real second caller. Each helper gets `asset_name` (and, where
needed, a fingerprint root) as an argument instead of reading the module constant:

- `partition_nwp_init_time`;
- `TRANSIENT_READ_ERRORS`, `TRANSIENT_WRITE_ERRORS`, and `_retry_transient_io`;
- `_guarded`;
- `months_past_refit`, `bundle_is_stale`, and `_refuse_a_forecast_before_the_refit_time`, which
  take `refit_month` and `refit_time_utc` rather than the demand `Bundle`;
- `describe_run_faults`, which takes the cells and the weather columns rather than the demand
  `Bundle`;
- `_read_native_nwp`, which takes the cells, the columns, and the oldest run.

`_report_degradation` and the `_report_*` functions stay in each asset module, because their
fingerprint and wording are per asset. Only what the solar asset calls moves.

The demand asset imports them. Its behaviour does not change: the demand golden tests and the demand
asset tests must pass unchanged.

#### New asset module `src/nged_substation_forecast/defs/solar_forecast_assets.py`

- `ASSET_NAME = "live_solar_forecasts"` and `EXPERIMENT_NAME = "solar_plp_forecaster"`.
- `FORECAST_INIT_HOUR_UTC = 12`, `FORECAST_HORIZON = 14 days`, and `OLDEST_WEATHER_RUN_DAYS = 13`.
- `contract_rows(...)`.
- The degradation reports `_report_day_run_missing`, `_report_incomplete_day_run`, and
  `_report_stale_bundle`, each called through `_guarded`.
- The asset `live_solar_forecasts`, with `deps=["ecmwf_ens"]`, `ecmwf_ens_partitions`, and
  `PRODUCTION_LAYER_TAGS`. Its docstring follows the demand asset's operator-doc form.

#### Wiring

- **`src/nged_substation_forecast/defs/schedules.py`:**
    - `live_solar_forecasts_job`, and `live_solar_forecasts_schedule` at 12:00 UTC;
    - `rerun_live_solar_forecasts_on_the_day_run`, built by turning the demand sensor's body into
      `_rerun_on_the_day_run(context, asset_name)`, which both sensors call;
    - the new sensor, which starts stopped.
- **`schedules.py`'s import of `partition_nwp_init_time`** moves to `defs/_live_forecast.py`.
- **`src/nged_substation_forecast/definitions.py`.** Registers the asset, job, schedule, and sensor.
- **`src/nged_substation_forecast/_sentry.py`:**
    - `SOLAR_FORECAST_MONITOR_SLUG = "live-solar-forecasts"` and
      `SOLAR_FORECAST_DEGRADED_FINGERPRINT`;
    - the solar asset calls the existing `send_primary_substation_forecast_checkin(settings,
      SOLAR_FORECAST_MONITOR_SLUG)`, which already takes the slug. The monitor config (a 12:00 UTC
      daily schedule) is the same for both assets, so no second config is needed. The function
      keeps its name in this PR; renaming it to `send_forecast_checkin` is optional.
- **`packages/contracts/src/contracts/settings.py`.** `solar_bundle_path`, which defaults to
  `solar_bundle` under the local artifacts folder. The existing `sentry_monitor_forecasts` flag
  covers the solar check-in too.
- **`Dockerfile`.** A second named build context, `solar_bundle`, copied without `fixtures` or
  `**/*.pt` to `/app/solar_bundle`, and `ENV SOLAR_BUNDLE_PATH=/app/solar_bundle`.
- **`scripts/deploy/build_and_verify_image.sh`.** Takes a second argument, the solar bundle
  directory, and passes it as the second build context. The script then runs `verify_bundle.py` on
  both bundles.
- **`scripts/deploy/verify_bundle.py`.** `main` loads the bundle with the loader that matches the
  component `kind`: demand's `load_bundle` for demand, `solar_forecaster.bundle.load_bundle` for
  `"solar_plp"`. `bundle_faults` is unchanged.
    - `library_faults` takes the libraries to pin as an argument, chosen by `kind`: demand keeps
      `("holidays", "pvlib")`, and solar uses `("pvlib",)`, because the solar recipe reads no
      calendar. Today `PINNED_LIBRARIES` is fixed and a library the manifest omits is a fault, so a
      solar bundle would fail the build without this change. Demand's guard that the manifest
      records both libraries stays.
- **The image tag names both bundles.** `scripts/deploy/_image_tag.sh` builds the tag as
  `<git commit>-r<model_release>-<research commit>-<refit month>` from one bundle. With two
  bundles, the tag must name both, for example `<git commit>-d<demand release>-s<solar release>`,
  so a solar refit with no code change still gets a new tag and the previous image stays in the
  Elastic Container Registry (ECR) for a rollback. `push_and_deploy_image.sh` takes both bundle
  directories, because it rebuilds the tag from them. The operations guide's "Installing a new
  monthly bundle" describes the new tag.
    - The shorter tag is unique only while every refit raises `model_release` by one, which is
      already the rule for demand and applies to solar too.
    - Callers to update: `tests/test_image_tag.py`, `tests/test_verify_bundle.py` (for the new
      `library_faults` argument), `scripts/README.md`, the tag description in
      `docs/live_service/aws.md`, the comments in `build_and_verify_image.sh` and
      `push_and_deploy_image.sh`, and the closing echo of `build_and_verify_image.sh` that tells
      the operator how to push.
    - `verify_bundle.main` prints the demand bundle's Primaries, so the solar branch prints its own
      summary (farms, release, refit month).

#### Golden tests: new `tests/test_solar_forecaster_golden.py`

The golden tests mirror `tests/test_substation_demand_forecaster_golden.py`. They skip unless
`Settings().solar_bundle_path` holds `fixtures/solar_plp/`. For each fixture origin they compare:

- `upsample_members`, plus the per-member derived columns, with `ens_halfhourly.parquet`, to 1e-5;
- the `raw__` and `std__` columns of `build_inputs` with `input_matrix.parquet`, to a relative
  1e-5 (the demand golden test's `_max_relative`), because `pressure_surface` is about 1e5 Pa in
  Float32;
- each seed's 9 raw outputs with `outputs_native.parquet`, to 1e-5, and its 13 quantiles before and
  after the clamp, to 2e-5 of the scale;
- the assembled MW quantiles, including the climatology rows of the stale-run origin, with
  `outputs_contract.parquet`, after dropping the 12.0-hour row, to 2e-5 of the scale.

The quantile fixtures come from research's own read-out, which uses `scipy.special.ndtr`, while
production's read-out uses `torch.erf`. Agreement within 2e-5 is therefore the test that the two
read-outs match. A tolerance as loose as the 0.017-of-capacity misplacement that experiment 777
found would hide a mismatch.

### Reuse of existing code

- **The ENS summary, the sun position, and the mixture read-out** come from `forecaster_common`
  (PR 1754) unchanged.
- **The half-hourly upsample** is `ml_core.features._nwp._upsample_nwp_to_half_hourly`, called
  through `upsample_members`, as research's PM recipe calls the function.
- **The degradation, retry, refit-guard, and stale-bundle helpers** move into
  `defs/_live_forecast.py` (above) rather than being copied.
- **The bundle checks in the image build** reuse `verify_bundle.py`'s `bundle_faults` and
  `library_faults`.
- **The manifest reading is not shared.** Demand's `_read_bundle` reads demand-only files: the
  knots, the lag configuration, and the CAMS columns. Only about 20 lines would be shared, so
  `solar_forecaster.bundle` reads its own manifest.
    - **Pro:** each loader reads its own layout and nothing more.
    - **Con:** the format-version and quantile-level checks appear twice. A third forecaster (wind)
      would be the point to move a manifest reader into `forecaster_common`.
- **The demand package's `contract_rows`** is not reused, because it multiplies by `capacity_mw`
  and clamps MVA series. The solar version is about 30 lines of the same shape.
- **The search found no existing code** for physics-lite power, Faiman cell temperature, or the
  Magnus relative humidity in `packages/` or `src/`.

### Design-philosophy check

**The asset runs in production, so every absent or stale input degrades rather than raises.**

- **A missing or incomplete ENS run** gives climatology rows for the half-hours the run cannot
  cover. The asset reports the degradation to Sentry, and records it in the run metadata as
  `n_climatology_rows` and `nwp_init_time`.
- **The rows record their weather run.** Each row's `nwp_init_time` names the run, or is null for
  an all-climatology forecast. This is the "record the degradation on the row" rule.
- **Degradation is measured in missed runs, not hours.** The `day_run_missing` report gives the
  age in missed runs.
- **Malformed inputs are rejected.** The bundle checks and the `PowerForecast` validation raise,
  because a fault there is our bug.
- **Every warning report runs under `_guarded`, so no warning path can raise.**
- **The telemetry names the fault.** The Sentry tag `degraded_asset:live_solar_forecasts`, the
  kind, and the run or bundle at fault are in each message.
- **The serving path stays "load a bundle, call predict".** The climatology table is computed in
  research's training loop and shipped in the bundle, not computed in production.

**Hypotheses.** This asset serves `H1` (the live service writes a forecast every day whatever its
inputs do) for the solar farms. The implementer checks the exact label in
`docs/design-philosophy/engineering-hypotheses.md` and cites it there.

### Tests

**Unit tests in `packages/solar_forecaster/tests/`.** Each would fail on `main` today, because the
package does not exist:

- `test_physics_lite_matches_formula`: known shortwave, temperature, and wind speed give the
  hand-computed physics-lite power and cell temperature, including the clip at 0 and 1.
- `test_relative_humidity_magnus`: dew point equal to temperature gives 100, and the clip holds at
  0 and 100.
- `test_wind_speed_derived_per_member_before_averaging`: two members with opposite wind components
  give a mean wind speed equal to the speed, not zero.
- `test_night_rows_are_zero_whatever_the_inputs`: rows with the sun below the horizon are zero at
  every level, even with finite inputs and even when uncovered.
- `test_leads_beyond_trained_take_climatology`: with a weather run 2 days old, the last 2 days'
  daylight rows equal the clipped climatology rows, and the network is not run for them.
- `test_non_finite_input_takes_climatology`: a NaN in one daylight row's input gives that row
  climatology quantiles, and leaves the other rows network quantiles.
- `test_quantiles_clamped_to_cap_and_sorted`: weights that push the mixture above `quantile_cap`
  give quantiles equal to `quantile_cap` times the scale, in non-decreasing order.
- `test_seed_mean_sorted`: two seeds whose quantiles cross give a sorted mean.
- `test_load_bundle_rejects_wrong_kind_and_levels`: a manifest with kind `"step5"`, or with 11
  levels, raises `ValueError`.

**Asset tests in `tests/` (new `tests/test_solar_forecast_assets.py`):**

- `test_contract_rows_671_per_farm`: the 12.0-hour row is dropped, the last row is 11:30 UTC 14 days
  later, `fold_id` is `"live"`, and `nwp_init_time` is null for an all-climatology forecast.
- `test_asset_writes_climatology_when_no_run_is_usable`: an empty `nwp` table gives 4,026 rows,
  zeros at night, a `day_run_missing` report, and a check-in. A small synthetic bundle in
  `tmp_path` stands in for the real one.
- `test_asset_refuses_partition_before_refit`: raises `Failure` before any read.
- `test_rerun_sensor_requests_solar_rerun`: the shared sensor body requests a rerun for the solar
  asset under the same conditions as demand's.

**The moved helpers.** The demand golden tests pass unchanged, and they are the guard that the move
to `defs/_live_forecast.py` changed no forecast. The demand asset tests cannot pass unchanged: they
monkeypatch names on the demand module that the moved helpers will read from their new module.
`tests/test_live_primary_substation_forecasts.py` patches `module.datetime`,
`module.RETRY_DELAY_SECONDS`, `module.report_asset_retry`, and `module.report_asset_degradation`.
`tests/test_sentry.py` imports `MAX_RETRIES` and `RETRY_DELAY_SECONDS` from the demand module. The
implementer retargets each patch and import at `defs/_live_forecast.py`, and checks that every
demand asset test still asserts what it asserted before.

**Tests the correctness review added, because the golden tests skip in CI:**

- `test_relative_humidity_from_ensemble_means`: two members where the humidity of the means differs
  from the mean of the humidities give the former.
- `test_physics_lite_and_cell_temperature_per_member`: two members, one above the clip at 1, give a
  `pl_mean` that differs from the physics-lite power of the mean shortwave.
- `test_daylight_at_end_label_minus_15_minutes`: at a known sunrise half-hour, the flag follows the
  midpoint, not the end label.
- `test_mixture_centred_on_raw_pl_mean`: with zeroed weights and a known last-layer bias, the
  median quantile equals the raw `pl_mean` plus the residual, below the cap.
- `test_asset_uses_freshest_usable_older_run`: with the day's run absent and a run 2 days old
  present, the rows' `nwp_init_time` is the older run, `day_run_missing` names it, only the last 2
  days' daylight rows are climatology, and every farm has 671 rows.
- `test_asset_reports_incomplete_day_run`: a day's run missing members and one stamp reports
  `day_run_incomplete` and still writes 4,026 rows.
- `test_live_solar_forecasts_schedule_matches_monitor_config`: the drift guard that
  `test_monitor_config_schedule_matches_the_schedule` gives demand.
- `test_load_bundle_rejects_climatology_gap`: a table missing one (month, half-hour) row raises
  `ValueError`.

`test_leads_beyond_trained_take_climatology` also asserts 671 rows per farm.

**Golden tests.** `tests/test_solar_forecaster_golden.py`, above. The golden tests run locally only:
CI has no bundle.

### Docs to update

- **`docs/live_service/operations.md`:**
    - a new section, "The daily solar forecast", parallel to the Primary section, with a
      degradation table holding `day_run_missing`, `day_run_incomplete`, `bundle_stale`, and the
      climatology fallback;
    - "Installing a new monthly bundle", extended to the solar bundle and the build script's
      second argument;
    - a new "Released solar bundles" table holding the release, refit month, refit time, research
      experiment, and research commit only, because farm identifiers stay out of the docs;
    - the backfill section, extended to the solar asset.
- **`docs/design-philosophy/inherent-stability.md`.** The failure-modes table describes only
  demand's fallback, where inputs after a stale run's last lead take the training mean. Add solar's
  climatology fallback.
- **`docs/live_service/sentry.md`.** The `live-solar-forecasts` cron monitor.
- **`docs/live_service/aws.md`.** Step 16 switches on the solar schedule and sensor. The deploy
  steps pass the solar bundle.
- **`CLAUDE.md`.** The packages table gains `solar_forecaster`. The Dagster assets list gains
  `live_solar_forecasts`.
- **`docs/architecture/`.** Wherever the live forecasters are described, add the solar forecaster.
  The implementer finds every such page with a search for `live_primary_substation_forecasts`.

### Verification commands

The green-before-push set from `implement-issue`, plus:

- `uv run pytest packages/solar_forecaster tests/test_solar_forecast_assets.py`;
- `SOLAR_BUNDLE_PATH=$DATA_PATH_INTERNAL/ml-experiments/00785-solar-release-refit-2026-12/bundle/2026-12-torch-2.15.0
  DATA_PATH_INTERNAL=<data> uv run pytest
  tests/test_solar_forecaster_golden.py`. The output must report passes, not skips;
- `PRIMARY_SUBSTATION_BUNDLE_PATH=<2026-12 demand bundle> DATA_PATH_INTERNAL=<data> uv run pytest
  tests/test_substation_demand_forecaster_golden.py`, to prove the helper move changed nothing;
- `scripts/deploy/build_and_verify_image.sh <demand bundle> <solar bundle>`, locally, with the image
  build and `verify_bundle.py` on both bundles;
- `uv run dg dev`, materialising one `live_solar_forecasts` partition against the local data, and
  reading the rows in `view_forecasts`. The rows must show zeros at night and smooth daytime curves
  with no step at the window edges;
- `uv run mkdocs build --strict`.

### Review findings rejected

- **Correctness review, item 6: choose the freshest run per farm and half-hour.** Not adopted for
  v1.0. The plan judges a run usable over all six farms' cells together, as demand does, so a day's
  run that is present but truncated, or missing one farm's cell, gives climatology for the rows it
  cannot cover. Yesterday's run would cover those rows with skill. Choosing per farm and half-hour
  is more code for a fault not yet seen in the ENS feed. Listed under "Risks and open questions".

- **Simplicity review, item 3: run solar in the demand job, schedule, and sensor.** Rejected because
  the rerun sensor reads one asset's `nwp_init_time`, and solar reads different H3 cells, so the
  day's run can be usable for demand and unusable for solar. A shared job would also tie the two
  forecasts' reruns and check-ins together.
- **Simplicity review, item 6: drop the unit tests for relative humidity, physics-lite power, and
  the sorted seed mean.** Rejected because the golden tests skip in CI, so these cheap tests are
  the only CI guard on the formulas.
- **Simplicity review, item 4, option: move the `defs/` helpers in a separate precursor PR.** Left to
  the implementer. The move stays in this PR unless the diff becomes hard to review.

### Risks and open questions

- **The implementation needs experiment 785's export.** Should implementation start before the
  bundle exists? Recommendation: yes. The unit and asset tests use a synthetic bundle, and only the
  golden tests and the local materialisation wait for the export.
- **Should the `defs/` helpers move in this PR?** PR 1754 deferred the move to this PR, and the move
  touches the shipped demand asset. Recommendation: move the helpers here. The demand golden and
  asset tests guard the move, and two copies would drift.
- **Should one uncovered input give a whole climatology forecast, or a climatology row?** The plan
  uses one row. Recommendation: per row, because a single bad stamp should not discard 13 good days.
- **What is the experiment name?** The plan uses `experiment_name="solar_plp_forecaster"` and
  `power_fcst_model_name="solar_forecaster"`. Issue 1750 (make each `power_forecasts` row name its
  model architecture and its refit) may change these columns in v1.1.
- **The PyTorch version.** The maintainer decided on 2026-12-11 that production moves to torch
  2.15.0 for the v1.0 release, in PR 1757. Production serves experiment 785's torch 2.15.0 bundle,
  `bundle/2026-12-torch-2.15.0/`. The torch 2.14.1 bundle beside it, `bundle/2026-12/`, is not
  served. In experiment 785, the two bundles' served medians differ by 0.17 points of capacity on
  average and by 2.4 points at most, so the image build's version check is the guard. This PR
  cannot merge before PR 1757.
- **A truncated or partial day's run gives climatology where an older run could do better.** See
  "Review findings rejected". Recommendation: accept for v1.0, and revisit if the
  `day_run_incomplete` report fires in practice.
- **Both live assets write `power_forecasts` at 12:00 UTC.** A `CommitFailedError` from two
  concurrent commits is retried, but 30 minutes later. Recommendation: accept the risk. The
  forecast still lands long before the 17:00 UTC alarm, and staggering the schedule would need a
  second monitor config.
- **Dawn and dusk calibration is poor.** This is known and accepted. NGED's concern is the daytime
  peak.
- **Shortwave input steps.** The shortwave input still steps at the edges of the 3-hour weather
  windows, by 0.5 to 1.1 points of capacity in the median. This is accepted for v1.0. Issue 1742
  brings the smoother upsampler in v1.1, with a solar retrain.
