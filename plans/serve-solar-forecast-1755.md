# Plan: serve the solar forecast for the six metered solar farms (issue 1755)

**The problem.** The live service forecasts only the 16 Primaries. NGED also needs a 14-day
probabilistic forecast for the six metered solar farms, `time_series_id` 21, 22, 23, 29, 30, and 31.
The model to serve is Solar farm neural net v1, which the maintainer chose on 2026-12-14; research
calls it C-med, from research experiment 806. Solar farm neural net v1 is one model with two stages,
and every half-hour with the sun above the horizon passes through both. The first stage,
`weather_to_power`, is arm A2 of research experiment 795: network PLP, trained on estimates of past
weather (CAMS satellite irradiance and the ERA5 reanalysis) and fed production's half-hourly ECMWF
ensemble (ENS) inputs when it forecasts. The second stage is a small calibration network (the
calibrator) that keeps `weather_to_power`'s median and rescales `weather_to_power`'s other quantiles
from the ENS spread, the lead, the sun's elevation, and the day of year. Production has no code that
builds the model's inputs, runs it, or writes its forecast.

**The solution.** A new package, `solar_forecaster`, loads the solar bundle, which holds the one
model. It builds `weather_to_power`'s 11 inputs from the `nwp` table with the shared
`forecaster_common` code of PR 1754, runs each `weather_to_power` seed, reads the 13 delivery
quantiles off each Gaussian mixture, and averages the seeds. On every row with the sun above the
horizon, it then runs each calibrator seed on `weather_to_power`'s quantiles and the ENS spread, and
averages those seeds. The 1.025 quantile cap applies at both stages. A new daily asset,
`live_solar_forecasts`, runs the package at 12:00 UTC and writes 671 half-hourly rows per farm to
`power_forecasts`. Where no ENS run covers a half-hour, the asset writes the bundle's climatology
quantiles instead and reports the degradation, and night half-hours are zero. Those two are
degradation and physical rules, not a second model (see "Degradation rules, not model switching").
The asset reads no power data, because the model has no power input. Golden tests compare every
stage with the bundle's fixtures.

This plan sits on top of PR 1754's branch (`shared-forecaster-package-1753`), whose plan file
`plans/shared-forecaster-package-1753.md` is deleted before PR 1754 merges. This PR is retargeted at
`main` once PR 1754 merges.

## Verdict, size, and departures

**Verdict: worth implementing, as the maintainer agreed on 2026-12-11.** Issue 1733 was split into
three pieces: the shared-package refactor (issue 1753, PR 1754), the solar bundle layout (restated
below), and this serving code. The decisions that bind it are in the comments on issue 1733: the
solar decisions (issuecomment-7628334714), the quantile cap of 1.025 (issuecomment-7630162104), and
the change of candidate to C-med (issuecomment-7700141671). On 2026-12-14 the maintainer also
decided that the model ships as one model trained on every sun position, with no switching between
models in production. The layout was agreed with the ML research manager on 2026-12-14;
research's answers, with code citations, are in
`$DATA_PATH_INTERNAL/ml-experiments/briefs/solar_cmed_bundle_answers_2026-12-14.md`.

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
  mixture, not from experiment 666's 11 stored levels. Experiment 806 fitted the calibrator at the
  11 levels. Research refits the calibrator at the 13 delivery levels in experiment 807, and the
  export uses that refit, so production never interpolates between levels.
- **The cap applies at both stages.** Experiment 806 clipped at 1.0 times `new_mw`. Research agreed
  to apply `quantile_cap` 1.025 times `new_mw` to each `weather_to_power` seed and to each
  calibrator seed, as experiments 783 and 785 apply the cap.
- **The per-refit scale lives in the bundle's `farms.json`.** It is not computed in production.
- **Wind is out of scope.** It waits for research experiment 784.
- **`forecast_type` is ignored.** The agreed layout's `manifest.json` field `forecast_type`
  duplicates the component `kind`, which both loaders already check. Production reads `kind` only,
  and the field stays in the bundle unused.

## Solution

### The bundle, as agreed with research

The layout is restated here so this plan stands alone. It follows the demand bundle's format 2, with
one component, the model, of kind `"solar_farm_nn_v1"`, holding its two stages in
`weather_to_power/` and `calibrator/`. Research exports it after experiment 807, which refits the
calibrator at the 13 delivery levels on every half-hour with the sun above the horizon, reports
scores by band of sun elevation, and may change the calibrator's loss or inputs.

- **`manifest.json`:**
    - format version `"2"`;
    - the component kind, `"solar_farm_nn_v1"`, the value production checks;
    - `model_release`, which starts at 0 and forms a sequence separate from demand's;
    - `refit_month` and `refit_time_utc`;
    - `training_cutoff_utc` per stage: `weather_to_power`'s last analysis-weather half-hour, and the
      calibrator's last training valid time;
    - the `weather_to_power` forecast months the calibrator trained on;
    - `research_git`, and the pinned production commit;
    - `library_versions`: torch 2.15.0, pvlib, numpy, scipy, polars, Python, and the `uv.lock`
      hash, documented as the lock the bundle was built with;
    - the seeds of each stage (`weather_to_power`: 10 seeds; calibrator: 5 seeds);
    - the fixture origins, the export checks, and the SHA-256 hash of every file.
- **`config.json`:**
    - the origins and the lead rule;
    - the ENS variables;
    - the physics-lite and Faiman constants (U0 25, U1 6.84, gamma −0.004, 1000 W/m², clip 0 to 1);
    - the Magnus constants (17.625, 243.04);
    - the daylight rule and its SPA constants;
    - under `components.solar_farm_nn_v1.weather_to_power`: the mixture read-out constants (3
      components, log standard-deviation clamp of −6 to 1, 40 bisection steps over −2 to +2 around
      `pl_mean`, the 13 levels), the input standard-deviation floor 1e-6, and `quantile_cap` 1.025;
    - under `components.solar_farm_nn_v1.calibrator`: 2 hidden layers of 32 units with SiLU,
      `scale_range_log2` 3.0, no shift output, `lead_divisor_hours` 348.0, the day-of-year divisor
      366, the 13 levels, the zero-deviation-to-1 standardiser rule, and `quantile_cap` 1.025.
- **`farms.json`:** for each farm:
    - `time_series_id`, an anonymous label, and the unit;
    - latitude and longitude as stored (float32 values cast to float64);
    - `altitude_m` and `pressure_pa`: research builds the sun position with pvlib's
      `Location(latitude, longitude).get_solarposition`, which looks up each farm's altitude and
      sets the pressure from it, and experiment 785's export records both per farm;
    - `h3_cell`, the nearest store cell;
    - `power_scale_mw`, the neural network's unit: the 99.9th percentile of the farm's cleaned power
      over the 730 days before the refit (research's `new_mw`). Both stages work in fractions of
      this scale, the cap multiplies it, and the final quantiles are fractions times this scale.
      Production's separate `effective_capacity_mw` (the 99th percentile of |power| over the whole
      history) is a different number, so the bundle does not carry it; unifying the two is issue
      1763;
- **`components/solar_farm_nn_v1/weather_to_power/`:**
    - `columns.json`, the 11 columns in order: `ghi_mean`, `temp_mean`, `wind_mean`,
      `relative_humidity`, `precipitation`, `pressure_surface`, `pl_mean`, `cell_mean`,
      `elevation_deg`, `azimuth_sin`, and `azimuth_cos`;
    - `standardisers.json`, fitted on the analysis weather that `weather_to_power` trained on;
    - `weights/seed<N>.npz`.
- **`components/solar_farm_nn_v1/calibrator/`:**
    - `columns.json`, the 21 columns in order: `q50_frac`, the 12 offsets `off_q01` to `off_q99`
      (the 13 levels without the median), `ghi_sd`, `temp_sd`, `wind_sd`, `pl_sd`, `lead_scaled`,
      `elevation_deg`, `doy_sin`, and `doy_cos`. Experiment 807 may drop or add columns; production
      reads the list from the file;
    - `standardisers.json`;
    - `weights/seed<N>.npz`.
- **`components/solar_farm_nn_v1/climatology/<time_series_id>.parquet`:** one file per farm, with
  month, half-hour of day, `n`, and the columns `p1` to `p99` in MW, as in experiment 785.
- **`fixtures/origin=<date>/`:**
    - `ens_native`, `ens_halfhourly`, `weather_to_power_inputs`, `weather_to_power_outputs_native`
      (each seed's raw outputs and 13 quantiles before and after the clamp, and the seed mean),
      `calibrator_inputs`, `calibrator_outputs` (each seed's raw outputs and quantiles, and the seed
      mean), and `outputs_contract`;
    - experiment 785's four origins: the brightest summer run, the dullest winter run, the run when
      the clocks went back, and a run used one day late, which reaches the climatology fallback;
    - `reference_check.py`, which reproduces every stage from the bundle files.

### Walk through

#### The happy path

1. **The schedule triggers the asset.** `live_solar_forecasts_schedule` fires at 12:00 UTC and
   requests today's partition of `live_solar_forecasts`. The partitions are `ecmwf_ens_partitions`,
   one per day. `partition_nwp_init_time` turns the partition key into the day's 00Z run.
2. **The asset loads and checks the bundle.** `solar_forecaster.bundle.load_bundle` reads
   `Settings().solar_bundle_path`. It checks these facts:
    - the format version is `"2"`;
    - the component kind is `"solar_farm_nn_v1"`, with both stages present;
    - both stages' 13 quantile levels equal `DELIVERY_QUANTILES`;
    - each seed of each stage has one weights file, whose first layer matches the stage's column
      count; `weather_to_power`'s head has 9 outputs (3 mixture components times weight, mean, and
      standard deviation) and the calibrator's has 12 (the 13 levels without the median);
    - the calibrator has no shift output;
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
   `h3_cell`s, runs from 13 days before the day's run up to the day's run, and the seven ENS columns
   `weather_to_power` needs: shortwave, temperature, dew point, the two 10 m wind components,
   precipitation, and surface pressure. The read is retried on a passing storage fault.
    - A run 13 days old still covers the first day of the forecast. A run 14 days old covers no
      forecast half-hour within the trained lead of 347.5 hours, so it is never read.
    - The day's run is normally the freshest usable run, where a usable run has rows after its
      09:00 UTC native origin in the farms' cells.
4. **`solar_forecaster.inputs.build_inputs` builds the inputs from the freshest usable run.** It
   takes the native rows, the bundle, and that run's `init_time`, and works in this order:
    1. `forecaster_common.ens_summary.upsample_members` interpolates each member to half-hours at
       each farm's coordinates, through production's `_upsample_nwp_to_half_hourly`.
    2. Per member, in float64, the code derives the 10 m wind speed as `hypot(u, v)`, the Faiman
       cell temperature, and the physics-lite power. The order matters: research found that
       averaging before deriving moves wind speed by up to 4.2 m/s.
    3. `forecaster_common.ens_summary.summarise_members` takes the mean and the population standard
       deviation (ddof 0, over the members present) of shortwave, temperature, wind speed, and
       physics-lite power, and the means of cell temperature, precipitation, surface pressure, and
       dew point.
    4. The code derives relative humidity in percent by the Magnus formula, from the ensemble-mean
       temperature and dew point, clipped to 0 to 100.
    5. `forecaster_common.sun_position.solar_position`, evaluated at each half-hour's end label
       minus 15 minutes with each farm's `altitude_m` and `pressure_pa` from `farms.json`, gives
       the apparent zenith and the azimuth. `elevation_deg` is 90 minus the
       apparent zenith, `azimuth_sin` and `azimuth_cos` take the azimuth in radians, and the
       daylight flag is an apparent zenith below 90 degrees.
    6. `lead_hours` is the end label minus the weather run's 00 UTC `init_time`, in hours.
    7. `doy_sin` and `doy_cos` are the sine and cosine of the UTC end label's ordinal day times
       2π / 366.

    The units need no conversion. The `nwp` table already holds temperature in degrees C, wind in
    m/s, pressure in Pa, radiation in W m⁻², and precipitation in kg m⁻² s⁻¹, the units
    `weather_to_power` trained in.

    The rows come from a grid built independently of the ENS rows: every farm times every
    half-hour end label in the forecast window (12:30 UTC on the day to 11:30 UTC 14 days later,
    671 per farm). The sun position, daylight flag, and day of year are computed on that grid. The
    summary is left-joined onto it, so a stale run, a truncated run, or no run at all still gives
    all 4,026 rows. `summarise_members` keeps valid times in (origin, origin + `horizon`], so it
    is called with `origin_offset` of 12 hours and `horizon` of 335.5 hours: leads above 12 and up
    to 347.5 hours from the weather run, the window research trained on. The weather run's
    half-hours outside that window stay null, so they are uncovered. `covered` also tests the lead
    directly, so a wrong `horizon` cannot feed `weather_to_power` an untrained lead.

    The result, `InputMatrix`, holds the keys (`time_series_id`, `valid_time`), `weather_to_power`'s
    11 raw and standardised columns (in `components/solar_farm_nn_v1/weather_to_power/columns.json`
    order; `summarise_members` returns Float32 values, which are standardised in float64), the four
    spread columns, the lead, the day-of-year columns, the elevation, the daylight flag, and a
    `covered` flag. `covered` is true where the lead is at most 347.5 hours and every
    `weather_to_power` input and spread column is finite, computed as `is_finite().fill_null(False)`
    so a null input makes the row uncovered rather than null.
5. **`solar_forecaster.forecast.weather_to_power_quantiles` runs `weather_to_power` on the covered
   daylight rows only.** For each of the 10 seeds:
    1. A float32 forward pass runs through two `Linear(64)` and GELU layers, then `Linear(9)`.
    2. `forecaster_common.mixture_quantiles.mixture_quantiles` reads the 13 levels off the mixture
       with the bundle's constants. Each residual quantile is added to the row's raw `pl_mean`
       (passed through float32, as research does), because the mixture is centred on the mean
       physics-lite power.
    3. The quantiles are clamped to 0 to `quantile_cap` and sorted.

    The seeds' quantiles are then averaged level by level and sorted again. The function returns
    fractions of each farm's `power_scale_mw`, shape (rows, 13).
6. **`solar_forecaster.forecast.calibrate` runs the calibrator on every covered daylight row.**
   Experiment 807 trains and scores the calibrator on every half-hour with the sun above the
   horizon, so the second stage runs wherever the first does.
    1. `calibrator_inputs` builds the 21 columns in
       `components/solar_farm_nn_v1/calibrator/columns.json` order. `q50_frac` is
       `weather_to_power`'s mean median, and each `off_qXX` is `weather_to_power`'s mean quantile
       minus that median. The four spread columns, `lead_scaled` (`lead_hours` / 348),
       `elevation_deg`, `doy_sin`, and `doy_cos` follow. The columns are standardised in float64
       with the calibrator's standardisers, then cast to float32.
    2. For each of the 5 seeds, a forward pass through two `Linear(32)` and SiLU layers, then
       `Linear(12)`, gives z, cast to float64. Each non-median level q becomes q50 + 2^(3 tanh z) (q
       − q50), and the median stays `weather_to_power`'s. The quantiles are sorted, then clamped to
       0 to `quantile_cap`.
    3. The seeds' quantiles are averaged level by level and sorted again.

    Every scale factor is positive and `weather_to_power`'s mean quantiles are sorted, so no level
    crosses the median, and each calibrator seed's median equals `weather_to_power`'s mean median
    exactly. After the 5-seed mean the two agree to within floating-point rounding.
7. **`solar_forecaster.forecast.assemble` puts every half-hour into one quantile frame.**
    - **Covered daylight rows** take the model's quantiles (the calibrator's output) times
      `power_scale_mw`.
    - **Uncovered daylight rows** take the climatology row for that farm, month, and half-hour of
      day. The climatology values are clipped at 0 and sorted.
    - **Night rows** take zero at every level, whatever their coverage. Night is decided by the sun
      position alone, so a missing ENS run cannot make night rows non-zero.

    **Degradation rules, not model switching.** The model is the one path that turns weather into a
    forecast, and every half-hour with the sun above the horizon and a covering weather run goes
    through both of its stages. The two other rules in `assemble` produce a forecast where the model
    has nothing to say. The night zeros state a physical fact: a solar farm generates nothing with
    the sun below the horizon. The climatology fallback is the inherent-stability rule that
    production degrades rather than writing nothing, used only for half-hours no weather run within
    the trained lead covers; every such row is counted, reported to Sentry, and recorded through
    `nwp_init_time`. Neither rule chooses between models on the forecast's inputs.
8. **The asset writes the forecast.** `contract_rows` keeps the valid times strictly after the
   12:00 UTC origin and before 14 days after it: 671 rows per farm, 4,026 rows in all. Each row
   carries:
    - `experiment_name="solar_farm_forecaster"`, `power_fcst_model_name=solar_forecaster.MODEL_NAME`
      (`"solar_forecaster"`), and `power_fcst_model_version=model_release`;
    - `fold_id="live"`;
    - `nwp_init_time` set to the weather run, or null when no usable run exists.

    `write_power_forecasts` replaces that `power_fcst_init_time`'s rows under
    `(experiment_name, "live")` in one Delta commit, retried on a passing storage fault. For
    today's partition only, the asset then checks in to the Sentry cron monitor
    `live-solar-forecasts`.
9. **The run's metadata records what happened:**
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
  the torch pin from 2.14.1 to 2.15.0), which this PR must follow. The workspace's `packages/*`
  glob already covers the package. It must also be added to the root project's `dependencies` and
  `[tool.uv.sources]`, as `substation_demand_forecaster` is, because the Dockerfile's `uv sync
  --frozen --no-dev --no-editable` installs only the root project's dependencies; `uv.lock` is
  updated.
- **`src/solar_forecaster/__init__.py`.** `MODEL_NAME = "solar_forecaster"`.
- **`src/solar_forecaster/bundle.py`:**
    - `SolarBundle`, a frozen dataclass, holding:
        - `model_release`, `research_commit`, `refit_month`, and `refit_time_utc`;
        - `farms`, a Polars frame with `farm_index`, `time_series_id`, `h3_index`, `latitude`,
          `longitude`, `altitude_m`, `pressure_pa`, `power_scale_mw`, and `unit`;
        - `weather_to_power` and `calibrator`, one `Stage` each: a small frozen dataclass holding
          the column names, the standardiser mean and standard deviation as float64 arrays, the
          seeds, and the weights as tensors loaded from `.npz` files;
        - `config`, the `config.json` sections as plain dicts, from which `weather_to_power`'s
          read-out constants are passed to `mixture_quantiles` as keyword arguments, the physics
          constants to the input functions, and the calibrator constants to `calibrate`;
        - `quantile_cap` (both stages' caps must be equal, checked at load),
          and `trained_lead_hours` (347.5, from the lead rule in `config.json`);
        - `climatology`, one Polars frame over all farms.
    - `load_bundle(path)` performs the checks in walk-through step 2.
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
    - `weather_to_power_forward(weights, x)` and `calibrator_forward(weights, x)`, each about ten
      lines of `torch.nn.functional` calls on the loaded tensors;
    - `weather_to_power_quantiles(bundle, matrix) -> np.ndarray`, returning fractions of the scale,
      shape (rows, 13), NaN for rows not run;
    - `calibrator_inputs(bundle, matrix, weather_to_power) -> np.ndarray` and `calibrate(bundle,
      matrix, weather_to_power) -> np.ndarray`, which returns the calibrated quantiles for the
      covered daylight rows, NaN elsewhere;
    - `assemble(bundle, matrix, quantiles) -> pl.DataFrame`, which applies the climatology fallback,
      the night zeros, and the scaling to MW.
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

- `ASSET_NAME = "live_solar_forecasts"` and `EXPERIMENT_NAME = "solar_farm_forecaster"`.
- `FORECAST_INIT_HOUR_UTC = 12`, `FORECAST_HORIZON = 14 days`, and `OLDEST_WEATHER_RUN_DAYS = 13`.
- `contract_rows(...)`.
- The degradation reports `_report_day_run_missing`, `_report_incomplete_day_run`,
  `_report_stale_bundle`, and `_report_climatology_rows`, each called through `_guarded`.
  `_report_incomplete_day_run` judges the run actually used (`weather_init_time`), not only the
  day's run. `_report_climatology_rows` fires whenever the climatology rows exceed the daylight rows
  that the run's age alone explains, so rows left uncovered by a null upsampled input inside a run
  that `describe_run_faults` passes still reach Sentry.
- `_choose_weather_run(native, ...)`, which picks the freshest run with rows after its 09:00 UTC
  native origin in the farms' cells. Demand's equivalent lives in its own package
  (`summarise_runs`), which the solar package cannot import, so the solar module holds its own
  short version.
- The production job `live_solar_forecasts_job` is defined with `hooks={sentry_capture_failure}`,
  as demand's is, so the four raising faults reach Sentry as `run_failed`.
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
  component kind: demand's `load_bundle` for demand, `solar_forecaster.bundle.load_bundle` for
  `"solar_farm_nn_v1"`. `bundle_faults` is unchanged.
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
`Settings().solar_bundle_path` holds `fixtures/`. For each fixture origin they compare every stage
that `reference_check.py` reproduces:

- `upsample_members`, plus the per-member derived columns, with `ens_halfhourly.parquet`, to a
  relative 1e-5, because `pressure_surface` is about 1e5 Pa;
- `weather_to_power`'s 11 raw and standardised columns from `build_inputs` with
  `weather_to_power_inputs.parquet`, to a relative 1e-5 (the demand golden test's `_max_relative`).
  Both comparisons are kept: `_max_relative` divides by at least 1, so on raw `precipitation` (about
  1e-4 kg m⁻² s⁻¹) only the standardised comparison would catch a units error;
- each `weather_to_power` seed's 9 raw outputs with `weather_to_power_outputs_native.parquet`, to
  1e-5, its 13 quantiles before and after the clamp, and the 10-seed mean, to 2e-5 of the scale;
- the calibrator's 21 raw and standardised inputs with `calibrator_inputs.parquet`, to a relative
  1e-5;
- each calibrator seed's 12 raw outputs z and its calibrated quantiles, and the 5-seed mean, with
  `calibrator_outputs.parquet`, to 2e-5 of the scale, and the calibrated median equal to
  `weather_to_power`'s mean median within 1e-12;
- the assembled MW quantiles, including the climatology rows of the stale-run origin, the night
  zeros, with `outputs_contract.parquet`, after dropping
  the 12.0-hour row, to 2e-5 of the scale.

Research's scoring of experiment 806 read `relative_humidity`, `precipitation`, and
`pressure_surface` rounded to Float32, and production's `summarise_members` rounds every summary
column to Float32. Both roundings are about 6e-8 relative, inside the tolerances. The fixtures
still come from the export's own path, not from experiment 806's stored tables.

The quantile fixtures come from research's own read-out, which uses `scipy.special.ndtr`, while
production's read-out uses `torch.erf`. Agreement within 2e-5 is therefore the test that the two
read-outs match. A tolerance as loose as the 0.017-of-capacity misplacement that experiment 777
found would hide a mismatch.

### Reuse of existing code

- **The ENS summary and the mixture read-out** come from `forecaster_common` (PR 1754) unchanged.
- **The sun position** comes from `forecaster_common.sun_position.solar_position`, which gains
  optional `altitude_m` and `pressure_pa` keyword arguments. Today it hard-codes altitude 0 and
  1013.25 mbar, which moves a farm's elevation by up to 0.002 degrees from research's pvlib call
  and would fail the golden input comparison. The defaults keep the demand forecast byte-identical,
  which the demand golden tests check.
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
- `test_load_bundle_rejects_wrong_kind_and_levels`: a manifest with kind
  `"primary_substation_nn_v1"`, or a component with 11 levels, raises `ValueError`.
- `test_load_bundle_rejects_calibrator_shape_mismatch`: calibrator weights whose head has 10 or 13
  outputs, or whose first layer does not match the column count, raise `ValueError`.
- `test_calibrator_keeps_weather_to_power_median`: random calibrator weights leave one seed's median
  column equal to `weather_to_power`'s mean median bit for bit, the 5-seed mean's median equal to
  within 1e-12, and the quantiles non-decreasing.
- `test_calibrator_zero_head_is_identity`: a zero last layer (scale factor 1) returns
  `weather_to_power`'s mean quantiles unchanged, below the cap.
- `test_calibrator_scale_factor_formula`: a known z on one level gives q50 + 2^(3 tanh z) (q − q50)
  for that level.
- `test_calibrated_quantiles_clamped_to_cap`: a factor that pushes the upper levels above
  `quantile_cap` gives exactly `quantile_cap` there.
- `test_calibrator_runs_on_every_covered_daylight_row`: covered daylight rows at 0.5 and at 4.9
  degrees of sun elevation are calibrated like rows higher up, so no elevation threshold exists.
- `test_calibrator_inputs_order_and_definitions`: on a hand-built row, `q50_frac`, the offsets,
  `lead_scaled` (lead / 348 from the 00 UTC `init_time`), and `doy_sin`/`doy_cos` (ordinal day of
  the UTC end label times 2π / 366) take the hand-computed values, in `columns.json` order.
- `test_spread_is_population_standard_deviation`: two members give a standard deviation of half
  their difference (ddof 0), not the sample value. This pins `forecaster_common`'s existing
  behaviour as the calibrator's input definition.
- `test_solar_position_matches_pvlib_location`: with a farm's altitude and pressure,
  `solar_position` matches `pvlib.location.Location(lat, lon, altitude=...).get_solarposition` to
  1e-7 degrees, and without them it returns today's values.

**Asset tests in `tests/` (new `tests/test_solar_forecast_assets.py`):**

- `test_contract_rows_671_per_farm`: the 12.0-hour row is dropped, the last row is 11:30 UTC 14 days
  later, `fold_id` is `"live"`, and `nwp_init_time` is null for an all-climatology forecast.
- `test_asset_writes_climatology_when_no_run_is_usable`: an empty `nwp` table gives 4,026 rows,
  zeros at night, a `day_run_missing` report, and a check-in. A small synthetic bundle in
  `tmp_path` stands in for the real one.
- `test_asset_refuses_partition_before_refit`: raises `Failure` before any read.
- `test_rerun_sensor_requests_solar_rerun`: the shared sensor body requests a rerun for the solar
  asset under the same conditions as demand's.
- `test_solar_reports_carry_the_solar_asset_tag`: a degradation report, a `_guarded` failure, and a
  storage retry from the solar asset carry `degraded_asset:live_solar_forecasts`, not the demand
  tag, now that the moved helpers take `asset_name`.

**The moved helpers.** The demand golden tests pass unchanged, and they are the guard that the move
to `defs/_live_forecast.py` changed no forecast. The demand asset tests cannot pass unchanged: they
monkeypatch names on the demand module that the moved helpers will read from their new module.
`tests/test_live_primary_substation_forecasts.py` patches `module.datetime`,
`module.RETRY_DELAY_SECONDS`, `module.report_asset_retry`, and `module.report_asset_degradation`.
`tests/test_sentry.py` imports `MAX_RETRIES` and `RETRY_DELAY_SECONDS` from the demand module. The
`module.datetime` patches must also reach whichever moved helper reads `datetime.now`, while the
patch of `module._report_degradation` stays on the demand module. The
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
- `SOLAR_BUNDLE_PATH=<the Solar farm neural net v1 bundle research exports after experiment 807>
  DATA_PATH_INTERNAL=<data> uv run pytest tests/test_solar_forecaster_golden.py`. The output must
  report passes, not skips;
- `PRIMARY_SUBSTATION_BUNDLE_PATH=<2026-12 demand bundle> DATA_PATH_INTERNAL=<data> uv run pytest
  tests/test_substation_demand_forecaster_golden.py`, to prove the helper move changed nothing;
- `scripts/deploy/build_and_verify_image.sh <demand bundle> <solar bundle>`, locally, with the image
  build and `verify_bundle.py` on both bundles;
- `uv run dg dev`, materialising one `live_solar_forecasts` partition against the local data, and
  reading the rows in `view_forecasts`. The rows must show zeros at night and smooth daytime curves
  with no step at the window edges;
- `uv run mkdocs build --strict`.

### Review findings rejected

- **Final correctness review before implementation (2026-12-14).** Every finding was accepted:
    - a `_report_climatology_rows` report, so climatology rows inside an apparently healthy run are
      reported;
    - research's column and file names (`off_q01` …, `pressure_pa`, climatology under the
      component), and `load_bundle` raises `ValueError` for any `columns.json` name that
      `build_inputs` or `calibrator_inputs` cannot build, so an unknown input fails the image build
      rather than a forecast;
    - `altitude_m` and `pressure_pa` in `SolarBundle.farms`;
    - `_choose_weather_run`, and fault reports on the run used;
    - the files the plan had missed: `tests/test_asset_layer_tags.py` (the set of production
      assets), the failure-hook guard in `tests/test_sentry.py`, the job's
      `hooks={sentry_capture_failure}`, `definitions.py`'s module list, the `solar_bundle_path`
      default in the `Settings` validator, the `sentry_monitor_forecasts` description, and
      CLAUDE.md's count of production assets;
    - `test_asset_writes_climatology_when_no_run_is_usable` writes only a run older than the read
      reaches, as demand's test does, because an absent `nwp` table raises a `DeltaError`;
    - a 1e-7-degree tolerance on the pvlib comparison, and `pressure_pa` divided by 100 for
      `pvlib.spa.solar_position`, which takes millibars;
    - the median index taken from `DELIVERY_QUANTILES.index(0.5)` (6), not research's hard-coded 5;
    - the leftover `a2` test name and the realistic wrong kind in the kind test.

- **Correctness review of the revision for C-med (2026-12-14).** Every finding was accepted: the
  per-farm altitude and pressure for the sun position, the `summarise_members` horizon of 335.5
  hours, the median equality after the seed mean, the root dependency for the image, the Float32
  summary, the relative tolerance on the upsampled columns, the null-safe `covered` flag, the
  solar telemetry-tag test, and keeping `refit_time_utc` as the training cut-off.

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
- **Simplicity review, item 4, option: move the `defs/` helpers in a separate precursor PR.** Left
  to the implementer. The move stays in this PR unless the diff becomes hard to review.

### Risks and open questions

- **The implementation needs research's export of Solar farm neural net v1, which waits for
  experiment 807.** Should implementation start before the bundle exists? Recommendation: yes. The
  unit and asset tests use a synthetic bundle, and only the golden tests and the local
  materialisation wait for the export. Experiment 807 may change the calibrator's inputs (adding
  total cloud cover, or dropping the day of year); production reads the column list from
  `columns.json`, so only a new input definition would need new code. **Decided 2026-12-14: the
  maintainer accepted the recommendation.**
- **The component kind name is proposed, not yet agreed.** The plan uses `"solar_farm_nn_v1"`.
  Research's export sets the name, and the implementer copies it.
- **No bundle can be built yet, and the refit date is later than demand's.** `weather_to_power`
  trains on CAMS and ERA5 up to the refit minus one day. Research's experiment 795 page puts CAMS 1
  to 2 days late and final ERA5 about 5 days late, so a monthly refit cannot be built on the first
  of the month. The stale-bundle rule warns 1 month after the refit month and past the 7th.
  Recommendation: keep the rule, because the report only warns. Keep `refit_time_utc` as the
  training cut-off, because the refit guard refuses partitions before it and a build date there
  would refuse legitimate backfills; ask research for a separate `built_utc` field if the build date
  is wanted.
- **The calibrator never trained on a stale run's forecast served on a later day.** The plan feeds
  a stale run's own lead, which follows research's definition, but research has not scored the
  case. The case arises only on the degradation path, and the climatology fallback still covers the
  leads beyond 347.5 hours. Recommendation: accept for v1.0.
- **The calibrator must train on capped `weather_to_power` quantiles.** Experiment 806 trained the
  calibrator on `weather_to_power` quantiles capped at 1.0 times `new_mw`. Production feeds it
  `weather_to_power` quantiles capped at 1.025. The refit in experiment 807 must train on
  1.025-capped `weather_to_power` quantiles, which has been asked of research.
- **Production's sun position must match research's.** Research computes the apparent zenith with
  pvlib's `Location.get_solarposition` at its defaults, and production with
  `forecaster_common.sun_position.solar_position` and the SPA constants experiment 785 recorded.
  The golden tests' input comparison is the check. A mismatch there is fixed by aligning the
  constants, not by loosening the tolerance.
- **Should the `defs/` helpers move in this PR?** PR 1754 deferred the move to this PR, and the move
  touches the shipped demand asset. Recommendation: move the helpers here. The demand golden and
  asset tests guard the move, and two copies would drift. **Decided 2026-12-14: the maintainer
  accepted the recommendation.**
- **Should one uncovered input give a whole climatology forecast, or a climatology row?** The plan
  uses one row. Recommendation: per row, because a single bad stamp should not discard 13 good days.
- **What is the experiment name?** The plan uses `experiment_name="solar_farm_forecaster"` and
  `power_fcst_model_name="solar_forecaster"`. Issue 1750 (make each `power_forecasts` row name its
  model architecture and its refit) may change these columns in v1.1.
- **The PyTorch version.** The maintainer decided on 2026-12-11 that production moves to torch
  2.15.0 for the v1.0 release, in PR 1757. Experiment 806's calibrator fits assert torch 2.15.0, and
  the manifest records it, so the image build's version check is the guard. This PR cannot
  merge before PR 1757.
- **A truncated or partial day's run gives climatology where an older run could do better.** See
  "Review findings rejected". Recommendation: accept for v1.0, and revisit if the
  `day_run_incomplete` report fires in practice. **Decided 2026-12-14: the maintainer accepted the
  recommendation.**
- **Both live assets write `power_forecasts` at 12:00 UTC.** A `CommitFailedError` from two
  concurrent commits is retried, but 30 minutes later. Recommendation: accept the risk. The
  forecast still lands long before the 17:00 UTC alarm, and staggering the schedule would need a
  second monitor config. **Decided 2026-12-14: the maintainer accepted the recommendation.**
- **Dawn and dusk calibration is poor.** This is known and accepted. NGED's concern is the daytime
  peak.
- **Shortwave input steps.** The shortwave input still steps at the edges of the 3-hour weather
  windows, by 0.5 to 1.1 points of capacity in the median. This is accepted for v1.0. Issue 1742
  brings the smoother upsampler in v1.1, with a solar retrain.
