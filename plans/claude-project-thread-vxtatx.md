# Plan: serve the step-5 neural-network demand forecast for the 16 Primaries (#1706)

The section [Follow-up: forecast from the latest available ECMWF ENS
run](#follow-up-forecast-from-the-latest-available-ecmwf-ens-run) at the end of this file
supersedes the earlier sections wherever they describe waiting for, or retrying, the day's run.

**The problem.** After #1722 (remove the XGBoost forecaster and `live_forecasts`), the live service
forecasts no series, while research has a neural network for the 16 Primaries that beats the manual
heuristic and climatology at every lead band. The neural network is step 5 of research experiment
677 at monthly refits. Training stays in `nged-ml-research`, so production needs inference only,
from a plain directory of weights and constants that research exports. Research experiment 705
(the design and first export of the step-5 bundle) defined that directory, and research experiment
727 (the re-export of the step-5 bundle as bundle format 2) exports the bundles production serves.
The goal is a daily forecast for the Primaries in the live service before the Christmas 2026 break.

**The planned solution.** A new workspace package, `substation_demand_forecaster`, rebuilds the
neural network's 60 input columns from the `nwp` and `cleaned_power_time_series` Delta tables, runs
a forward pass re-implemented in `torch` for each of the three seeds, and reads the 13 NGED delivery
quantile levels out of each seed's Gaussian mixture. A new daily Dagster asset,
`live_primary_substation_forecasts`, runs the package at the 12:00 UTC origin on the day's 00Z ECMWF
ENS run and writes one row per Primary and half-hour to `power_forecasts`, with the 13 quantile
columns that #1708 (store `PowerForecast` as 13 quantile columns, merged by PR #1709) added to
`PowerForecast`. The bundle is copied into the image. The 6-hourly `live_forecasts` asset is gone
before this asset lands, because #1722 (remove the XGBoost forecaster and `live_forecasts`, plan in
PR #1723) removes it, so the service writes no forecast between the two merges and is deployed only
after this plan's code merges.

## Verdict, size, and departures

**Verdict: worth implementing, as the issue describes.** The maintainer chose the step-5 neural
network over the full Candidate on 2026-11-18. Experiment 677 measured a normalised mean absolute
error (MAE) of the median of 7.39 and a continuous ranked probability score (CRPS) of 4.19 points of
capacity for step 5 at monthly refits, against 7.48 and 4.26 for the Candidate. Step 5 also needs no
daily K1 run, no stored lag-free table, and no neighbour list.

**Size: complex.** The five triggers:

- **What gets stored:** fires. New rows in `power_forecasts` under a new `experiment_name`, and a
  new directory in the image.
- **The production serving path:** fires. A new live asset.
- **A degradation rule:** fires. The asset needs rules for a missing ENS run, missing members,
  missing history runs, and missing lags.
- **More than one defensible design:** fires. Whether to subclass `BaseForecaster`, and how to get
  the solar position, both have alternatives (see "Risks and open questions").
- **Callers I could not name without searching:** does not fire. `select_analysis_proxy` and
  `_upsample_nwp_to_half_hourly` are called unchanged, and every other function is new.

**Reviews: both plan reviews (simplicity, then correctness), then, on the diff, an Opus
correctness review, a mutation review, a Fable review, a `/code-review` at medium effort, two Opus
prose sweeps, a Sonnet prose review, and a final Opus correctness review.**

**The contract change has landed.** The maintainer decided on 2026-11-18 that `PowerForecast` itself
changes from one `power_fcst` per `ensemble_member` to 13 `Float32` quantile columns at the levels
agreed with NGED for the delivery tables (`DELIVERY_QUANTILES`: 0.01, 0.02, 0.05, 0.10, 0.20, 0.35,
0.50, 0.65, 0.80, 0.90, 0.95, 0.98, 0.99), keyed by (`time_series_id`, `power_fcst_init_time`,
`valid_time`). PR #1709 merged that change. The design follows the research page "Delivering
uncertainty to NGED's power-flow studies" (nged-ml-research, 2026-11-10): one quantile forecast per
series and half-hour, with no member structure.

## Solution

### Walk through

#### The happy path

1. **A schedule fires `live_primary_substation_forecasts` at 12:00 UTC each day.** The asset reuses
   `ecmwf_ens_partitions` (`defs/assets.py`), so its partition maps one-to-one to the day's ENS run.
   The partition's date gives `power_fcst_init_time` = that date at 12:00 UTC and the native origin
   = 09:00 UTC, the time the neural network was trained to treat the 00Z run as available. The 12:00
   slot is later than `ecmwf_ens_schedule` (10:30 UTC), so on a normal day the run is already on
   disk. The two schedules couple through data at rest, never through run status (design principle
   14).
2. **The asset loads the bundle** with `substation_demand_forecaster.bundle.load_bundle(path)` from
   the new `Settings.primary_substation_bundle_path`. `load_bundle` checks that the manifest's
   `bundle_format_version` equals `BUNDLE_FORMAT_VERSION: Final = "2"` (the manifest stores it as a
   string), reads each seed's weights from `components/step5/weights/seed<N>.npz` with `numpy.load`
   and converts them to `torch` tensors, and returns a frozen `Bundle` dataclass. The dataclass
   holds the config, the standardisers, the column order, the offset knots, the model release number
   from the manifest's new `model_release` field (0 until a release is cut), and the 16 Primaries
   from `primaries.json` (identifier, H3 cell, latitude, longitude, `effective_capacity_mw`,
   `capacity_mw`, embedding index). The Primaries and their capacities come from the bundle, never
   from today's `TimeSeriesMetadata` table.
3. **The asset checks that today's 00Z run is present** with the existing
   `_available_nwp_init_times`. If it is not, the asset raises `RetryRequested` every 30 minutes,
   up to 8 times, so until about 16:00 UTC. The asset's last attempt therefore starts more than an
   hour after `ecmwf_ens` normally finishes its own last retry (8 retries from 10:30 UTC, ending by
   about 14:51 UTC).
4. **The asset reads the NWP it needs in one scan** of the `nwp` Delta table, pruned to the 16 H3
   cells and to the runs with `init_time` at or after the 00Z run of the day 13 days before the
   native origin's date, up to today's 00Z run, so the scan includes the 00Z run 13 days back. The
   13 days are set by the cold-snap column of the thermal-lag group. Research keeps 12 days of
   history in front of the origin (`LOOKBACK_STEPS = 12 * 48` in experiment 437's
   `e00437_features.py`, a 10-day cold-snap cap plus a 24-hour mean window). The first day of run
   D−13 is the earliest that reaches 12 days before the origin. The scan also covers the
   expected-weather rows, which reach back 192 hours.
5. **`substation_demand_forecaster.ens_summary.summarise_runs(nwp, primaries)` builds the ENS
   summary per run.** It first joins each H3 cell to the Primaries' `time_series_id`, drops
   `h3_index`, and renames `init_time` to `nwp_init_time`, because `_upsample_nwp_to_half_hourly`
   raises on any other column. It then calls `_upsample_nwp_to_half_hourly` once on all members
   together, with `ensemble_member` as one of the keys, so that each member is interpolated on its
   own. The call passes the Primaries' coordinates as `solar_coordinates` and
   `strict_radiation_schedule=False`, so that one run with an unusual radiation lead degrades
   instead of failing the asset. It derives `wind_speed_10m = sqrt(u² + v²)` per member, and only
   then takes the member mean and the population standard deviation (`ddof=0`). On the run of
   2026-04-01, experiment 705 found that averaging the members first and interpolating once gives
   wind speeds up to 4.24 m/s away from research's stored summary. Precipitation gets `log1p` of the
   value clipped at zero, applied to both the mean and the standard deviation, as the bundle's
   `ens_summary_recipe` states. The summary is built out to 351 hours after the 00Z run, because
   research's daily minimum and maximum temperature columns cover the whole local day of the last
   valid time. Step 6 then crops the input rows to the 339-hour horizon.
6. **`substation_demand_forecaster.features.build_input_matrix(...)` builds the 60 columns** for
   each (Primary, valid half-hour) from the native origin plus 0.5 hours to plus 339 hours, in the
   order of `components/step5/columns.json`. The function takes the recipe from the component folder
   that the bundle's manifest lists, and dispatches on that name through one dictionary of recipes,
   so that the same package can later serve bulk supply points (BSPs) and grid supply points (GSPs)
   with a different recipe. Only `step5` exists today, and a bundle that names another recipe raises
   `ValueError`, because that is our own packaging bug:
    - the 14 ENS means and standard deviations of today's run;
    - the 21 calendar and sun columns, computed from the valid time. The sun columns are the
      apparent zenith cosine and the azimuth sine and cosine at the half-hour's stamp minus 15
      minutes, computed with pvlib's implementation of the solar position algorithm (SPA) on numpy
      arrays (`pvlib.spa.solar_position_numpy`), to match research's
      `pvlib.solarposition.get_solarposition`. The calendar columns are the local-hour sines and
      cosines at 24 and 12 hours in Europe/London, a one-hot day of week, the COVID flag, three
      Christmas columns, and three bank-holiday columns from the `holidays` package's England
      calendar, as research experiment 87 computes them;
    - the 2 lead columns (lead over 336 hours, and its square root);
    - the 14 thermal-lag and solar-gain ("B1") columns, built over the analysis-proxy history
      before the native origin and today's run after it, with the two previous-day CAMS columns set
      to zero (raw 0, as arm `drop` of experiment 704 does);
    - the 8 lag columns: day and week lag value, missing flag, and age code, plus the two grid
      indices. The lag times follow the rule in the bundle's config (`target − 48 × ceil((target −
      (origin − 48)) / 48)` in half-hour steps, and the same with 336). The lags read cleaned power
      from `nged_data.storage.scan_cleaned_power`, divided by `effective_capacity_mw`;
    - the knot position (months since 2019-09 plus the fraction of the month, clamped to the knot
      range).

   The analysis proxy comes from `substation_demand_forecaster.features.analysis_proxy`. It filters
   the ENS summary means to leads strictly above 9 hours and strictly below 33.5 hours, labels the
   frame `ensemble_member = NWP_ANALYSIS_MEMBER`, and calls `select_analysis_proxy` unchanged;
   experiment 705 showed that this window reproduces the research history exactly. The
   expected-weather rows come from `build_expected_rows(...)`. For each half-hour g in (native
   origin − 192 h, native origin − 24 h], the row is the ENS summary row of the freshest run whose
   native 09:00 origin is strictly before g, because the summary holds a lead-0 row at the native
   origin itself that research's table does not use: its 7 weather means (precipitation `log1p`) and
   21 date-time columns recomputed from g, with the 14 B1 slots set to 0. Standardisation follows
   the rules in `standardisers.json`: float32 arithmetic, clip at ±5, and NaN to 0 for the 37
   lag-free columns; float64 and a clip for the lag values; non-finite to 0 and no clip for the B1
   columns; float16 rounding of the expected-weather rows.
7. **`substation_demand_forecaster.neural_network.forecast(bundle, matrix, expected_rows, levels)`**
   runs each seed's forward pass in `torch` under `torch.inference_mode()` on the CPU, with
   `torch.erf` for the exact GELU and the mixture's cumulative distribution. The forward pass is the
   functional `forward` and `mlp` of `reference_check.py`, ported line by line and applying the
   stored weights by their `state_dict` names, so the port diffs against the reference and imports
   nothing from research. `forecast` reads the quantiles at `levels` (the 13 delivery levels in
   production, and whatever levels a fixture's `outputs_native.parquet` uses in the golden tests)
   from each seed's mixture by 40 bisection steps over ±40 standard deviations, sorts each seed's
   quantiles, converts them to a fraction of capacity with the per-Primary target mean and standard
   deviation, averages the three seeds level by level, and sorts within each row again, as research
   does.
8. **The asset relabels the origin to 12:00 UTC, multiplies by `capacity_mw`, and keeps the 671
   valid times strictly after 12:00 UTC, the last being 11:30 UTC 14 days later.** Research's own
   contract rows cover the half-open interval from 12:00 UTC to 12:00 UTC 14 days later, which is
   672 rows ending at 11:30 UTC, so the 12:00 UTC row is the one dropped. `PowerForecast.valid_time`
   must be strictly after `power_fcst_init_time`, so that row is dropped. The asset then clamps
   every quantile of the eight MVA Primaries at zero, as the backtest files do. It builds a
   `PowerForecast` frame with the 13 quantile columns, `power_fcst_model_name = MODEL_NAME`, which
   is the constant `"substation_demand_forecaster"` in the package, as for every `BaseForecaster`
   subclass, `experiment_name = "primary_substation_demand_forecaster"`, which names the family,
   `power_fcst_model_version` from the bundle's `model_release`, `nwp_init_time` = today's 00Z run,
   and `fold_id = "live"`.
9. **The asset writes with `write_power_forecasts`**, replacing exactly the partition
   (`experiment_name`, `"live"`) and this `power_fcst_init_time`, so a rerun never duplicates rows.
   A failed run reaches Sentry through `sentry_capture_failure`, a missing run through the
   degradation report, and the asset registers `report_asset_retry` for its retries. A dead daemon
   needs a check-in alarm, which "Risks and open questions" asks about.

#### The main branches off the happy path

- **A backfill of a past partition** reads the NWP runs initialised up to that day's 00Z run, so it
  sees the same weather the live run did. Its lags can differ, because telemetry that arrived late
  is now on disk; the runbook says so. A backfill whose 00Z run is more than 36 hours old does not
  retry, which mirrors `_is_too_old_to_retry` in `ecmwf_ens`. The asset has no `availability_mode`
  config.
- **A Primary whose day or week lag is missing** (no cleaned reading at the lag time, or a stale
  telemetry feed) gets the missing encoding the neural network was trained with: value 0, flag 1,
  and the largest age code. The neural network trained with 30% of origin days lag-masked, so this
  degrades the forecast towards the lag-free forecast rather than failing.
- **A missing daily run in the 13-day history.** The windowed proxy then has a gap of about a day,
  because consecutive runs' first-day windows only touch. The B1 columns are trailing aggregates
  that research computes over the finite values only (`trailing_mean`, `np.fmin`, and `np.fmax`
  skip NaN, and the changes use `nan_to_num`), and the B1 standardiser maps a non-finite result to
  0. Production follows the same rule: aggregate over the finite history values and map a
  non-finite aggregate to 0. The gap is not filled from another run, so production matches research
  in this case too. The asset reports the missing history run as a degradation, naming the run.
- **A lag time whose expected-weather row has no covering run** (every run whose native origin
  is strictly before g is missing): the row falls back to the next-freshest run that covers g, by
  smallest lead. If no run covers g, every column of the row is 0, which is the value research's
  float16 rounding of NaN gives. The asset reports the degradation.

#### The main error-handling paths

- **Today's 00Z run is absent at about 16:00 UTC**: the asset reports a degradation to Sentry tagged
  `degraded_asset=live_primary_substation_forecasts`, naming the run, and finishes without writing.
  It does not forecast from yesterday's run, because every lead would be 24 hours longer than the
  neural network trained on. The service then writes no forecast for that day, because no other
  forecaster is live.
- **Today's run has fewer than 51 members in a cell, misses a lead, is short, lacks an H3 cell, or
  has null radiation cells**: the Primary is still forecast, from the members and values present,
  and a NaN that remains goes through the standardiser as the training mean (NaN to 0). Because
  `nwp_run_is_complete` raises only a Dagster warning, the asset also calls
  `report_asset_degradation` once per run, naming the run and which of the five cases occurred, so
  that the silent standardiser fill reaches Sentry.
- **The bundle is missing or has an unknown format version**: `load_bundle` raises. That is our own
  deployment fault, not the outside world, so raising is right under the inherent-stability page,
  and the Sentry failure hook reports it. The SHA-256 of every file is checked once, at image build
  time, because the image cannot change after it is built.
- **The output fails `PowerForecast.validate`** (a duplicated key, a NaN quantile, a crossing):
  raises, because that is our bug.

### What changes, file by file

- **No research prerequisite.** Research experiment 727 already exports bundle format `"2"`, with
  each seed's weights as `seed<N>.npz`, a `model_release` field in `manifest.json`, and the 13
  delivery quantile levels in `config.json`. The production bundle is
  `drop/2026-10` and the test bundle is `replay/2026-04`, under the experiment 727 folder of
  `$DATA_PATH_INTERNAL/ml-experiments/`. The `.pt` files stay for research's own
  `reference_check.py`.
- **`torch` as a runtime dependency of `substation_demand_forecaster`,** in the CPU-only build. The
  maintainer chose `torch` on 2026-11-27, so that training and serving use one tensor library when
  production training arrives. The root `pyproject.toml` pins the PyTorch CPU wheel index for
  `torch` through `[tool.uv.sources]`, because the default Linux wheel pulls in the CUDA libraries
  and makes the image several gigabytes larger. The forward pass is still ported from the
  functional `mlp` and `forward` of `reference_check.py`, with no import from research, and the
  golden tests compare it against research's output.
- **Root `pyproject.toml` and `uv.lock`**: `substation_demand_forecaster` as a dependency of the
  root project with a `[tool.uv.sources]` workspace entry, because the Dockerfile's `uv sync
  --no-dev --no-editable` installs only the root project's dependencies. `holidays` and `pvlib`
  become runtime dependencies of `substation_demand_forecaster`; `pvlib` stays in the dev group too,
  for `test_radiation.py`.
- **`packages/substation_demand_forecaster/`** (new workspace member):
    - `__init__.py`: `MODEL_NAME = "substation_demand_forecaster"`.
    - `bundle.py`: `Bundle` (frozen dataclass), `load_bundle(path)`, and `BUNDLE_FORMAT_VERSION`.
    - `ens_summary.py`: `summarise_runs(nwp, primaries)`.
    - `features.py`: `analysis_proxy`, `calendar_columns`, `sun_columns`, `b1_columns`,
      `lag_columns`, `knot_position`, `build_expected_rows`, and `build_input_matrix`.
    - `neural_network.py`: the functional `mlp` and `forward` ported from `reference_check.py`,
      `mixture_quantiles`, and `forecast`.
    - `README.md`: what the package does and where bundles come from.
- **`packages/contracts/src/contracts/settings.py`**: `primary_substation_bundle_path`, defaulting
  to `<local_artifacts_path>/primary_substation_bundle`.
- **`src/nged_substation_forecast/defs/primary_substation_forecast_assets.py`** (new): the asset, on
  `ecmwf_ens_partitions`.
- **`src/nged_substation_forecast/defs/schedules.py`**: `live_primary_substation_forecasts_job` and
  its 12:00 UTC schedule.
- **`src/nged_substation_forecast/definitions.py`**: the new module in `load_assets_from_modules`,
  and the schedule in `schedules=[...]`.
- **`Dockerfile` and `scripts/deploy/build_and_verify_image.sh`**: a second named build context,
  `primary_substation_bundle`, copied to the bundle path. The script takes the bundle directory as
  its first argument, because it takes none today. The verify step runs the SHA-256 check of every
  file against `manifest.json`, prints the bundle's research commit, and prints the image size. The
  image tag carries the bundle's `model_release` and research commit beside the git SHA, so that a
  refit with no code change gets a new tag and rollback still works. The image is built for
  linux/arm64, so the step before the first build checks that a cp314 aarch64 `torch` CPU wheel
  exists on the pinned index and that `uv.lock` resolves on both architectures.
- **`packages/contracts/src/contracts/settings.py`**, `_derive_unset_paths`: the new bundle-path
  setting is registered there.

### Implementation order

1. **The `substation_demand_forecaster` package without the asset**, with the golden tests. This is
   the part where train/serve skew can hide, so it gets reviewed on its own.
2. **The asset, schedule, definitions, settings, and image changes.**
3. **Docs**: the runbook steps and the release-log row.

## Design-philosophy check

- **Production path, so it degrades.** A missing ENS run, missing members, missing history runs,
  and missing lags each degrade, and each that the asset reports reaches Sentry with a tag naming
  the asset and the run (rule 4, and "make the telemetry name the fault"). Only our own faults
  raise: a corrupt bundle and a contract violation.
- **The degradation is not recorded on the row.** `PowerForecast` has no degradation column, so the
  record is the Sentry event. The in-band signal of widening bands is not implemented here; the
  neural network was trained with lag masking, so its bands already widen when a lag is missing.
- **Principle kept: "keep the serving path close to load a model, call `predict`".** The serving
  path is "load a bundle, build features, call `forecast`".
- **Principle traded: the documented `BaseForecaster` extension point.** The plan does not subclass
  `BaseForecaster`. `AllFeatures` is keyed by `ensemble_member` and carries no pooled 51-member
  summary, and issue 1 of `nged-ml-research` plans to remove the `FeatureEngineer` slot and the
  MLflow save and load in `BaseForecaster` in January. A plain function avoids building on code
  that is about to go.
- **Principle kept: the training loop owns training.** Production holds no training code. The
  monthly refit is research's job until automatic retraining lands in 2027.

## Tests

- **Golden tests against a bundle (`tests/test_substation_demand_forecaster_golden.py`), skipped
  unless `PRIMARY_SUBSTATION_BUNDLE_PATH` names a bundle.** They run on the workstation against both
  bundles (the production `drop/2026-10` and the test `replay/2026-04`), because the fixtures hold
  NGED telemetry that is not committed. For each fixture origin they compare, column by column:
    - production's ENS summary against `ens_summary.parquet`;
    - every `std__` column of `build_input_matrix` against `input_matrix.parquet`, to 1e-5, and
      every `raw__` column to a relative tolerance of 1e-6, because Float32 surface pressure near
      100,514 Pa has a rounding step of about 0.008 that an absolute 1e-5 cannot meet. The
      bundle's `cams_columns_source` says how the two CAMS columns were filled. For the `drop`
      bundle production's zeros are compared; for the `replay` bundle, which carries real CAMS
      values, the test feeds the fixture's own CAMS columns into the matrix, so the rest of the
      matrix and the outputs are still compared;
    - the expected-weather rows against `lag_and_expected_rows.parquet`;
    - the seed-mean quantiles at the levels of the fixtures (passed as the `levels` argument)
      against `outputs_native.parquet`, to 2e-5 of capacity;
    - the contract-origin megawatts, before the MVA clamp, against `outputs_contract.parquet` on
      its 671 rows after 12:00 UTC. The fixtures are unclamped, so the comparison comes before the
      clamp.

  Each comparison would fail on `main` today because none of the functions exists, and the ENS
  comparison also fails if the member-then-average order is swapped.
- **The golden tests read production's own Delta tables, not the fixture inputs,** for the ENS and
  the power, so they test the real read path. The fixture's `ens_native.parquet` is used only to
  localise a mismatch.
- **Committed unit tests on synthetic data (CI):**
    - `summarise_runs`: two members whose u and v components point in opposite directions give a
      mean wind speed equal to their speed, not zero (fails if u and v are averaged before the
      speed is taken).
    - `b1_columns`: a synthetic cold spell whose last warm day is 11 days before the origin gives a
      cold-snap count of 10 (the cap), and 9.5 when the last warm day is 9.5 days back (fails with
      a 9-day history).
    - `b1_columns`: with one day of history missing, every B1 value is finite. An all-NaN min or
      max aggregate standardises to 0, and an all-NaN trailing mean gives a raw 0, as research's
      `nan_to_num` does.
    - `b1_columns`: in a synthetic cold spell with one history day deleted at each position of
      the 13-day history, the cold-snap count equals the count that research's function gives on the
      same frame. Nothing asserts a bound on the shift, which the measurement below reports.
    - `lag_columns`: for targets 20 and 30 hours after the native origin, the day-lag offsets are 96
      and 144 half-hours back from the target, as the formula gives; a missing reading gives value
      0, flag 1, and the largest age code.
    - `calendar_columns`: the local hour on the two clock-change days, and the bank-holiday columns
      on Good Friday 2026.
    - `sun_columns`: against a published SPA value at one timestamp and site.
    - `mixture_quantiles`: for a one-component mixture, the quantiles equal the normal quantiles to
      1e-5. A second test uses a three-component mixture, a hand-checked softmax of the mixture
      logits, and a `log_std` outside [−3, 3], so that a wrong softmax or a missing `log_std_clamp`
      fails.
    - `build_expected_rows`: with the run that should cover g missing, the row comes from the
      next-freshest covering run; with none, the row is all zeros.
    - The asset, with a stub bundle of random weights and a tiny NWP and power table: writes 16 ×
      671 rows, the first at 12:30 UTC and the last at 11:30 UTC 14 days later, every row strictly
      after the init time; a second run of the same partition leaves the row count unchanged; with
      today's run absent, it writes nothing and calls `report_asset_degradation`; MVA rows have no
      negative quantile; a backfill of a past partition whose `nwp` table holds newer runs ignores
      them; the first valid time is 12:30 UTC and the last is 11:30 UTC 14 days later; each megawatt
      value equals the fraction times `capacity_mw`; and a Primary with a missing lag keeps its grid
      index.

## Docs to update

- `docs/live_service/operations.md`: how to install a new monthly bundle, and how a backfill's lags
  can differ from the live run's.
- `docs/live_service/aws.md`: the second build context.
- `docs/architecture/production-deployment.md`: the second live asset and why it runs once a day.
- `docs/live_service/sentry.md`: the new asset's degradation tags, and the check-in monitor if the
  maintainer wants one.
- `CLAUDE.md`: the package table and the asset list.

## Measurement before the asset merges

**One run-removal measurement on the workstation, reported in the implementation PR.** For a sample
of research backtest origins, drop one history run at a time from the 13-day window (each of the
13 positions in turn), rebuild the 60 input columns, and run the forecast. Report the largest change
in each of the 14 thermal-lag columns, the largest change in the p50 quantile as a fraction of
capacity, and the largest change in the p5 to p95 interval width. The number says how much a single
missing run changes the forecast, and so whether the degradation report is enough or the asset
should also widen the bands. The measurement is not a gate: the plan changes only if the measured
change is larger than the bundle's own seed-to-seed spread.

## Verification commands

```bash
uv run ruff check . && uv run ruff format --check .
uv run ty check
uv run pytest
PRIMARY_SUBSTATION_BUNDLE_PATH=<bundle> uv run pytest tests/test_substation_demand_forecaster_golden.py  # workstation
uv run pymarkdown scan -r docs README.md CLAUDE.md packages/*/README.md
scripts/deploy/build_and_verify_image.sh   # bundle checksums and copy
```

## Risks and open questions

- **One package serves several substation types.** The package takes the series and capacities from
  the bundle, and `features.py` dispatches on the bundle's recipe. A BSP or GSP forecast therefore
  adds a bundle, a setting, and an asset per type, plus a recipe only if its inputs differ. The
  setting and the asset stay per type, and `power_fcst_model_name` is the package's name.
- **Not subclassing `BaseForecaster`.** Recommendation: a plain function, for the reason under
  "Design-philosophy check". The cost is that the bundle is copied by hand from the workstation,
  as the runbook will say.
- **Image size with `torch`.** The CPU wheel adds roughly 200 MB to the image, and the plan has
  not measured it. `scripts/deploy/build_and_verify_image.sh` should print the image size so that
  the number is on record. Recommendation: accept the cost.
- **`pvlib` in the image, or a port of SPA.** Research's sun columns come from pvlib's SPA, and
  ml_core's NOAA geometry will not match to 1e-5. Recommendation: make `pvlib` a runtime dependency
  of `substation_demand_forecaster` and call its numpy SPA functions, so no pandas object appears in
  our code. The cost is pandas arriving in the image as pvlib's own dependency.
- **The first production bundle is refitted on 2026-10-01, so its offset is held flat past
  October.** The next refit, with a 2026-12-01 cut-off, can first run on about 2026-12-06, because
  ERA5 arrives about 5 days late (experiment 705, finding 3).
- **Holiday calendar end.** Research's `HOLIDAY_YEARS` ends in 2028; production computes the
  calendar for the years it needs, so nothing breaks in 2029.
- **A dead daemon has no alarm.** #1722 (remove the XGBoost forecaster and `live_forecasts`) deleted
  `send_forecast_checkin` and the `live-forecasts` Sentry monitor, so a switched-off daemon would
  look like a missing forecast with no alert. Decided on 2026-11-27: add one Sentry cron check-in to
  the new asset, sent on success, with its own monitor slug and a daily schedule, and document the
  monitor in `docs/live_service/sentry.md`. The alternative is to accept silence until the
  maintainer notices a missing forecast.
- **The live horizon.** Research's contract rows cover 12:00 UTC to 11:30 UTC 14 days later (672
  rows), and `PowerForecast.valid_time` must be strictly after the init time, so the 12:00 UTC row
  is dropped. Decided on 2026-11-27: 671 rows, from 12:30 UTC to 11:30 UTC 14 days later, which is
  exactly what the validated backtest rows cover. The alternative is 672 rows ending at 12:00 UTC 14
  days later, which adds one row that research never scored.
- **The zero clamp on the eight MVA Primaries.** The step-5 fixtures are unclamped, and the golden
  tests compare before the clamp. Decided on 2026-11-27: clamp, because an apparent-power series
  cannot be negative and clamping keeps each row's quantiles non-decreasing. The clamped quantiles
  therefore differ slightly from the unclamped quantiles that research scored.
- **Which bundle ships and its release number.** The production bundle is `drop/2026-10`, and the
  bundle's `model_release` is 0, which means "not a release". Decided on 2026-11-27: ship it as 0
  for the first live runs, and cut a numbered release when the first monthly refit that production
  installs arrives. The refit with a 2026-12-01 cut-off needs the experiment 607 ENS cache extended
  past 2026-10-31 and first runs on about 2026-12-06, so origins from 2026-12-01 to 2026-12-05 use
  the October weights.
- **Whether research's ENS summaries equal production's.** Research calls
  `_upsample_nwp_to_half_hourly` per member on its own archive, and this plan has not checked that the
  archive equals production's `nwp` table, so the 1e-5 golden test on the summary may fail for a
  reason that is not a bug. The first implementation step runs that comparison before anything else
  depends on it. The analysis-proxy window was verified on one Primary, one origin, and two
  variables only, so the golden tests widen that check to all 16 Primaries.
- **`knot_position` clamping.** The plan clamps the knot position to the knot range, and the review
  asked for it to stay unclamped. Research's code decides which is right, and the golden tests
  catch a wrong choice.

### Simplicity review: what changed

Ten findings were applied. The forward pass was ported from the functional reference. The asset
check, the member threshold, the `availability_mode` config, and the new Sentry monitor were cut.
`select_analysis_proxy` stays unchanged, the asset reuses `ecmwf_ens_partitions`, and the checksums
moved to image build time. The solar-geometry finding is superseded by the correctness review's
finding that research uses pvlib's SPA.

### Opus review of the approved plan: what changed

One blocker and nine important findings were applied, and the first implementation step checks the
rest. The dead-daemon alarm, the 671-row horizon, the research facts now in experiment 727, the
strict-before rule for the expected-weather run, the 351-hour summary, the silent-degradation
cases, the image-build checks, the golden tolerances, the tests, and the 13-day scan bound are in
the sections above. The three decisions that the review left to the maintainer are under "Risks and
open questions".

### Correctness review: what changed

All 18 findings were checked against the code and accepted. The history scan grew from 9 to 13
days for the cold-snap column. The golden tests now feed the `replay` bundle's own CAMS columns and
compare before the MVA clamp. `forecast` takes the quantile levels as an argument, and the output
now uses the 13 delivery levels, which the bundle's config (`quantile_levels`) does not fix. The sun
columns now come from pvlib's SPA. The
`definitions.py` and root `pyproject.toml` steps were added, and the `_upsample_nwp_to_half_hourly`
column and `strict_radiation_schedule` traps are now handled. The B1 fallback now follows research's
finite-value aggregation, the expected-weather fallback is specified, and the analysis-proxy unit
test was replaced. The retry window now ends at about 16:00 UTC. The version string, the release number's
source, and the backfill retry rule were fixed.

## Follow-up: forecast from the latest available ECMWF ENS run

**The problem.** `live_primary_substation_forecasts` writes no forecast on a day whose 00Z ECMWF
ENS run is missing. The asset waits for that run itself: `_wait_for_day_run` raises
`RetryRequested` every 30 minutes, 8 times, and on the last attempt reports `day_run_missing` and
writes nothing. The same happens when the day's run exists but has no rows in any of the Primaries'
H3 cells. Since no other forecaster is live, NGED then has no forecast for that day. The wait also
duplicates the retry ladder that `ecmwf_ens` already runs for the same download.

**The planned solution.** The forecast stops waiting. Each run reads whatever the `nwp` table holds
and forecasts from the freshest usable 00Z run initialised at or before the day's run. A usable run
has at least one row in the Primaries' H3 cells after its own 09:00 UTC native origin. With no
usable run, the forecast is written from average weather: every weather input takes its training
mean. Both cases are reported under the existing kind `day_run_missing`, whose message says which
case occurred and gives a fallback run's age in missed runs. The rows' `nwp_init_time` names the
run used, or is null. A new Dagster sensor reruns today's forecast partition once `ecmwf_ens` has
materialised the day's partition after a forecast was written without the day's run. Retrying the
download stays the job of `ecmwf_ens`.

### Solution

#### Walk through

##### The happy path

1. **The 12:00 UTC schedule fires `live_primary_substation_forecasts` for today's partition.** The
   asset loads the bundle and runs the refit-time check as now. It no longer lists the `nwp`
   table's runs with `_available_nwp_init_times` first, because the summary in step 3 says
   everything the run choice needs.
2. **`_read_native_nwp` reads the runs initialised from `OLDEST_WEATHER_RUN_DAYS` (14) days before
   the day's run up to the day's run, then the asset reads the cleaned power, as now.** The `nwp`
   read reaches one day further back than today's 13, because 14 days is the oldest a run can be
   and still have a lead after the day's native origin. A 00Z run reaches 360 hours, which is 351
   hours after its own native origin. The run 14 days back therefore reaches 00:00 UTC on the day
   after the partition's day, and covers the input rows up to then. The run 15 days back stops at
   00:00 UTC on the partition's day itself, 9 hours before the native origin, so no older run can
   put weather into any input row. The constant is derived from `ECMWF_ENS_LEAD_TIME_HOURS[-1]`
   and `PUBLICATION_DELAY`, not written as 14. The read keeps its upper bound at the day's run, so
   a backfill still never reads a newer run, and both reads keep their `_retry_transient_io`
   wrappers.
3. **`summarise_runs` builds the ENS summary of every run read, unchanged, and the asset takes
   `weather_init_time = summary["nwp_init_time"].max()`, which is `None` for an empty summary.**
   The summary holds a run exactly when that run is usable, so no separate usability function is
   needed. `summarise_runs` keeps only the rows whose `valid_time` is after the run's
   `init_time + PUBLICATION_DELAY` and at most `SUMMARY_HORIZON` (351 hours) after it
   (`ens_summary.py:94`), and inner-joins the Primaries' cells. The upper bound drops nothing,
   because an ENS run's last lead is 360 hours, which is exactly 351 hours after its native origin.
   The read is already filtered to ECMWF ENS, to the Primaries' cells, and to runs no newer than the
   day's run. The summary is built before any report, rather than after the reports as now, because
   the reports need the weather run; the summary is computation only, so it cannot make a retried
   read repeat a report.
4. **The asset sends its reports under `_guarded`, as now.** `_report_day_run_missing` is the one
   new report function, and sends nothing on a normal day. The incomplete-run check
   (`describe_run_faults` and `_report_incomplete_day_run`) runs only when `weather_init_time` is
   the day's run, so it never describes a fallback run under the day's name. The four history
   functions are unchanged.
5. **`build_input_matrix` takes the new keyword argument `weather_init_time`,** and passes it to
   `raw_input_matrix`, which passes it to `_run_b1`. The existing `nwp_init_time` argument keeps
   its meaning, the day's 00Z run, because the native origin, the grid indices, the `lead` input,
   the calendar and sun columns, and the lags are all keyed on the day. On a normal day the asset
   passes the day's run as both arguments.
    - `raw_input_matrix` takes the 14 ENS weather columns from the summary rows of
      `weather_init_time` instead of `nwp_init_time` (line 740). `_values_on_grid` places each value
      by its valid time, so a fallback run's values land on the right input rows without further
      change. The input rows after the fallback run's last lead stay NaN, which the standardiser
      turns into the training mean.
    - `_run_b1` builds its analysis-proxy history from the runs initialised before
      `weather_init_time` instead of before the day's run (lines 573-575). The function then
      overwrites the series from the fallback run's own native origin onwards, not from the day's
      native origin (lines 580-582). The overwrite's start is
      `max(_origin_index(weather_init_time) + 1 - first, 0)`, which equals today's `lookback + 1`
      on a normal day. Swapping the run time without moving the start would leave the half-hours
      between the fallback run's first day and the day's native origin empty, because the history
      runs' analysis-proxy windows stop at the fallback run's native origin. The clamp at 0 covers
      a fallback run 13 or 14 days old, whose native origin is before the 12-day window starts.
    - `_run_b1` then sets every B1 column to NaN at the input rows whose valid time is after the
      weather run's last valid time in the summary, so those rows standardise to the training
      mean, as the 14 weather columns do. Without this step a stale run would not give the
      training mean past its last lead. `trailing_mean` returns 0 for a window with no finite
      value (`features.py:427-438`), and `b1_columns` writes that 0 raw, so `t_mean_3h`,
      `t_mean_6h`, `t_mean_24h`, and `sw_mean_24h` would standardise to about −2 standard
      deviations over the uncovered tail, a phantom cold spell that lasts about 6.5 days for a run
      7 days old. `t_cold_snap_days` would also keep rising there. On a normal day the day's run
      covers 351 hours and the input rows stop at 339 hours, so the step changes nothing.
6. **`build_expected_rows` is unchanged.** For each half-hour g in (O − 8 days, O − 1 day], the
   function already takes the freshest run whose native origin is strictly before g. A run newer
   than the fallback run is unusable, so the function never finds a row in one. The day's run and
   the run 1 day back are never strictly before any g, so the choice of weather run cannot change
   an expected-weather row. The wider read can change a row only when every run from 13 days back
   to 2 days back is missing, and then the row comes from the run 14 days back instead of reading
   zeros, which is what research's own table would hold.
7. **`contract_rows` takes the new keyword argument `weather_init_time`** and writes it into the
   rows' `nwp_init_time` (line 324). `power_fcst_init_time` stays the partition's day at 12:00 UTC,
   so the write still replaces exactly that day's rows.
8. **The asset writes, checks in to Sentry for today's partition, and returns its metadata, as
   now.** The metadata's `nwp_init_time` now holds the run the forecast used, as `str(run)` like
   today, matching the rows. Together with the partition key, that run gives the age in missed
   runs, so no separate age field is added.

##### The main branches off the happy path

- **The day's run is missing or unusable, and an older run is usable.** The forecast is written at
  once from the freshest usable run. `_report_day_run_missing` reports `day_run_missing`, with a
  message that names the run, its age, and the reason: "forecast the 2026-04-17 partition from the
  2026-04-16 00Z ENS run, 1 missed run old, because the day's run has no rows after its 09:00 UTC
  native origin in the Primaries' H3 cells." The age in missed runs is the number of days between
  the two runs, because we ingest one run a day, and the message gives no age in hours, as rule 5
  of the inherent-stability rules requires. One reason covers both an absent day's run and a day's
  run with no usable lead, because the cell-filtered read cannot tell the two apart and the
  operator's response is the same.
- **No run in the 15 runs read is usable.** The forecast is still written. The asset passes
  `weather_init_time=None`: `raw_input_matrix` then reads no weather run, so every weather column is
  NaN and standardises to the training mean. `_run_b1` returns NaN for every B1 column, which
  standardises to 0, the training mean, without calling `b1_columns`. This early return is the
  no-run limit of the uncovered-tail rule above: `b1_columns` on an all-NaN series gives trailing
  means of 0 and a cold-snap count of 10 days, the cap, which the neural network would read as a
  10-day cold spell. `build_expected_rows` finds no covering run, so `expected_weather_uncovered` is
  reported too. The rows carry a null `nwp_init_time`, which `PowerForecast` already allows. The
  asset reports `day_run_missing` with the message "forecast the 2026-04-17 partition from average
  weather: no usable run in the runs read, from 2026-04-03 to 2026-04-17." The metadata's
  `nwp_init_time` is the string `"none"`, so the key always holds a string. The check-in is sent,
  because a forecast was written; the missed check-in keeps its single meaning, "no forecast landed
  today".
- **A fallback run's faults are reported as a history run's faults.** A fallback run from 1 to 13
  days back is one of the history runs, so `describe_history_run_faults` already names its faults
  under `history_run_incomplete`. A fallback run 14 days back is outside `history_init_times`, so
  its faults are not described. That gap is accepted: the run covers only the input rows up to
  00:00 UTC on the next day, and `day_run_missing` already reports a run 14 missed runs old.
- **History runs between the fallback run and the day's run are reported as missing history runs
  too.** During a multi-day outage, `history_runs_missing` names the runs that `day_run_missing`
  already implies. The duplication is accepted, because it keeps the four history functions
  unchanged.
- **The day's run lands after today's forecast was written without it.** The new sensor
  `rerun_live_primary_substation_forecasts_on_the_day_run`, in `defs/schedules.py` beside the
  forecast's job, evaluates every 10 minutes. On each tick the sensor looks only at today's
  partition and reads two records from Dagster's event log, through `context.instance`:
    1. the latest materialisation of today's partition of `live_primary_substation_forecasts`
       (`fetch_materializations` with an `AssetRecordsFilter` naming the asset and the partition,
       `limit=1`). No materialisation, or one whose `nwp_init_time` metadata equals the day's run,
       gives a `SkipReason`;
    2. whether `ecmwf_ens` has a materialisation of today's partition, by the same call. None gives
       a `SkipReason`.

  Otherwise the sensor returns `RunRequest(partition_key=today,
  run_key=f"rerun-{today}-{storage_id}")`, where `storage_id` is that of the `ecmwf_ens` record.
  Dagster launches a sensor's run key only once, so each `ecmwf_ens` materialisation triggers at
  most one rerun, and a repaired download later the same day, which is a new materialisation, can
  trigger one more. The rerun cannot loop, because a forecast run never materialises `ecmwf_ens`
  and so never creates a new `storage_id`. Even when the day's run exists but is unusable, and the
  rerun again writes from an older run, the next tick's request repeats the used run key and is
  skipped. The sensor is race-free because it
  reads the forecast's own record rather than the moment of the download. A forecast run in flight
  when `ecmwf_ens` materialises writes its stale rows and records a stale `nwp_init_time`, and the
  next tick sees that record and requests the rerun. The rerun replaces only today's rows, because
  the write's predicate names its `power_fcst_init_time`. A successful rerun sends a second `OK`
  check-in for the day. The first check-in has already marked the day as healthy, so the second can
  only add a success; the implementer confirms against Sentry's cron documentation that an extra
  `OK` check-in raises nothing. The sensor starts stopped, like the three schedules, and Step 16 of
  the AWS runbook switches it on.
- **A backfill of a past partition** uses the freshest usable run up to its own day, as the live run
  would have, and reports `day_run_missing` the same way. The sensor never reruns a past partition.

##### The main error-handling paths

- **A passing storage fault** in the reads or the write is retried by `_retry_transient_io`, within
  `MAX_RETRIES`, as now. The retry budget does not depend on the removed wait: the shared counter
  is Dagster's `retry_number`, which now counts only storage retries. `MAX_RETRIES` (8) and
  `RETRY_DELAY_SECONDS` (1,800) keep their values, so the last attempt still starts at about
  16:00 UTC, before the check-in alarm at 17:00 UTC. Their docstrings drop the reasoning about
  `ecmwf_ens`'s ladder and keep only the check-in deadline. `_is_too_old_to_retry` keeps a backfill
  more than 36 hours old from retrying a storage fault, which a person is watching anyway.
- **A missing `nwp` table** raises `FileNotFoundError` on a local path, which is an `OSError`, or
  `TableNotFoundError`, a `DeltaError`, on S3. Both are in `TRANSIENT_READ_ERRORS`, so the read
  retries and then fails the run, as now. A missing table means a deployment step was skipped, not
  that the weather feed degraded.
- **A bug in `_report_day_run_missing`** is caught by `_guarded`, so the forecast is still written.
- **An error on a sensor tick** fails the tick, which Dagster shows on the sensor's page, and the
  next tick tries again. The sensor reads only the Dagster instance's own database, so it has no
  storage path to retry.

### Verdict, size, and departures

**Verdict: worth implementing.** The maintainer approved the design on 2026-12-02, and the PR body's
"Before deployment" checklist lists the change.

**Size: complex.** The five triggers:

- **What gets stored:** fires. The rows' `nwp_init_time` can now name an older run or be null.
- **The production serving path:** fires. The change rewrites how the live asset chooses its
  weather and adds a sensor that launches production runs.
- **A degradation rule:** fires. A missing day's run degrades instead of writing nothing.
- **More than one defensible design:** fires. The trigger for the rerun, the search window, and the
  reporting of the no-run case each have alternatives; "Risks and decisions" names them.
- **Callers I could not name without searching:** does not fire. `build_input_matrix`,
  `raw_input_matrix`, `_run_b1`, and `contract_rows` are called from the asset, the golden tests,
  and the two test modules, and the plan names each call.

**Reviews:** both plan reviews (simplicity, then correctness), then the diff reviews.

**Departures from the hand-over comment on PR #1707:**

- **No wait and no retry for the NWP.** The maintainer moved the retry to `ecmwf_ens` alone, so
  the hand-over's "picks the run once the retries run out" becomes "picks the run on the first
  attempt".
- **No limit of 3 missed runs.** The search is bounded only by what a run can contribute: a run
  more than 14 days old has no lead inside the input rows, so the read widens from 13 to 14 days
  back and goes no further.
- **No usable run gives an average-weather forecast instead of no forecast**, and both fallbacks
  stay under the one kind `day_run_missing` instead of a new kind `day_run_stale`. The seven kinds
  stay seven.
- **A rerun sensor is added**, which the hand-over did not have.
- **The incomplete-run check runs only on the day's run.** The hand-over did not consider it.

### What changes, file by file

- **`packages/substation_demand_forecaster/src/substation_demand_forecaster/features.py`**:
  `build_input_matrix`, `raw_input_matrix`, and `_run_b1` gain a required keyword argument
  `weather_init_time: datetime | None`, documented as the ENS run whose forecast fills the weather
  columns: the day's run, an older run, or `None` for average weather. `_run_b1`'s history filter
  and overwrite start change as the walk through says, and `_run_b1` returns all-NaN B1 columns
  when `weather_init_time` is `None`. `build_expected_rows` is unchanged.
- **`src/nged_substation_forecast/defs/primary_substation_forecast_assets.py`**:
    - delete `_DayRunMissing`, `_wait_for_day_run`, the two calls to `_wait_for_day_run`,
      `no_forecast`, and the `_available_nwp_init_times` call and import;
    - add `OLDEST_WEATHER_RUN_DAYS` and `_report_day_run_missing`;
    - `_read_native_nwp`: lower bound `OLDEST_WEATHER_RUN_DAYS` days back;
    - `contract_rows`: the `weather_init_time` argument;
    - the asset body: the summary built before the reports, the weather run taken from the summary,
      the day's-run incomplete report guarded on `weather_init_time == nwp_init_time`, the new
      report, the metadata's `nwp_init_time`, and the comment "After the wait" rewritten as "After
      the reads";
    - `MAX_RETRIES`' and `_retry_transient_io`'s docstrings, and the asset's docstring sections
      "When it runs" and "What a degraded run looks like".
- **`src/nged_substation_forecast/defs/assets.py`**: delete `_available_nwp_init_times` and
  `_parse_utc_init_time`, which become dead code, because the forecast asset was the only
  production caller of the first and the first is the only caller of the second. Delete the
  `DeltaTable` import if nothing else uses it, and the sentence of `ecmwf_ens`' docstring that names
  `_available_nwp_init_times`.
- **`src/nged_substation_forecast/defs/schedules.py`**: the sensor, and the schedule's docstring.
- **`src/nged_substation_forecast/definitions.py`**: `sensors=[...]` with the new sensor.
- **`src/nged_substation_forecast/_sentry.py`**: the docstring of
  `PRIMARY_SUBSTATION_FORECAST_MONITOR_CONFIG`, whose 300-minute margin now covers the storage
  retries and the rerun, not a wait for the NWP. The margin itself is unchanged.
- **`packages/substation_demand_forecaster/src/substation_demand_forecaster/features.py`**, docs
  only: the module docstring ("the day's run" for the weather and B1 inputs) and the `summary`
  argument of `raw_input_matrix` and `build_input_matrix` ("the runs of the 13 days before it"),
  which now say the weather run and 14 days.
- **`tests/test_substation_demand_forecaster_golden.py`**: pass `weather_init_time=day`.
- **`packages/substation_demand_forecaster/tests/test_features.py`**: the existing
  `build_input_matrix` call at line 298 passes `weather_init_time=_DAY`.
- **`tests/test_live_primary_substation_forecasts.py`**: the existing `contract_rows` call at line
  410 passes `weather_init_time=_DAY`.
- **`packages/dashboard/view_forecasts.py`**: the message shown for a null `nwp_init_time` (lines
  446-451, "a model that uses no weather") also covers a forecast made from average weather because
  no usable run existed.
- **`tests/test_assets.py`**: delete `_patch_delta_table` and
  `test_available_nwp_init_times_parses_each_rendering_to_utc`, which test the deleted functions.
- **`plans/claude-project-thread-vxtatx.md`**: this section, and a pointer to it at the top.

### Design-philosophy check

- **Production path, so the forecast degrades.** A stale run, no run, and a run without a usable
  lead each give a forecast and a Sentry event tagged `degraded_asset=live_primary_substation_forecasts`
  under the fingerprint kind `day_run_missing`, whose message names the day and the run. This is
  rung 1 and rung 2 of the degradation ladder: a stale run widens the ensemble spread at longer
  leads, and no run gives a weather-blind forecast that still has its lags, calendar, and
  per-Primary structure. The message counts staleness in missed runs (rule 5).
- **The degradation is recorded on the row through `nwp_init_time`.** A reader can compare each
  row's `nwp_init_time` with its `power_fcst_init_time` and see a stale or a weather-blind forecast
  without Sentry. The bands are not widened beyond what the ENS spread already does, because the
  neural network was never trained on a stale run; v1.1 (#1720) covers that.
- **Principle 14 is kept for the forecast, and bent for the rerun.** The forecast no longer waits
  on the NWP download's timing and reads only data at rest. The sensor reads whether `ecmwf_ens`
  has materialised the day's partition, which is a record of a run's success rather than data at
  rest. What is bought is a sensor with no storage reads and no storage failures. The trade is
  small: the sensor adds an extra run and never gates one, so a failed or missing `ecmwf_ens` run
  cannot suppress or delay a forecast.
- **Serves H1** (a service that mostly runs itself): a late or missing download no longer needs
  someone to materialise the forecast partition by hand.

### Tests

**In `tests/test_live_primary_substation_forecasts.py`.** Each new test's assertion that fails on
the branch today is in italics. The helper `_run_records` gains a `valid_times` argument, so that a
test can write a run with rows only before its native origin.

- **The day's run missing, runs 1 to 13 days back present (past partition):** 2 × 671 rows are
  written, *every row's `nwp_init_time` is the run 1 day back*, and one `day_run_missing` names the
  run 1 day back and "1 missed run". Replaces
  `test_an_absent_day_run_writes_nothing_and_reports_the_degradation`.
- **Parametrised over k = 2, 3, and 14, with only the runs k or more days back present:** *the rows
  carry the run k days back* and the message names k missed runs. k = 14 fails if the read stays at
  13 days.
- **Only a run 15 days back present, so the read window is empty:** *2 × 671 rows are written with
  a null `nwp_init_time`*, one `day_run_missing` says "average weather", and the metadata's
  `nwp_init_time` is `"none"`. The test also exercises the empty-summary path through
  `analysis_proxy`, `_run_b1`, and `build_expected_rows`.
- **The day's run with rows only at lead 0, the run 1 day back present:** *the rows carry the run 1
  day back*, as for a missing run. This also checks the equivalence of usability and presence in
  the summary. Replaces both `test_a_day_run_without_any_primarys_cell_goes_to_the_retry` and
  `test_a_day_run_without_any_primarys_cell_writes_nothing_on_the_last_attempt`, with a variant
  whose day's run covers none of the Primaries' cells.
- **Today's partition with the day's run missing (`_Noon`):** *the first attempt writes the
  forecast and checks in*, and `report_asset_retry` is never called. Replaces
  `test_a_missing_day_run_sends_no_checkin`, `test_an_absent_recent_run_requests_a_retry_and_warns_once`,
  and `test_the_last_retry_reports_the_degradation_and_returns`.
- **A fallback run 1 day back missing one Primary's cell:** *no `day_run_incomplete` is sent*,
  because the check runs only on the day's run, and `history_run_incomplete` names the run and the
  cell.
- **`contract_rows` with `weather_init_time=None`** validates and *writes a null `nwp_init_time`*;
  with an older run, `power_fcst_init_time` is still the day at 12:00 UTC.
- **The sensor**, called through `build_sensor_context` on the test's `DagsterInstance`, with
  `datetime` patched to `_Noon`. Each case materialises the real asset on that instance, so the
  real metadata string is read, and records the `ecmwf_ens` materialisation with
  `instance.report_runless_asset_event(AssetMaterialization(asset_key="ecmwf_ens",
  partition=...))`, so the real partition filter is exercised. Nothing stubs
  `fetch_materializations`:
    - a forecast written from the run 1 day back, then an `ecmwf_ens` record for today, give *one
      `RunRequest` for today's partition whose run key holds that record's `storage_id`*; a second
      evaluation gives the same run key, and a second `ecmwf_ens` record gives a new run key;
    - a forecast written from average weather gives the same request;
    - a forecast written from the day's run gives a `SkipReason`, and so do no forecast
      materialisation and no `ecmwf_ens` record;
    - a stale forecast and an `ecmwf_ens` record for yesterday's partition give a `SkipReason`,
      because the sensor looks only at today.
- **The sensor is registered:** `defs.get_sensor_def` finds it by name in `definitions.py`'s
  `Definitions`.
- **Delete** `test_the_forecasts_last_attempt_clears_a_slow_ecmwf_ens_by_30_minutes`, which tests
  the removed coupling.

**In `packages/substation_demand_forecaster/tests/test_features.py`**, on the existing `_summary`
helper, whose mean temperature is the run's age in days:

- **`build_input_matrix` with runs 1 to 13 days back and `weather_init_time` the run 1 day back:**
  *the raw `mean_temperature_2m` is 1.0 on every input row up to 00:00 UTC 14 days after the day,
  and NaN after*, and the standardised column is 0 on the NaN rows.
- **`_run_b1`'s overwrite start:** with `weather_init_time` the run 2 days back, whose mean
  temperature is set to 10.0 up to the day's native origin and 2.0 after it, *the raw `t_mean_24h`
  of the first input row is (47 × 10 + 2) / 48*. Overwriting only after the day's native origin
  gives 2.0, so the test fails on the swap-the-time-only implementation the hand-over could be read
  as describing.
- **The B1 columns past a stale run's coverage:** with `weather_init_time` the run 2 days back,
  *every B1 column standardises to 0 on the input rows after 00:00 UTC 13 days after the day*, the
  end of that run's coverage. On the branch today `t_mean_3h` there is the raw 0 of an empty window,
  about −2 after standardisation.
- **The clamp of the overwrite start:** with only the run 14 days back, *the raw `t_mean_3h` of the
  first input row is 14.0*, that run's temperature. Without `max(..., 0)` the negative slice start
  overwrites only the end of the window, and the value is the 0 of an empty window.
- **`weather_init_time=None`:** every one of the 14 weather columns and *every B1 column,
  `t_cold_snap_days` included, is 0 after standardisation*. Without the early return in `_run_b1`,
  `t_cold_snap_days` reads the 10-day cap.

**The golden tests** pass `weather_init_time=day` and must still give 31 of 31 on both bundles,
which shows that a normal day is unchanged.

### Docs to update

- **`docs/live_service/operations.md`**: the `day_run_missing` row of the degradation table (a
  forecast from the freshest usable run, or from average weather, instead of no forecast); the
  paragraphs on `n_rows` 0, which a run no longer writes; "While the day's run is absent ...
  retries"; the missed-check-in causes; the backfill paragraph that reports `day_run_missing`; the
  list of the asset's inputs (14 days back); and a new paragraph on the rerun sensor. The count of
  seven kinds is unchanged.
- **`docs/live_service/sentry.md`**: the check-in margin's reason, and the second check-in on a
  rerun.
- **`docs/live_service/aws.md`** Step 16: switch on the sensor with the schedules.
- **`docs/architecture/production-deployment.md`**: the paragraph on the 12:00 UTC slot (no wait,
  fallback, sensor), and the check-in margin's reason.
- **`docs/design-philosophy/inherent-stability.md`**: the "Today" cells of the failure-mode rows
  "One or two daily NWP runs missed", "NWP stale but still covering the horizon", and "NWP absent,
  or too old to cover the horizon", and their "Human alerted?" cells, which no longer include a
  missed check-in.
- **`docs/architecture/why-dagster-not-airflow.md`** lines 226 and 266: sensors are no longer only
  "planned"; one sensor reruns the Primary substation forecast.
- **`docs/roadmap/live-service.md`**: the sentence naming `_available_nwp_init_times` as a helper
  that live assets reuse.
- **The PR body's "Before deployment" item**, which still says "up to 3 missed runs".

### Verification commands

```bash
uv run ruff check . && uv run ruff format --check .
uv run ty check
uv run pytest tests/test_live_primary_substation_forecasts.py packages/substation_demand_forecaster/tests tests/test_sentry.py tests/test_assets.py
uv run pytest
PRIMARY_SUBSTATION_BUNDLE_PATH=<drop/2026-10> uv run pytest tests/test_substation_demand_forecaster_golden.py
PRIMARY_SUBSTATION_BUNDLE_PATH=<replay/2026-04> uv run pytest tests/test_substation_demand_forecaster_golden.py
uv run pymarkdown scan -r docs README.md CLAUDE.md packages/*/README.md
uv run pre-commit run --all-files   # includes pydoclint and check_docs_links
```

### Risks and decisions

The maintainer accepted every recommendation on 2026-12-02. Each entry below records the decision.

- **One Sentry kind covers the no-run case.** One kind, `day_run_missing`, covers both a fallback
  run and average weather, and the message says which. A separate kind, such as
  `no_usable_weather_run`, would let an alert rule route a weather-blind forecast differently from
  a stale one, at the cost of an eighth kind in the docs. Decision: one kind until an alert rule
  needs the split.
- **The search stops at 14 days.** A run 15 or more days old has no lead inside the input rows;
  the only input it could change is the early history of the thermal-lag columns, from a forecast
  more than 12 days old. Decision: stop at 14 days, which reads one more run than before.
- **Usability is judged after the run's own native origin, as the maintainer decided.** A run whose
  rows all fall between its own native origin and the day's native origin is therefore usable, and
  gives a forecast whose weather columns are all the training mean, reported as a fallback run
  rather than as average weather. Only a truncated run can do that, so the case is rare.
  Decision: keep the rule; the alternative was to judge usability after the day's native origin.
- **The sensor reruns today's partition only.** `ecmwf_ens` stops retrying by about 15:00 UTC, so
  the day's run normally lands on its own day. Decision: today only; an operator materialises a
  past partition by hand, as the runbook says.
- **`PowerForecast.nwp_init_time`'s description mentions the weather-blind forecast.** The field
  is already nullable, so no dtype or nullability changes. Decision: the description gains "or for
  a forecast made with no usable NWP run", and nothing else changes.
- **The storage-retry ladder and the alarm stay.** 8 retries 30 minutes apart is long for a passing
  S3 error, and a shorter ladder would allow an earlier check-in alarm. Decision: keep both the
  ladder and the 17:00 UTC alarm for this change, and revisit once the service has a few weeks of
  check-in history.
- **The B1 columns just inside a stale run's coverage use part-empty windows.** Near the run's
  last lead, a trailing window or a local day reaches past the coverage end, and `b1_columns`
  aggregates over the finite values it finds, as research does for a missing history run.
  Decision: accept, because the effect is confined to the last day of coverage; v1.1 (#1720) is
  where a stale-run input could be trained.

### Simplicity review: what changed

Seven findings were accepted and one was rejected.

- **Accepted:**
    - the separate `latest_usable_run` function was dropped, because a run is in the summary
      exactly when it is usable;
    - the four history functions stay unchanged, and only the day's-run incomplete check is
      guarded;
    - the sensor reads Dagster's event log instead of the `power_forecasts` and `nwp` tables, which
      removes its storage reads, its storage-error path, and the `_available_nwp_init_times`
      extension, and leaves `_available_nwp_init_times` dead, so it is deleted;
    - one kind, `day_run_missing`, covers both fallbacks, so the docs keep seven kinds;
    - the `weather_run_age_in_missed_runs` metadata key was dropped, and the metadata's
      `nwp_init_time` is always a string;
    - the degradation message no longer computes where the fallback run's coverage ends;
    - the replacement test of the storage-retry ladder against the check-in margin was cut,
      because no requirement depends on it.
- **Rejected:** keeping the 13-day read. The maintainer asked for no age limit, and the run 14 days
  back is the oldest run that still covers any input row.

### Correctness review: what changed

The correctness review (Fable 5.2) raised twelve findings. Seven were applied, four confirmed the
plan, and one stays an implementer check.

- **Applied:**
    - past a stale run's last valid time, `_run_b1` sets the B1 columns to NaN, because
      `trailing_mean` gives a raw 0 for an empty window and the tail would otherwise read as a
      phantom cold spell; the walk through and the risks entry say so, and a test covers it;
    - a test at 14 days back pins the clamp of the overwrite start;
    - the sensor tests materialise the real asset and record `ecmwf_ens` with
      `report_runless_asset_event`, instead of stubbing `fetch_materializations`;
    - the run key carries the `ecmwf_ens` record's `storage_id`, so a repaired download can trigger
      one more rerun, and the no-loop argument now rests on the forecast never materialising
      `ecmwf_ens`;
    - the dashboard's message for a null `nwp_init_time` is in the file list;
    - a missing local `nwp` table raises `FileNotFoundError`, an `OSError`, not
      `TableNotFoundError`;
    - the file list gains the two existing test calls, the `features.py` docstrings, and
      `why-dagster-not-airflow.md`; the tests gain the sensor's registration and a skip for
      yesterday's partition; the plan accepts that a fallback run 14 days back has no fault report.
- **Confirmed, no change:** findings 4, 6, 9, and 10.
- **Kept as an implementer check:** that a second `OK` check-in in a day raises nothing in Sentry.

### Simplicity review of the diff

The cut-it-down review of the implementation raised 22 findings: 17 were accepted and 5 rejected.

- **Accepted:** the unreachable empty-run branch in `_run_b1`; the one-use sensor-interval
  constant; one `contract_rows` test that the end-to-end tests cover; the today's-partition test
  merged into the absent-day-run test; the 3-day case of the run-age parametrisation; the
  sensor's no-forecast test folded into the today-only test; and the remaining accepted findings,
  which cut prose that repeated another passage or rewrapped it, in `operations.md`, the sensor
  and schedule docstrings, `_sentry.py`, `features.py`, and the asset docstring.
- **Rejected:**
    - writing `OLDEST_WEATHER_RUN_DAYS` as the literal 14, because the derivation documents why the
      value is 14 and follows the ENS lead schedule;
    - writing `str(None)` into the metadata, because the explicit `"none"` matches the docs and
      reads better in the Dagster UI;
    - deleting the sensor test's second tick, because the second tick pins the stability of the
      run key, which is what prevents a loop;
    - reverting `list(range(...))` to `range(...)` in the tests, because the helper's parameter
      type changed to `Iterable[int]`;
    - deleting the plan's review-change sections, because the `plan-issue` skill requires them.

### Correctness review of the diff

The correctness review of the implementation raised 12 findings: 6 were accepted and 6 rejected.
The reviewer upheld all five rejections of the simplicity review.

- **Accepted:**
    - the B1 mask in `_run_b1` is now per Primary and per variable, set by each Primary's last
      finite temperature and shortwave in the weather run, so a Primary missing from a fallback
      run gets the training mean in its B1 columns rather than a 0 degrees C trailing mean;
    - `_run_b1` raises `ValueError` when `weather_init_time` is not a run in the summary, and
      `build_input_matrix` documents the raise;
    - the job description in `schedules.py` names the fallback run and average weather;
    - `common-incident-classes.md` describes the fallback that now exists;
    - a test pins `OLDEST_WEATHER_RUN_DAYS` to the literal 14;
    - the B1 mask test also asserts that the last covered row is finite.
- **Rejected:**
    - the wasted rerun for an unusable day's run, a failed rerun consuming its run key, and a
      concurrent rerun on a second download (three findings), because each is bounded and
      documented, and a commit conflict is already retried;
    - a persistently failing sensor tick reaching only the Dagster UI, because routing sensor
      errors to Sentry is a wider question, noted for #1720;
    - `summarise_runs` now running before the reports, because the function was unguarded before
      and a bug there is our own bug, which should raise;
    - no test that a raising `_report_day_run_missing` still writes, because `_guarded` already
      has its own tests.

### Mutation testing of the diff

The mutation-testing review made 54 mutations: 46 were killed and 8 survived. Five survivors were
real gaps, and two new tests in `test_features.py` now kill all five:

- narrowing `_B1_FROM_TEMPERATURE` to the `t_mean` columns, dropping `csi_` from
  `_B1_FROM_SHORTWAVE`, and masking the CAMS columns past both variables rather than either (three
  mutants), killed by a null-tail test parametrised over temperature and shortwave that asserts
  NaN, not a standardised 0, in the masked and CAMS columns;
- starting the weather run's part of the B1 series one step early or one step late (two mutants),
  killed by a test that puts one warm half-hour on either side of the join and reads the
  cold-snap count on the first input row.

The null-tail test replaces the temperature-only tail test, which it covers. The other three
survivors are equivalent mutants:

- the history filter `<` written as `<=`, because the weather run's own values are overwritten by
  the forecast from its native origin onwards;
- dropping `finite[:, :, :start] = False`, because `start` is never later than `at[0]`;
- the no-finite default of -1 written as 0, because every position in `at` is at least 1.

### Prose review of the diff

The prose review of the implementation raised 43 findings: 41 were accepted, one of them in part,
and 2 were rejected.

- **Accepted:** the factual fixes come first. A fallback run 14 days old is not one of the 13
  history runs, so the asset docstring and comment now say that its faults go unchecked. The
  `HISTORY_DAYS` docstring now says the constant sets only which runs are checked and reported as
  history runs. The sensor is described as not comparing the two records' times. A backfill sees
  the live forecast's weather unless a missing ENS run has landed since. Only today's partition
  checks in. A forecast from a stale run is expected, not measured, to be less accurate. The
  remaining accepted findings split paragraphs and sentences, name nouns in place of pronouns,
  reorder clauses, rewrap lines, and add a missing day's run to the faults
  `production-deployment.md` lists as still giving a forecast.
- **Accepted in part:** the common-incident-classes paragraph is split and defines a usable run,
  but keeps the fallback's description rather than condensing it to a link.
- **Rejected:**
    - mentioning Sentry's timed-out check-ins, because the service sends no `in_progress`
      check-in, so a timeout cannot occur and the aside adds nothing an operator needs;
    - shortening row 1 of the inherent-stability failure-modes table to point at row 2, because
      each row of that table is read on its own.
