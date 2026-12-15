# Plan: serve the wind forecast for the three metered wind farms (issue 1768)

**The problem.** The live service forecasts the 16 Primaries and, since PR 1756, the six metered solar farms. NGED also needs a 14-day probabilistic forecast for the three metered wind farms, `time_series_id` 4, 5, and 6. Production has no code that builds the wind neural network's inputs, runs it, or writes its forecast.

**The solution.** A new package, `wind_forecaster`, loads the wind bundle that research experiment 811 exported. It builds the network's 16 inputs from the `nwp` table with the shared `forecaster_common` code, runs each of the bundle's 20 seeds, reads NGED's 13 delivery quantiles off each seed's three-Gaussian mixture, and averages the seeds. A new daily asset, `live_wind_forecasts`, runs the package at 12:00 UTC and writes 671 half-hourly rows per farm to `power_forecasts`. Where no ENS run covers a half-hour, the asset writes the bundle's climatology quantiles and reports the degradation. The asset reads no power data, because the network has no power input. Golden tests compare every stage with the bundle's fixtures. The plan copies the structure of the merged solar service (`packages/solar_forecaster`, `defs/solar_forecast_assets.py`, and the helpers in `defs/_live_forecast.py`), so a reviewer who knows the solar code can read this plan as a diff against it.

## Verdict, size, and departures

**Verdict: worth implementing, as the maintainer and coordinator agreed on 2026-12-14 and 2026-12-15.** Research exported the bundle (experiment 811, research commit `6717f7eb`, `model_release` 0). The maintainer chose raw-power training with no idle mask, one wind neural network for every case with no switching between models, and PCHIP interpolation of the wind components for v1.0.

**Size: complex.** The five triggers:

- **What gets stored:** yes. New rows in `power_forecasts` under a new `experiment_name`, and a third bundle in the image.
- **The production serving path:** yes. A new live asset, schedule, sensor, and Sentry cron monitor, and a third bundle in the image build.
- **A degradation rule:** yes. A new forecaster's degradation ladder, including a climatology fallback for half-hours beyond a stale run's last lead.
- **More than one defensible design:** yes. For example, whether `wind_forecaster` duplicates solar's bundle loader or shares code with it (see "Risks and open questions").
- **Callers that cannot be named without searching:** yes for the two shared functions this plan widens, `forecaster_common.mixture_quantiles.mixture_quantiles` and `ml_core.features._nwp._upsample_nwp_to_half_hourly`. Both are reached from the demand and solar paths.

**Reviews (all run, see the review log):** both plan reviews (simplicity with Sonnet, then correctness with Opus), and all three diff reviews in `implement-issue`, the mutation pass included because the diff changes production logic.

**Departures from issue 1733's TODO list:**

- **The wind bundle's layout is the bundle research exported, not the layout 1733 sketched.** One network over all three farms (pooled, one-hot farm input), no calibrator stage, a widening constant `k` of 1.2 in the read-out, and a cap of 1.025 times `capacity_scale_mw`.
- **The per-refit scale lives in the bundle's `farms.json`** (`capacity_scale_mw`), as it does for solar.
- **Training is on raw power with no idle mask.** Experiment 784 found no gain from masking.
- **`manifest.json`'s `forecast_type` is ignored,** as in solar: production reads the component `kind` only, which the re-export must provide (risk 8).

## Solution

### The bundle, as exported by research

`data/ml-experiments/00811-wind-v1-bundle-refit-2026-12/bundle/2026-12` (format 2, 50 files):

- **`manifest.json`** (as exported; see risk 8 for what it lacks): `model_release` 0, `refit_month` 2026-12, `refit_time_utc` 2026-12-01 00:00 UTC, `training_cutoff_utc` (exclusive, equal to the refit time), `research_git`, `library_versions` (torch 2.15.0), `widening_constant_k` 1.2, `quantile_cap` 1.025, per-file SHA-256 hashes, and the four fixture origins (windiest, calmest, clock change, stale run).
- **`config.json`:** the shared constants (origins, lead rule, ENS stamps, PCHIP and summary definitions) and, under `components.wind_s`, the 13 quantile levels, the mixture read-out constants (3 components, log standard-deviation clamp −6 to 1, 40 bisection steps, half-width 2), `k`, and the cap.
- **`farms.json`:** per farm, `time_series_id`, `input_column` (the one-hot column name), latitude, longitude, `h3_cell`, and `capacity_scale_mw`.
- **`components/wind_s/`:** `columns.json` (16 columns: the 10 weather summaries, three lead columns, and the three farm columns), `standardisers.json` (mean, standard deviation, and the read-out's `constant`), `weights/seed100.npz` to `seed119.npz` (two GELU layers, 9 outputs), and `climatology/<time_series_id>.parquet`.
- **`fixtures/wind_s/origin=<date>/`:** `ens_halfhourly`, `input_matrix`, `outputs_native` (each seed's raw outputs and quantiles before and after the clamp), and `outputs_contract` (with a `source` column, `model` or `climatology`). The fixtures carry real farm series, so they stay in the private data folder and never enter git.
- **`reference_check.py`:** the numpy-only specification of the arithmetic.

### Walk through

#### The happy path

1. **The schedule triggers the asset.** `live_wind_forecasts_schedule` fires at 12:00 UTC and requests today's partition of `live_wind_forecasts`, which uses `ecmwf_ens_partitions` (one partition per day). `partition_nwp_init_time` turns the partition key into the day's 00Z run.
2. **The asset loads and checks the bundle.** `wind_forecaster.bundle.load_bundle` reads `Settings().wind_bundle_path`. It checks the format version (`"2"`), the component kind (`components.wind_s.kind`, which research must add: risk 8), the 13 quantile levels against `DELIVERY_QUANTILES`, the first layer's width against the 16 columns, the head's width (9 outputs), 20 seeds present, and that each farm's climatology table holds all 576 (month, half-hour) rows with finite values. A wrong value raises `ValueError`, which is our deployment fault. `refuse_a_forecast_before_the_refit_time` then refuses a partition whose 12:00 UTC origin is before `refit_time_utc`.
3. **The asset reads the ENS rows.** `read_native_nwp` reads the `nwp` table for the three farms' H3 cells, the day's run and the 13 runs before it, and the five columns the network needs: `wind_u_10m`, `wind_v_10m`, `wind_u_100m`, `wind_v_100m`, and `temperature_2m`.
4. **`choose_weather_run` picks the freshest usable run:** the latest `init_time` with a row after its 09:00 UTC native origin.
5. **`wind_forecaster.inputs.build_inputs` builds the inputs.** In order:
   1. `forecaster_common.nwp_ens_processing.upsample_members` interpolates each member to half-hours. **Decision 1 (marked, see below):** the wind u and v components use PCHIP through the member's non-null native stamps, evaluated at each half-hour's end label, through a new wind-only parameter of the upsampler. Temperature stays linear. A member with fewer than 3 non-null stamps cannot be fitted by the reference's PCHIP (it raises an `IndexError` on 2 stamps): with 2 stamps the member is interpolated linearly, as SciPy's PCHIP does, and with fewer than 2 its components are null and the half-hour is uncovered, so it takes climatology. The upsampler's PCHIP path must never raise on an incomplete run.
   2. Per member, in float64, the code derives `speed10` and `speed100` as `hypot(u, v)`, the 100 m bearing as `(atan2(u, v) · 180/π + 180) mod 360`, and its sine and cosine. Deriving per member before summarising matters, because averaging the components first moves wind speed by up to 4.2 m/s (the finding recorded in `nwp_ens_processing`'s docstring).
   3. `summarise_members` takes the mean and the population standard deviation (ddof 0) over the members present of `speed10`, `speed100`, `dir_sin`, `dir_cos`, and `temp`.
   4. The network lead is the half-hour's end label minus the run's `init_time` minus 9 hours, so for the 12:00 UTC origin the 12:30 half-hour has lead 3.5 and the last half-hour (11:30 UTC 14 days later) has lead 338.5. `lead_sin_24h`, `lead_cos_24h`, and `lead_hours_over_100` follow, and the farm columns are one-hot from `farms.json`.

   The rows come from a grid built independently of the ENS rows: every farm times every half-hour end label in the forecast window (671 per farm). The summary is left-joined onto it, so a stale run, a truncated run, or no run at all still gives all 2,013 rows. `covered` is true where the network lead is at most 338.5 hours (that is, the lead from the 00Z run is at most 347.5 hours) and every input column is finite.
6. **`wind_forecaster.forecast.network_quantiles` runs the network on covered rows.** For each seed: standardise in float64 (floor of 1e-6 on the standard deviation), cast to float32, forward pass (two GELU layers, 9 outputs), then `mixture_quantiles` with the new `std_scale` argument set to `k`, which reads the 13 levels by bisection and returns offsets that the code adds to the standardiser's `constant`. Each seed's quantiles are clamped to 0 to `quantile_cap` and sorted. The seeds are averaged level by level, clamped and sorted again, and multiplied by each farm's `capacity_scale_mw`.
7. **`wind_forecaster.forecast.assemble` puts every half-hour in one quantile frame.** Covered rows take the network's megawatts. Uncovered rows take the farm's climatology row for the month and half-hour of day of the UTC end label, clipped to 0 and to `quantile_cap` times `capacity_scale_mw`, and sorted. Wind has no night rule.
8. **The asset writes the forecast.** `contract_rows` keeps valid times strictly after the 12:00 UTC origin: 671 rows per farm, 2,013 in all. Each row carries `experiment_name="wind_farm_forecaster"`, `power_fcst_model_name="wind_forecaster"`, `power_fcst_model_version=model_release`, `fold_id="live"`, and `nwp_init_time` set to the weather run (null when no usable run exists). `write_forecast` replaces that `power_fcst_init_time`'s rows under `(experiment_name, "live")` in one Delta commit, retried on a passing storage fault. For today's partition only, the asset then checks in to the Sentry cron monitor `live-wind-forecasts`.
9. **The run's metadata** records `nwp_init_time`, `power_fcst_init_time`, `n_rows`, `n_time_series`, `model_release`, `research_commit`, `refit_month`, and `n_climatology_rows`.

#### The main branches off the happy path

- **The day's run is missing, and an older run is usable.** The freshest usable run up to 13 days old provides the weather. Its leads pass 347.5 hours for the last k days of the forecast, where k is the run's age in days, so those half-hours come from the climatology table. The asset reports `day_run_missing`. The sensor `rerun_live_wind_forecasts_on_the_day_run` reruns today's partition once `ecmwf_ens` materialises the day's run.
- **No run in the 14 runs read is usable.** Every half-hour comes from the climatology table, `nwp_init_time` is null, and `day_run_missing` says "no usable run". The forecast is still written and still checks in (the rule that production degrades rather than skipping the day).
- **A backfill** reads runs up to its own day, sends no check-in, and does not retry a run more than 36 hours old (the shared helpers' behaviour).
- **The bundle is stale:** the day's run falls 2 or more months after the refit month, or 1 month after it and past the 7th. The asset forecasts with the old bundle and reports `bundle_stale`.

#### The main error-handling paths

- **The day's run is incomplete** (fewer than 51 members, a missing stamp, a short run, a missing cell, or a non-finite value, judged by `describe_run_faults`). The upsampler runs non-strict, the summary uses the members present, and any half-hour left with a non-finite input is uncovered and takes climatology. The asset reports `day_run_incomplete`.
- **A passing storage fault** in a read or the write is retried by `retry_transient_io`, every 30 minutes, 8 times in all.
- **A bug in a warning report** is caught by `guarded`, so the forecast is still written, and the bug reaches Sentry with its stack trace.
- **Raises** (reaching Sentry as `run_failed`): a missing bundle, an unknown format version, component kind, or quantile level, a partition before the refit time, and output that fails the `PowerForecast` contract. All four are our own deployment faults or bugs.

**Degradation rules, not model switching.** One wind neural network produces every covered half-hour on every row, with the same seeds and the same read-out. The climatology fallback is the inherent-stability rule that production writes a forecast where the network has no weather to read. It applies only to half-hours no weather run within the trained lead covers, and every such row is counted, reported, and recorded through `nwp_init_time`. The rule does not choose between models on the forecast's inputs.

### Decision 1 (marked): PCHIP interpolation of the wind components

The maintainer confirmed on 2026-12-15 that wind uses PCHIP in v1.0, although research's pre-registered contrast of PCHIP against linear interpolation missed its "no worse than linear" condition (+0.0025 points of capacity, interval −0.0001 to +0.0054, against a +0.001 limit). The bundle's fixtures and `reference_check.py` assume PCHIP. The plan therefore adds a wind-only parameter to `_upsample_nwp_to_half_hourly` (and passes it through `upsample_members`), named `pchip_wind_components` with default `False`, so demand and solar behave as today. If the decision reverses, research must re-export, because the networks were fitted on PCHIP inputs. Issue 1743 tracks the same change for v1.1 in other forecasters.

### What changes, file by file

- **`packages/wind_forecaster/`** (new, modelled on `packages/solar_forecaster/`): `pyproject.toml`, `README.md`, and `src/wind_forecaster/`:
  - `__init__.py`: `MODEL_NAME = "wind_forecaster"`.
  - `bundle.py`: `WindBundle` and `load_bundle`, with the checks of step 2.
  - `inputs.py`: `build_inputs` and `InputMatrix` (step 5).
  - `forecast.py`: `network_quantiles` and `assemble` (steps 6 and 7).
- **`packages/forecaster_common/src/forecaster_common/mixture_quantiles.py`:** add keyword `std_scale: float = 1.0`, which multiplies each component's standard deviation after the clamp. Solar's calls are unchanged.
- **`packages/forecaster_common/src/forecaster_common/nwp_ens_processing.py` and `packages/ml_core/src/ml_core/features/_nwp.py`:** add the wind-only PCHIP parameter (Decision 1).
- **`packages/contracts/src/contracts/settings.py`:** add `wind_bundle_path`, defaulting to `<local_artifacts_path>/wind_bundle` as `solar_bundle_path` does.
- **`src/nged_substation_forecast/defs/wind_forecast_assets.py`** (new): `live_wind_forecasts`, `choose_weather_run`, `contract_rows`, and three degradation reports, `day_run_missing`, `day_run_incomplete`, and `bundle_stale`, copied in shape from `solar_forecast_assets.py`. Solar's fourth report, `climatology_rows`, is not copied: wind has no night rule, and `day_run_incomplete` already names the faults that leave a half-hour uncovered. The run metadata's `n_climatology_rows` still counts those half-hours.
- **`src/nged_substation_forecast/defs/schedules.py`, `definitions.py`, `_sentry.py`:** `live_wind_forecasts_job`, `live_wind_forecasts_schedule` (12:00 UTC), `rerun_live_wind_forecasts_on_the_day_run`, `WIND_FORECAST_MONITOR_SLUG = "live-wind-forecasts"`, and `WIND_FORECAST_DEGRADED_FINGERPRINT`.
- **Image and deploy scripts:** `Dockerfile` (a third named build context `wind_bundle`, copied to `/app/wind_bundle`, with `WIND_BUNDLE_PATH`), `scripts/deploy/verify_bundle.py` (the wind kind and loader), `scripts/deploy/_image_tag.sh` (the tag becomes `<commit>-d<n>-s<n>-w<n>`), `scripts/deploy/build_and_verify_image.sh` and `scripts/deploy/push_and_deploy_image.sh` (three bundle arguments, and the same tag from both scripts), and the root `pyproject.toml` (the `wind_forecaster` dependency and `[tool.uv.sources]` entry; the workspace members glob `packages/*` already covers the package).
- **Existing tests that change:** `tests/test_asset_layer_tags.py` (the exact set of production assets gains `live_wind_forecasts`), `tests/test_sentry.py` (the crontab drift guard and the failure hook on every scheduled job gain the wind schedule and job; neither fails if left out, so omission would silently leave the wind job unguarded), `tests/test_image_tag.py` (the three-part tag), and `tests/test_verify_bundle.py` (wind kind and loader cases). The `_sentry.py` comment on `FORECAST_MONITOR_CONFIG` names the schedules and gains wind.
- **`tests/test_wind_forecast_assets.py`, `tests/test_wind_forecaster_golden.py`, `tests/_wind_bundle_test_data.py`, `packages/wind_forecaster/tests/`** (new).
- **`docs/live_service/operations.md`:** a "The daily wind forecast" section, "Installing a new wind bundle", a released wind bundles table with the first row (release 0, refit 2026-12, experiment 811, research commit `6717f7eb`), and wind in "Backfilling a missed partition".

### Reuse of existing code

- **Reused unchanged:** `defs/_live_forecast.py` (`partition_nwp_init_time`, `read_native_nwp`, `describe_run_faults`, `guarded`, `bundle_is_stale`, `report_stale_bundle`, `refuse_a_forecast_before_the_refit_time`, `retry_transient_io`, `write_forecast`), `forecaster_common.nwp_ens_processing.summarise_members`, and `contracts.common.DELIVERY_QUANTILES`.
- **Reused with one widened argument:** `mixture_quantiles` (`std_scale`) and the upsampler (`pchip_wind_components`).
- **Searched, found, and not reused:** `weather_utils.wind.wind_feature_expressions` has the same `hypot` and bearing formulas, and the demand package derives wind speed per member in `ens_summary.py` for its own columns. Neither is reused: both cast to Float32, but the wind read-out derives in float64 (the reference's arithmetic), and widening them would touch the demand and training paths.
- **Duplicated deliberately:** the bundle loader's checks and the asset's degradation reports follow solar's. See the open question below.

### Design-philosophy check

The asset runs in production, so it degrades rather than raising on absent or stale input, and records the degradation on the row through `nwp_init_time` (inherent-stability rules: degrade, widen, record). Degradation is measured in missed ENS runs, not hours. Every report is `WARN`-level and runs under `guarded`, so a warning cannot raise. The Sentry events carry `degraded_asset=live_wind_forecasts` and name the run and the series. It serves H1 (a service that mostly runs itself) for the wind farms. The widening constant `k` of 1.2 is part of the single network's read-out, applied on every row, so it is not model switching.

## Tests

For each new test, the assertion that fails on `main` today (every one fails on `main`, because the package, the asset, the parameters, and the settings field do not exist):

- **Golden test (`tests/test_wind_forecaster_golden.py`, skipped without the private fixtures):** it calls the package functions, not the asset, because three of the four fixture origins (2026-10-25, 2026-11-06, 2026-11-28) fall before `refit_time_utc`. For each origin it compares the half-hourly members (2e-4), the summaries (2e-5), each seed's raw outputs, the quantiles before and after the clamp, and the contract megawatts with the tolerances `reference_check.py` states (`HALF_HOUR_TOLERANCE`, `SUMMARY_TOLERANCE`, `RAW_TOLERANCE`, `QUANTILE_TOLERANCE`, `CONTRACT_TOLERANCE_MW`). Differences from solar's golden test: the fixtures hold 672 rows per farm including the origin row, which the test drops before comparing with the 671 rows; `outputs_contract` has no `nwp_init_time` column, so the run comes from `ens_native.init_time`; the standardised inputs are compared by standardising the fixture's own `raw__` columns, because production's summaries are Float32 and cannot match at the reference's 1e-9. The research worker's check found the strict quantile tolerance achievable with Float32 summaries. The coordinator and research manager are told before any tolerance changes.
- **Convention tests that run in CI without private fixtures:** `std_scale` is applied after the log standard-deviation clamp (a row whose log standard deviation lies beyond the upper clamp of 1 distinguishes it from scaling before the clamp); the farm one-hot columns follow `farms.json`'s `input_column` for each `time_series_id` (the file is not in `time_series_id` order); post-processing is per-seed clamp and sort, then the seed mean, then clamp and sort again; the read-out centre `constant` is added in float64 with no float32 round trip; the seed count is checked against `manifest.seeds`, not hard-coded; and a PCHIP oracle (SciPy's `PchipInterpolator`, as a test-only dependency) covers the change from 3-hourly to 6-hourly stamps at 144 hours and both edge slopes. A synthetic bundle whose arithmetic the vendored pure functions of `reference_check.py` reproduce serves as the oracle for the whole path.
- **PCHIP degradation:** a member with 2 non-null stamps is interpolated linearly, a member with fewer than 2 gives null components and an uncovered half-hour, and neither raises.
- **`mixture_quantiles` with `std_scale`:** `std_scale=1.2` equals the same read-out with each standard deviation multiplied by 1.2; `std_scale=1.0` equals today's output (guards solar).
- **Wind-only PCHIP:** with `pchip_wind_components=True`, a hand-built u series is evaluated at half-hours to match the SciPy oracle and differs from linear; with `False`, the output equals today's, and non-wind columns are identical under both settings.
- **Bundle loader:** rejects a wrong format version, kind, quantile level, seed count (against `manifest.seeds`), layer width, and a climatology table with a missing cell (each `ValueError`).
- **Inputs:** the lead is end label minus init minus 9 hours (first 3.5, last 338.5); a one-day-old run leaves the last 24 hours uncovered; no run gives 671 uncovered rows per farm.
- **Assemble:** an uncovered row equals the clipped, sorted climatology row; covered rows are sorted and not above `quantile_cap` times the scale.
- **Asset (`tests/test_wind_forecast_assets.py`, moto S3 and a temporary Delta store as in solar's):** a normal day writes 2,013 rows with the right names and `model_release`; a missing day's run writes with `day_run_missing` reported; no run writes all climatology with a null `nwp_init_time`; a partition before the refit time raises `Failure`; a stale bundle reports `bundle_stale`; a report that raises does not stop the write.

## Docs to update

`docs/live_service/operations.md` (the new section, the installing steps, the released wind bundles table, the image tag format, backfilling, and the list of assets at the top); `docs/live_service/aws.md` (the build and push arguments, the tag, and the image paths); `docs/live_service/sentry.md` (the monitors); `docs/architecture/production-deployment.md` (assets, degradations, monitors) and `docs/architecture/overview.md`; the live-service roadmap page's wind status; `packages/wind_forecaster/README.md`; CLAUDE.md's package table and asset list (CLAUDE.md lists five production assets and omits `live_solar_forecasts` and `solar_forecaster`, so the edit adds both solar and wind, making wind the seventh production asset); and ship-time triage for issue 1733 (promote the surviving decisions, delete any wind "Implementation details" section).

## Verification commands

```bash
uv run ruff check . && uv run ruff format --check . && uv run ty check
uv run pytest
uv run pytest tests/test_wind_forecaster_golden.py   # with DATA_PATH_INTERNAL set to a folder that holds the fixtures' dates
uv run pymarkdown scan -r docs README.md CLAUDE.md packages/*/README.md
uv run pydoclint --config=pyproject.toml .
uv run mkdocs build --strict   # and the docs-link checker, then read the rendered operations page
python data/ml-experiments/00811-wind-v1-bundle-refit-2026-12/bundle/2026-12/reference_check.py data/ml-experiments/00811-wind-v1-bundle-refit-2026-12/bundle/2026-12
uv run python scripts/deploy/verify_bundle.py <wind-bundle> --kind <wind kind>   # the verify step alone; the full image build runs in CI
```

## Risks and open questions

1. **Duplicate or share the bundle loader with solar? Recommendation: duplicate for now.** Solar's `bundle.py` is 472 lines, mostly checks specific to its two stages, physics constants, and calibrator. Wind's bundle is a single stage with a different layout, so a shared loader needs an abstraction fitted to two callers. Sharing would touch the live solar path. If a third forecaster (a PCHIP wind forecaster for v1.1, or the GB national demand work) wants the same checks, extract a shared helper then.
2. **Half-hour labelling of the PCHIP evaluation.** `reference_check.py` evaluates PCHIP at each half-hour's end label through the member's native stamps. The existing linear path already evaluates its point values at the grid's timestamps, which are the end labels, so the new parameter changes the interpolant and not the grid. The long-wave midpoint convention is radiation-only. The golden test on `ens_halfhourly` pins the result, and a gap above tolerance goes to the research manager before any tolerance changes.
3. **Climatology beyond the covered lead.** The bundle's climatology covers the run's last day plus one stale day (to 371.5 hours); production's fallback reads the table for any uncovered half-hour, up to 13 days stale, as solar does. The table has all 576 cells, so the lookup always succeeds. Research should say whether a table fitted for every month and half-hour (not only the fixture origins) is acceptable at long staleness. Recommendation: accept, since the rule is "degrade, not raise".
4. **Where `std_scale` and the PCHIP parameter live.** Both widen shared code. Recommendation: widen in place, keep defaults that preserve demand and solar, and guard that with the tests above. The alternative is to copy the read-out into `wind_forecaster`, which duplicates the bisection.
5. **Issue 1725 moves the upsampler to `weather_utils`.** The maintainer decided on 2026-12-15 that this PR adds the parameter to the existing upsampler and leaves the move to issue 1725. Whichever PR lands second rebases onto the first.
7. **PCHIP in the shared upsampler or local to `wind_forecaster`.** The simplicity reviewer's alternative: copy `reference_check.py`'s 35-line numpy PCHIP into `wind_forecaster/inputs.py`, run `upsample_members` for temperature only, and leave the shared upsampler untouched. It removes a change to the demand and solar path and the conflict with issue 1725, at the price of duplicating per-member grid logic that issue 1743 or 1752 later promotes to shared code. The plan follows the maintainer's 2026-12-15 decision (shared parameter). Recommendation: keep that decision, unless the golden test shows the shared upsampler's grid logic cannot reproduce the end-label convention without a wider change, in which case switch to the local version.
6. **Image tag and verify script.** The tag grows to name three bundles, and `_image_tag.sh`, both deploy scripts, `aws.md`, and the tag tests change together. Recommendation: extend the tag as `-w<wind model_release>`, matching `-d` and `-s`.

## Review log

### Correctness review (Opus)

- **Accepted, a blocker: the manifest lacks `components.wind_s.kind`, `libraries_not_applicable`, and `research_git.commit`** (risk 8). Verified against the manifest: it has none of the three keys, and `research_git` is a string. A re-export is requested from research.
- **Accepted: the image-tag change touches `_image_tag.sh`, `push_and_deploy_image.sh`, `aws.md`, and the tag tests,** and `test_asset_layer_tags.py`, `test_sentry.py`, and further docs pages need wind. The file-by-file and docs sections now list them.
- **Accepted: the search claim was wrong.** `weather_utils.wind.wind_feature_expressions` exists. The reuse section now says why it is not reused.
- **Accepted: the PCHIP path could fail closed on a member with fewer than 3 stamps.** The walk through now specifies linear for 2 stamps and null for fewer, with tests.
- **Accepted: the golden test cannot be copied from solar unchanged** (origin row, no `nwp_init_time` column, tolerances, Float32 summaries, origins before the refit time). The tests section now says what differs.
- **Accepted: convention tests that run in CI** (`std_scale` after the clamp, farm one-hot order, post-processing order, float64 centre, seed count from `manifest.seeds`, a PCHIP oracle).
- **Accepted: staleness.** CLAUDE.md omits the solar asset and package, so wind is the seventh production asset, risks are renumbered, the image has three bundle contexts not four, and `build_and_verify_image.sh` has no dry-run mode.
- **Accepted: risk 2's end-label blocker is not real.** The existing linear path already evaluates at the grid's timestamps, which are the end labels. Risk 7's fallback condition is therefore moot but kept as the maintainer's alternative.

### Simplicity review (Sonnet)

- **Accepted: drop solar's fourth degradation report, `climatology_rows`.** The report's job is covered by `day_run_incomplete` plus the `n_climatology_rows` metadata field. The file-by-file section now says so.
- **Rejected, and raised as risk 7: keep the PCHIP evaluation inside `wind_forecaster` instead of adding `pchip_wind_components` to the shared upsampler.** The reviewer argued that the shared parameter adds a third interpolation mode to a function the demand and solar paths reach, and conflicts with issue 1725. Rejected because the maintainer decided on 2026-12-15 that the wind PR adds the parameter to the existing upsampler, and issue 1752 will want the same PCHIP in every forecaster that reads wind. The decision stays the maintainer's, so risk 7 states the alternative.
- **Rejected: remove `std_scale`.** The reviewer agrees: the widening must follow the log standard-deviation clamp, so one line with default 1.0 is cheaper than a second bisection.
- **Rejected: share solar's bundle loader, replace torch with the numpy reference, fold wind into `solar_forecaster`, or skip the wind schedule and sensor.** The reviewer found each costs more than it saves, and agreed with the plan.
8. **Resolved: the exported manifest had the wrong shape for production's checks.** Research re-exported it on 2026-12-15 (manifest SHA-256 `dde3b44b…`, `components.wind_s.kind` `"wind_farm_nn_v1"`, `libraries_not_applicable` `["holidays", "pvlib"]`, `research_git.commit` `6717f7eb…`, the other 50 files unchanged). The text below records the original fault. The wind `manifest.json` has no `components` block with a `kind`, no `shared_files`, no `libraries_not_applicable`, and a plain-string `research_git` where solar's has `{"commit": ...}`. `verify_bundle.py` reads the kind and the library lists, so it reports faults on this bundle, and the image build fails. Recommendation: ask research to re-export with `components.wind_s.kind` (for example `"wind_farm_nn_v1"`, the name production's loader checks), `libraries_not_applicable: ["holidays", "pvlib"]`, `research_git.commit`, and new SHA-256 hashes, before implementation starts. The alternative, wind-specific parsing in `verify_bundle.py` and the loader, makes the production checks accept two manifest shapes.
9. **Climatology clipping.** The reference clips climatology at 0 only. The plan's extra clip to `quantile_cap` times the scale and the sort are no-ops on this bundle (the table's maximum is below the cap, and its minimum, −0.089 for one farm, is clipped at 0). The plan keeps them, as solar does, as protection against a later bundle. The month and half-hour key follows solar's `(hour · 2 + minute // 30 − 1) % 48`, from the UTC end label.
10. **Climatology rows inside a stale run carry that run's `nwp_init_time`,** so a reader identifies them only by lead. Solar inherits the same limitation, and the plan keeps it.
