# Plan: serve the wind forecast for the three metered wind farms (issue 1768)

**The problem.** The live service forecasts the 16 Primaries and the six metered solar farms. NGED also needs a 14-day probabilistic forecast for the three metered wind farms, `time_series_id` 4, 5, and 6. Production has no code that builds the wind neural network's inputs, runs it, or writes its forecast.

**The solution.** A new package, `wind_forecaster`, serves the wind bundle that research exports in experiment 818, the release bundle of arm A of experiment 814. That wind neural network is trained with missing weather: where the ECMWF ensemble (ENS) weather is missing, the 10 weather inputs take a fixed fill value and missing-weather indicator inputs are set. One network therefore forecasts every half-hour, and the service needs no climatology fallback. The package satisfies `forecaster_common.served.ServedForecaster`, so one `LiveForecaster` entry in `defs/forecasters.py` gives the Dagster asset `live_wind_forecasts`, its job, schedule, rerun sensor, and Sentry monitor, with no asset module of its own. The package reads 20 seeds of a three-Gaussian mixture, reads NGED's 13 delivery quantiles off each seed, and averages the seeds. Golden tests compare every stage with the bundle's fixtures.

**Order of work.** [PR #1779 (Add std_scale to mixture_quantiles and wind-only PCHIP to the ENS upsampler)](https://github.com/openclimatefix/nged-substation-forecast/pull/1779) holds the two shared-code changes the package needs (a plain-number `std_scale` after the log-standard-deviation clamp, and the `pchip_wind_components` parameter) and is already open. The package, the registry entry, and the deploy lists follow in this PR once the maintainer approves this plan and research exports a provisional arm A bundle.

This plan follows [`.claude/skills/port-research-model/SKILL.md`](https://github.com/openclimatefix/nged-substation-forecast/blob/main/.claude/skills/port-research-model/SKILL.md) (PR 1773, merged), section by section, and follows the design that issue 1766's harmonisation put on `main`. Solar's `packages/solar_forecaster` is the nearest model.

## Verdict, size, and departures

**Verdict: worth implementing, as the maintainer and coordinator agreed on 2026-12-14 to 2026-12-16.** The maintainer chose raw-power training with no idle mask, one wind neural network for every case with no switching between models, PCHIP interpolation of the wind components, and (on 2026-12-16) arm A of experiment 814 as the released wind model.

**Size: complex.** The five triggers:

- **What gets stored:** yes. New rows in `power_forecasts` under a new `experiment_name`, and a third bundle in the image.
- **The production serving path:** yes. A new deployed forecaster with a Dagster asset, schedule, sensor, and Sentry monitor, though the registry builds them.
- **A degradation rule:** yes. Missing weather degrades into the network's trained missing-weather path, and the PCHIP path must degrade rather than raise on an incomplete member.
- **More than one defensible design:** yes. The bundle kind's name (risk 1), where the wind-component names live (risk 5), and the lead input of a masked row (risk 3) are three examples.
- **Callers that cannot be named without searching:** yes for the two shared functions PR 1779 widens, which the demand and solar forecasts reach.

**Reviews:** the plan reviews of earlier versions of this plan are in the review log. An Opus review of this version follows before the maintainer is asked to approve it.

**Departures from issue 1733's TODO list:**

- **The bundle is the one research exports for experiment 818:** one network over all three farms (pooled, one-hot farm input), no calibrator stage, a widening factor per row kind (full weather or masked), and a cap of 1.025 times `capacity_scale_mw`.
- **No climatology fallback for missing weather; a power-climatology table only for leads beyond 347.5 hours of a stale run.** The maintainer chose a network trained with missing weather so that production needs no fallback table for missing weather (issue 1776).
- **The per-refit scale lives in the bundle's `farms.json`** (`capacity_scale_mw`).
- **Training is on raw power with no idle mask.** Experiment 784 found no gain from masking.

## Solution

### The bundle

**The release bundle does not exist yet.** Research builds it in experiment 818, with `components.wind_s.kind` `"wind_farm_nn_v2"` because the input list and fill rule differ from experiment 811's bundle, kind `"wind_farm_nn_v1"`, which production will not serve. Research fixes the format early and sends a provisional bundle. What is known (research's message of 2026-12-16 and `docs/ml-experiments/00818-wind-arm-a-release-bundle-2026-12/result.md` in the research repository):

- **Inputs** (`columns.json`, research's message of 2026-12-16): the experiment 666 design (10 weather summaries, three lead columns, three farm one-hot columns), then one `masked` column (1.0 or 0.0). `columns.json` also holds `fill_values` (10 numbers, in the order of `weather_columns`) and a `fill_rule`. On a masked row, summary i takes `fill_values[i]`. The lead columns and farm one-hot columns are never masked. `masked` and the filled summaries are standardised with `standardisers.json` after the fill. The loader reads all of this from the files.
- **A masked row** is any (farm, valid time, run) whose 10 summaries do not come from the full ensemble: an absent run, a lead past the run's last step, or a missing member or cell. From the first missing step of a run, every later row of that run is masked. For an older-run fallback, the lead columns are measured from the run actually used. Research has not tested the calibration of stale-run rows.
- **A power-climatology table** under `components/wind_s/climatology/` is kept only for leads 347.5 to 371.5 hours of a run a day old, as in experiment 811's bundle. It is not a fallback for missing weather (risk 8).
- **Widening:** `config.json` holds `k_full_weather` (1.20) and `k_masked` (chosen on development refits, not yet known). `k_masked` applies to every row whose `masked` column is 1.0, including rows past a cut-off. `run` calls `mixture_quantiles` once for the masked rows and once for the others, each with a plain-number `std_scale` (PR 1779).
- **Manifest:** `shared_files` (`config` and `farms`), `components.wind_s.kind`, `libraries_not_applicable` `["holidays", "pvlib"]`, `research_git.commit`, `library_versions` (torch 2.15.0), per-file SHA-256 hashes, and `components.wind_s.missing_weather`. `read_bundle_header` raises `ValueError` for a `refit_time_utc` with no offset, a non-zero offset, a non-ISO string, or a non-string, and `verify_bundle.py` reports it as one `[FAIL]` line (PR 1780).
- **Read-out constants** carry over from experiment 811's bundle: 3 mixture components, log standard-deviation clamp −6 to 1, 40 bisection steps, half-width 2, the standardisers' `constant` as the centre, and `quantile_cap` 1.025.

The provisional bundle for the shape of the arithmetic is the copy of experiment 811's bundle at `data/ml-experiments/00817-bundle-library-pins-2026-12/wind/2026-12` (manifest SHA-256 `58b5ac7a…`), which `reference_check.py` there specifies. Its fixtures carry real farm series, so they stay in the private data folder and never enter git.

### Walk through

#### The happy path

1. **The registry builds the asset.** The `LiveForecaster` entry `wind_farm` (asset `live_wind_forecasts`, experiment `wind_farm_forecaster`, dependency `ecmwf_ens`) gives the asset through `live_forecast_asset`, the job, the 12:00 UTC schedule, the rerun sensor that `defs/schedules.py` builds from the entry, and the Sentry monitor `live-wind-forecasts`.
2. **The generic asset loads the bundle and guards the refit time.** `forecast_partition` calls the entry's `load_served`, which is `wind_forecaster.serving.load_served`. That calls `wind_forecaster.bundle.load_bundle`, which reads the header with `forecaster_common.bundle.read_bundle_header(path, kind=KIND)`, checks the 13 quantile levels with `check_quantile_levels`, every recipe constant with `check`, the layer widths against the column count in `columns.json`, and the seed count against `manifest.seeds`. A wrong value raises `ValueError`, which is our deployment fault. The asset then refuses a partition whose 12:00 UTC origin is before `refit_time_utc`.
3. **The asset reads the weather.** `ServedWindFarms.weather` returns `WeatherNeeds(columns=("wind_u_10m", "wind_v_10m", "wind_u_100m", "wind_v_100m", "temperature_2m"), cells=the farms' H3 cells, oldest_run_days=13, fallback=<the fill rule's noun phrase>)`. The asset reads the `nwp` table with those needs, picks the freshest usable run with `forecaster_common.weather_run.choose_weather_run`, runs the `bundle_stale`, `day_run_missing`, and `day_run_incomplete` checks, and passes the rows to `prepare`.
4. **`prepare` builds the inputs eagerly, as solar does.** `ServedWindFarms.prepare` returns a `PreparedForecast` with empty `checks` (the asset already added the shared checks, so a package that returned them would report each twice), the metadata, `weather_init_time` set to the run used, and a `run` closure. The input matrix builds inside `prepare`, because wind reports no history-run check that a later build failure could pre-empt, so the skill's lazy, memoised build earns nothing here. `wind_forecaster.inputs.build_inputs`, in order:
   1. `forecaster_common.nwp_ens_processing.upsample_members(..., pchip_wind_components=True)` interpolates each member to half-hours. The wind u and v components use PCHIP through the member's non-null native stamps (PR 1779), and temperature stays linear.
   2. Per member, `weather_utils.wind.wind_feature_expressions("10m")` and `("100m")` derive `wind_speed_10m`, `wind_speed_100m`, and the 100 m bearing (Float32, as the stored ENS inputs already are, rounded to a 13-bit significand), and the code takes the sine and cosine of the bearing. Deriving per member before summarising matters, because averaging the components first moves wind speed by up to 4.24 m/s. The golden tests settle whether Float32 arithmetic is close enough (tolerance 5e-4 times `power_scale_mw`). If one fails because of Float32, the implementer reports the size of the gap to the maintainer and writes no local float64 copy.
   3. `summarise_members` takes the mean and the population standard deviation (ddof 0) over the members present of `speed10`, `speed100`, `dir_sin`, `dir_cos`, and `temp`.
   4. The rows come from a grid built independently of the ENS rows: every farm times every half-hour end label in the forecast window (671 per farm), left-joined to the summary, so a stale run, a truncated run, or no run still gives all 2,013 rows.
   5. A row is masked where the summaries do not come from the full ensemble (the 818 definition above). On a masked row the 10 summaries take `fill_values` and `masked` is 1.0; the first missing step masks every later row of that run. The network lead is the half-hour's end label minus the run's `init_time` minus 9 hours (first 3.5, last 338.5), measured from the run actually used, and is never masked. `lead_sin_24h`, `lead_cos_24h`, and `lead_hours_over_100` follow, and the farm columns are one-hot from `farms.json`'s `input_column`.
   6. A row whose lead from the run used exceeds the trained contract lead, 347.5 hours, is served from the power-climatology table (risk 8) and not masked, as the skill's trap says ("mask the input rows past a stale run's last lead as missing"). "Last lead" means 347.5 hours, not the run's native 360 hours, and `summarise_members` receives that horizon, as solar's `trained_lead_hours` does.
   7. A non-finite member value is set to null before summarising, because a NaN would otherwise pass through the mean into NaN quantiles that fail the `PowerForecast` validation. A gap inside a run is detected on the native stamps, before interpolation hides it (PCHIP and linear interpolation both bridge interior gaps), and every row from the first missing step onwards is masked. A missing member or cell masks the row.
5. **`run` runs the neural network.** `wind_forecaster.forecast.network_quantiles`, for each seed: standardise in float64 (floor of 1e-6 on the standard deviation), cast to float32, forward pass (two GELU layers, 9 outputs), then `mixture_quantiles` once on the unmasked rows with `std_scale=k_full_weather` and once on the masked rows with `std_scale=k_masked`, which reads the 13 levels by bisection. The code adds the offsets to the standardiser's `constant` in float64 with no float32 round trip, clamps each seed's quantiles to 0 to `quantile_cap` (with `clip`, which leaves NaN as NaN, so a broken forward pass reaches the `PowerForecast` validation), and sorts. The seeds are averaged level by level, clamped and sorted again, and multiplied by each farm's `capacity_scale_mw`. `run` returns a `ServedForecast` whose metadata includes `n_masked_rows`.
6. **The asset delivers the rows.** `forecaster_common.delivery.delivery_rows` applies the cap from `ServedWindFarms.sites` (`capacity_mw` is `capacity_scale_mw`, `unit` is `"MW"`, `max_fraction_of_capacity` is `quantile_cap`), keeps the 671 valid times strictly after the 12:00 UTC origin and before 14 days after it, and stamps `experiment_name="wind_farm_forecaster"`, `power_fcst_model_name="wind_forecaster"`, `power_fcst_model_version=model_release`, and `fold_id="live"`. The asset writes the rows and, for today's partition, checks in to `live-wind-forecasts`.

#### The main branches off the happy path

- **The day's run is missing, and an older run is usable.** The shared `day_run_missing` check reports it, and the forecast uses the freshest usable run within 13 days. The rows past that run's last lead are masked and run through the network. `WIND_DESCRIPTION` says so, because the shared message does not.
- **No run is usable.** Every row is masked, `nwp_init_time` is null, and the forecast is still written and checks in.
- **A backfill** reads runs up to its own day, sends no check-in, and does not retry a run more than 36 hours old (the generic asset's behaviour).
- **The bundle is stale.** The generic asset reports `bundle_stale` and forecasts with the old bundle.

#### The main error-handling paths

- **The day's run is incomplete** (fewer than 51 members, a missing stamp, a short run, a missing cell, or a non-finite value). The shared `day_run_incomplete` check names the faults, and the affected rows are masked and run through the network.
- **A passing storage fault** in a read or the write is retried by the generic asset's shared retry helper.
- **A bug in a check or in a callable metadata value** is caught by `guarded`, so the forecast is still written.
- **Raises:** a missing bundle, an unknown format version, component kind, or quantile level, a partition before the refit time, and output that fails the `PowerForecast` contract. All are our own deployment faults or bugs.

**Degradation rules, not model switching.** One wind neural network produces every half-hour on every row, with the same seeds and the same read-out. Masking is an input the network was trained on, and the widening factor is part of the read-out, so neither chooses between models.

### Decisions already made

- **PCHIP for the wind components (maintainer, 2026-12-15).** Research's pre-registered contrast of PCHIP against linear interpolation missed its "no worse than linear" condition (+0.0025 points of capacity, interval −0.0001 to +0.0054, against +0.001), and the maintainer kept PCHIP. The bundle's networks were fitted on PCHIP inputs, so a reversal needs a re-export. PR 1779 adds `pchip_wind_components`, default `False`, to the upsampler. Issue 1725 moves the upsampler later.
- **Arm A as the released model (maintainer, 2026-12-16).**

### What changes, file by file

PR 1779 (open) holds `forecaster_common/mixture_quantiles.py` (`std_scale`), `ml_core/features/_nwp.py` and `forecaster_common/nwp_ens_processing.py` (`pchip_wind_components`), the SciPy dev dependency, and `uv.lock`. This PR holds the rest.

- **Shared move (risk 5):** `WIND_COMPONENTS` and the wind-component set-up of the `upsample_members` call move from `solar_forecaster/inputs.py` and `substation_demand_forecaster/ens_summary.py` into `forecaster_common`, and both packages import them. The solar and demand golden tests stay green, and this is the only edit to those two packages.

- **`packages/wind_forecaster/`** (new, modelled on `packages/solar_forecaster/`): `pyproject.toml`, `README.md`, tests, and `src/wind_forecaster/`:
  - `__init__.py`: `MODEL_NAME = "wind_forecaster"`.
  - `bundle.py`: `KIND`, the recipe constants the code implements, `WindFarmBundle`, and `load_bundle`, which calls `read_bundle_header`, checks every constant with `check`, and reads every file once into a frozen dataclass. A missing key or file becomes `ValueError`.
  - `inputs.py`: `build_inputs` and `InputMatrix`.
  - `forecast.py`: `network_quantiles`.
  - `serving.py`: a frozen `ServedWindFarms` dataclass satisfying `ServedForecaster` (with `power_window` returning `None`, because the network has no power input), `weather_needs`, `prepare_forecast`, `run_forecast`, and `load_served`. The loader reads `farms.json` through `header.shared_files["farms"]`.
  - No `degradation.py`: no check is specific to the package, because the shared checks name every fault that masks a row, and `n_masked_rows` counts those rows.
- **`src/nged_substation_forecast/defs/forecasters.py`:** `WIND_DESCRIPTION` (the operator's account of the asset, rendered in the Dagster UI: what it reads and writes, when it runs, one bullet per degradation kind, and what raises) and one `LiveForecaster` entry (`name="wind_farm"`, `deps=("ecmwf_ens",)`).
- **Root `pyproject.toml`:** `wind_forecaster` in `[project] dependencies` and in `[tool.uv.sources]`, without which `defs/forecasters.py` cannot import the package in the image. `uv.lock` is regenerated.
- **The lists that enumerate bundles**, which nothing derives from the registry:
  - `ENTRIES` in `scripts/deploy/build_and_verify_image.sh`;
  - `image_tag` in `scripts/deploy/_image_tag.sh`, whose tag gains `-w<release>`, and the tag's description in the header of `scripts/deploy/push_and_deploy_image.sh` and in that script's error message that says "both bundles' releases";
  - the entry names in the `Dockerfile` comment, the `bundles_path` and `sentry_monitor_forecasts` descriptions in `packages/contracts/src/contracts/settings.py`, the docstring of `scripts/deploy/verify_bundle.py`, and `scripts/README.md`;
  - a grep of the whole repository for `solar_farm`, `live_solar_forecasts`, and `live-solar-forecasts` finds any other list.
- **Tests:**
  - `tests/_wind_farm_nn_v2_bundle_test_data.py`, a synthetic bundle writer added to `_WRITE_BUNDLE` in `tests/test_forecasters.py`;
  - `tests/test_wind_forecast_assets.py`, which runs the generic asset on the synthetic bundle and a tiny `nwp` table (the day's run, an older run, no run, and the refit refusal);
  - `live_wind_forecasts` in the production set of `tests/test_asset_layer_tags.py`, and `live-wind-forecasts` in `test_the_monitor_slugs_are_the_ones_sentry_already_watches` in `tests/test_forecasters.py`;
  - a third stub bundle in `_run` in `tests/test_build_and_verify_image.py` and in the hard-coded tuples and staged-tree assertions;
  - the wind bundle in `_bundles` in `tests/test_image_tag.py`, the four-part tag split, and a case for a wind refit changing the tag and a missing wind `model_release` exiting 2;
  - a case in `tests/test_verify_bundle.py` for the wind manifest's library fields (a synthetic wind bundle passes `main(root, "wind_farm")`, and fails as `solar_farm`);
  - `tests/test_wind_forecaster_golden.py`.
- **Docs and descriptions:** `docs/live_service/operations.md` ("The daily wind forecast", its degradation table, "Installing a new wind bundle", a released wind bundles table whose release-0 row this PR adds, "The schedules", and "Backfilling a missed partition"), `docs/live_service/aws.md`, `docs/live_service/sentry.md`, `docs/architecture/production-deployment.md`, `docs/architecture/overview.md`, `docs/design-philosophy/inherent-stability.md`, `docs/architecture/why-dagster-not-airflow.md`, `docs/roadmap/live-service.md`, `packages/wind_forecaster/README.md`, and `CLAUDE.md` (the assets list gains a wind bullet and its count rises from six to seven, "the last two" becomes "the last three", the packages table gains a `wind_forecaster` row, and the `forecaster_common` row's sentence about the planned wind forecaster is reworded), and the skill's names table, which names `wind_farm_nn_v1` for a wind port.

### Reuse of existing code

- **Reused unchanged:** `forecaster_common.bundle` (`read_bundle_header`, `check`, `check_quantile_levels`), `served`, `weather_run`, `delivery.delivery_rows`, `summarise_members`, the generic `live_forecast_asset`, `contracts.common.DELIVERY_QUANTILES`, and the registry.
- **Widened in PR 1779:** `mixture_quantiles` (`std_scale`) and the upsampler (`pchip_wind_components`).
- **Reused, not copied (maintainer's decision, relayed 2026-12-16):** `weather_utils.wind.wind_feature_expressions` for the per-member speed and bearing, so there is no third copy of the wind-feature code. The demand package's `ens_summary.py` and solar's `inputs.py` each carry their own copy of the same derivation; this PR leaves them alone unless the shared move below covers them.
- **Duplicated deliberately:** the weights, standardisers, and read-out checks in `bundle.py` follow the bundle's own layout.

### Design-philosophy check

The asset runs in production, so it degrades rather than raising on absent or stale input and records the degradation (inherent-stability rules: degrade, widen, record). Missing weather widens the band through `k_masked`, and the shared checks name the fault in Sentry. Degradation is measured in missed ENS runs. Every check runs under `guarded`, so a check cannot raise. It serves H1 (a service that mostly runs itself) for the wind farms.

## Tests

For each new test, the assertion that fails on `main` today (every one fails on `main`, because the package, the registry entry, and the parameters do not exist):

- **Golden test (`tests/test_wind_forecaster_golden.py`, skipped without the private fixtures):**
  - It calls the package functions, not the asset, for any fixture origin before `refit_time_utc`, which the asset refuses.
  - It holds a hard bound on every row, never a rule that skips rows above a tolerance: every quantile within the tolerance of `reference_check.py` (to be restated from the 818 bundle) on every row.
  - It drops the origin row (the fixtures hold 672 rows per farm, production writes 671), aligns on `valid_time` rather than by position, reads weather only up to the fixture's run, and compares the standardised inputs by standardising the fixture's own `raw__` columns, because production's summaries are Float32.
  - It drops `time_series_id` from `ens_native` so that the rows match what `read_native_nwp` returns.
  - It covers at least one origin with masked rows.
- **Convention tests that run in CI without private fixtures:** the farm one-hot columns follow `farms.json`'s `input_column` for each `time_series_id` (the file is not in `time_series_id` order); post-processing is per-seed clamp and sort, then the seed mean, then clamp and sort again; the centre `constant` is added in float64 with no float32 round trip; the seed count is checked against `manifest.seeds`; `k_masked` reaches masked rows only; a NaN forward pass leaves NaN quantiles (the `clip` forms); and a read-out test that perturbs one mixture component, not all of them. A synthetic bundle whose arithmetic the vendored pure functions of `reference_check.py` reproduce serves as the oracle for the whole path.
- **Inputs:** the lead is end label minus init minus 9 hours (first 3.5, last 338.5); a one-day-old run masks the rows past its last lead; no run masks every row and gives 671 rows per farm; a missing member masks the row; a missing cell masks the row; a non-finite value masks the row; a gap inside a run masks every later row of that run; a row past 347.5 hours masks.
- **Serving adapter:** `ServedWindFarms` satisfies `ServedForecaster`; `sites` carries `capacity_scale_mw`, `"MW"`, and the cap; `prepare` returns empty `checks`, so no check is reported twice; `run` returns sorted quantiles at the 13 levels with `n_masked_rows` in the metadata.
- **`tests/test_verify_bundle.py::test_an_unknown_entry_name_fails`** uses `"wind_farm"` as its unknown name and changes to another name once the entry exists.
- **Bundle loader:** rejects a wrong format version, kind, quantile level, seed count (against `manifest.seeds`), and layer width (each `ValueError`). The `refit_time_utc` rule is tested in the shared header reader, not here.
- **Registry and deploy:** the entry appears in `LIVE_FORECASTERS`; `test_the_script_and_the_tag_script_cover_exactly_the_registry_entries` passes with `wind_farm` in `ENTRIES`; the other tests above change as listed.

## Verification commands

```bash
uv run ruff check . && uv run ruff format --check . && uv run --all-packages ty check
uv run pytest
BUNDLES_PATH=<bundles-dir> uv run pytest tests/test_wind_forecaster_golden.py   # DATA_PATH_INTERNAL set to a folder that holds the fixtures' dates
uv run pymarkdown scan -r docs README.md CLAUDE.md packages/*/README.md
uv run pydoclint --config=pyproject.toml .
uv run mkdocs build --strict   # and the docs-link checker, then read the rendered operations page
uv run python scripts/deploy/verify_bundle.py <bundles-dir>/wind_farm wind_farm
```

Before the registry entry exists, the implementer calls `bundle_faults(path)` and `library_faults(path)` from `verify_bundle.py` directly. After the first production run: check the run's metadata in the Dagster UI, switch on the schedule and the rerun sensor (both start stopped), and set who Sentry tells about a missed check-in.

## Risks and open questions

1. **The bundle kind's name.** Research's manifest names the kind `wind_farm_nn_v2`, because the input list differs from experiment 811's bundle, which production never serves. The skill's solar pattern would give `wind_farm_nn_v1`. Recommendation: accept research's `wind_farm_nn_v2` and call the network "Wind farm neural net v2" in prose, so that the name cannot be confused with experiment 811's bundle. The kind, entry name `wind_farm`, asset `live_wind_forecasts`, `experiment_name` `wind_farm_forecaster`, and `model_name` `wind_forecaster` are settled with the maintainer before research exports the release bundle. The last two are stored on every row for good.
2. **No provisional bundle yet.** The loader and the golden test need a bundle of the new kind. Recommendation: ask research for a provisional arm A bundle as soon as the format is fixed, and do not merge until the golden test passes against the release bundle.
3. **Decided by the research manager (2026-12-16): no clamp.** Rows whose lead from the run used exceeds 347.5 hours are served from the power-climatology table (risk 8), not by the network, so the network never sees an untrained lead column. Research will build the fixtures on that rule.
4. **Mostly resolved by research (2026-12-16): what masks a row.** A missing member or cell masks the row, and the first missing step masks the rest of the run. The shared checks still count fewer than 51 members as incomplete, so the serving rule for a row with 50 members follows the bundle's `fill_rule` once it exists.
5. **Where the wind-component names and set-up live (decided with the maintainer, relayed 2026-12-16).** The wind port moves the shared pieces into `forecaster_common`/`weather_utils`: `WIND_COMPONENTS` (now defined in both solar's `inputs.py` and demand's `ens_summary.py`) and the wind-component set-up of the `upsample_members` call (the `source_columns` mapping and the `u, v` columns), with the solar and demand golden tests green. PR 1779 also adds `WIND_COMPONENT_COLUMNS` (all four components) in `ml_core/features/_nwp.py`; the move reconciles the three definitions into one. The wind package needs all four names.
6. **PCHIP in the shared upsampler or local to `wind_forecaster`.** The simplicity reviewer's alternative was to copy the 35-line numpy PCHIP into `wind_forecaster/inputs.py` and leave the shared upsampler untouched. The maintainer decided on 2026-12-15 for the shared parameter, which PR 1779 implements.
8. **Decided by the research manager (2026-12-16): keep the power-climatology table.** It serves leads 347.5 to 371.5 hours of a run a day old; the 818 bundle README will say those leads are untested for the network. The table is a degradation fallback for a stale run, not a second forecast model: the same rule serves every farm and the network still serves every other row. Still open: the table's file format and exactly how production looks rows up, which depend on the bundle. The plan adds a `climatology.py` module to `wind_forecaster`, a `climatology_rows` count in the metadata, and a convention test, modelled on solar's `climatology_rows` handling, once the format is known.
7. **`refit_time_utc` must carry an explicit UTC offset.** `read_bundle_header` now enforces this (PR 1780), and research writes `isoformat()` of a UTC-aware datetime, so the wind loader adds no check of its own.
9. **The shared `day_run_incomplete` message misdescribes wind.** It says the mean and spread are those of the members with a finite value, whereas wind masks the row. Recommendation: let `WeatherNeeds.fallback` supply the wind wording ("training-mean weather", from the `fill_values`), and check whether `weather_checks` already uses that field; if it does not, widen it in this PR. `WIND_DESCRIPTION` also states the rule.

## Review log

### Reviews of earlier versions of this plan

The first two reviews (Sonnet simplicity, Opus correctness) judged the version that wrote its own asset code, and a third Opus review judged the version rewritten around the harmonised design. Their accepted findings are in this plan: the manifest fields production reads (research fixed `kind`, `libraries_not_applicable`, `research_git.commit`, and `shared_files`), empty `checks` from `prepare`, the PCHIP degradation rules (now in PR 1779), the golden-test differences from solar's, the convention tests that run in CI, and the complete lists of tests and docs that change. The simplicity review's accepted finding, dropping solar's `climatology_rows` report, is superseded by the removal of the climatology fallback. Its rejected findings (share solar's loader, replace torch with the numpy reference, fold wind into `solar_forecaster`, move PCHIP into the wind package) stay rejected, the last one by the maintainer's decision of 2026-12-15.
