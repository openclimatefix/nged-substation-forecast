# Plan: serve the wind forecast for the three metered wind farms (issue 1768)

**The problem.** The live service forecasts the 16 Primaries and the six metered solar farms. NGED also needs a 14-day probabilistic forecast for the three metered wind farms, `time_series_id` 4, 5, and 6. Production has no code that builds the wind neural network's inputs, runs it, or writes its forecast.

**The solution.** A new package, `wind_forecaster`, loads the wind bundle that research experiment 811 exported. The package builds the neural network's 16 inputs from the `nwp` table, runs each of the bundle's 20 seeds, reads NGED's 13 delivery quantiles off each seed's three-Gaussian mixture, and averages the seeds. The package satisfies `forecaster_common.served.ServedForecaster`, so one new `LiveForecaster` entry in `defs/forecasters.py` gives the Dagster asset `live_wind_forecasts`, its job, schedule, rerun sensor, and Sentry monitor, with no asset module of its own. Deployment adds one registry entry name to the image scripts. Where no ENS run covers a half-hour, the forecast takes the bundle's climatology quantiles. Golden tests compare every stage with the bundle's fixtures.

This plan follows the design that issue 1766's harmonisation put on `main` (PRs 1775, 1777, and 1778): the shared bundle header reader, the `ServedForecaster` protocol, `forecaster_common.weather_run`, `forecaster_common.delivery.delivery_rows`, and the registry. Solar's `packages/solar_forecaster` is the nearest model.

## Verdict, size, and departures

**Verdict: worth implementing, as the maintainer and coordinator agreed on 2026-12-14 and 2026-12-15.** Research exported the bundle (experiment 811, `model_release` 0, research commit `6717f7eb`). The maintainer chose raw-power training with no idle mask, one wind neural network for every case with no switching between models, and PCHIP interpolation of the wind components for v1.0.

**Size: complex.** The five triggers:

- **What gets stored:** yes. New rows in `power_forecasts` under a new `experiment_name`, and a third bundle in the image.
- **The production serving path:** yes. A new deployed forecaster with a Dagster asset, schedule, sensor, and Sentry monitor, though the registry now builds them.
- **A degradation rule:** yes. A climatology fallback for half-hours beyond a stale run's last lead, and a PCHIP path that must degrade rather than raise on an incomplete member.
- **More than one defensible design:** yes. Where the wind-only PCHIP lives (risk 7) is one example.
- **Callers that cannot be named without searching:** yes for the two shared functions this plan widens, `forecaster_common.mixture_quantiles.mixture_quantiles` and `ml_core.features._nwp._upsample_nwp_to_half_hourly`.

**Reviews:** the two plan reviews of the earlier, pre-harmonisation version and an Opus review of this rewritten version are in the review log below.

**Departures from issue 1733's TODO list:**

- **The bundle is the one research exported:** one network over all three farms (pooled, one-hot farm input), no calibrator stage, a widening constant `k` of 1.2 in the read-out, and a cap of 1.025 times `capacity_scale_mw`.
- **The per-refit scale lives in the bundle's `farms.json`** (`capacity_scale_mw`).
- **Training is on raw power with no idle mask.** Experiment 784 found no gain from masking.

## Solution

### The bundle, as exported by research

`data/ml-experiments/00817-bundle-library-pins-2026-12/wind/2026-12`, a copy of experiment 811's bundle with a corrected manifest (format 2, 50 files; manifest SHA-256 `58b5ac7a…`):

- **`manifest.json`:** `model_release` 0, `refit_month` 2026-12, `refit_time_utc` 2026-12-01 00:00 UTC, `training_cutoff_utc` (exclusive, equal to the refit time), `components.wind_s.kind` `"wind_farm_nn_v1"`, `libraries_not_applicable` `["holidays", "pvlib"]`, `research_git.commit`, `library_versions` (torch 2.15.0), `widening_constant_k` 1.2, `quantile_cap` 1.025, `seeds`, per-file SHA-256 hashes, and the four fixture origins (windiest, calmest, clock change, stale run). Research re-exported the manifest on 2026-12-15 after this plan's first review found it lacked `kind`, `libraries_not_applicable`, and `research_git.commit`. The manifest then also gained `shared_files` (risk 8). The harmonisation's author reports that both earlier bundles failed `verify_bundle.py` on first export, so the implementation runs `verify_bundle.py <bundle> wind_farm` early.
- **`config.json`:** the shared constants (origins, lead rule, ENS stamps, PCHIP and summary definitions) and, under `components.wind_s`, the 13 quantile levels, the mixture read-out constants (3 components, log standard-deviation clamp −6 to 1, 40 bisection steps, half-width 2), `k`, and the cap.
- **`farms.json`:** per farm, `time_series_id`, `input_column` (the one-hot column name), latitude, longitude, `h3_cell`, and `capacity_scale_mw`.
- **`components/wind_s/`:** `columns.json` (16 columns: the 10 weather summaries, three lead columns, and the three farm columns), `standardisers.json` (mean, standard deviation, and the read-out's `constant`), `weights/seed100.npz` to `seed119.npz` (two GELU layers, 9 outputs), `weights_index.json`, and `climatology/<time_series_id>.parquet`.
- **`fixtures/wind_s/origin=<date>/`:** `ens_native`, `ens_halfhourly`, `input_matrix` (the covered rows only), `outputs_native`, and `outputs_contract` (with a `source` column, `model` or `climatology`). The fixtures carry real farm series, so they stay in the private data folder and never enter git.
- **`reference_check.py`:** the numpy-only specification of the arithmetic.

### Walk through

#### The happy path

1. **The registry builds the asset.** The `LiveForecaster` entry `wind_farm` (asset `live_wind_forecasts`, experiment `wind_farm_forecaster`, dependency `ecmwf_ens`) gives the asset through `live_forecast_asset`, the job, the 12:00 UTC schedule, and the rerun sensor that `defs/schedules.py` builds from the entry, and the Sentry monitor `live-wind-forecasts`.
2. **The generic asset loads the bundle and guards the refit time.** `forecast_partition` calls the entry's `load_served`, which is `wind_forecaster.serving.load_served`. That function calls `wind_forecaster.bundle.load_bundle`, which reads the header with `forecaster_common.bundle.read_bundle_header(path, kind="wind_farm_nn_v1")` (format version, one component, kind, release). It then checks the 13 quantile levels with `check_quantile_levels`, the first layer's width against the 16 columns, the head's width (9 outputs), the seed count against `manifest.seeds`, and each farm's climatology table for all 576 (month, half-hour) rows with finite values. A wrong value raises `ValueError`, which is our deployment fault. The asset then refuses a partition whose 12:00 UTC origin is before the bundle's `refit_time_utc`.
3. **The asset reads the weather.** `ServedWindFarms.weather` returns `WeatherNeeds(columns=("wind_u_10m", "wind_v_10m", "wind_u_100m", "wind_v_100m", "temperature_2m"), cells=the farms' H3 cells, oldest_run_days=13, fallback="the climatology table")`. The asset reads the `nwp` table with those needs, picks the freshest usable run with `forecaster_common.weather_run.choose_weather_run`, and passes the rows to `prepare`.
4. **`prepare` builds the inputs.** `ServedWindFarms.prepare` calls `wind_forecaster.inputs.build_inputs`. In order:
   1. `forecaster_common.nwp_ens_processing.upsample_members` interpolates each member to half-hours. **Decision 1 (marked, see below):** the wind u and v components use PCHIP through the member's non-null native stamps, evaluated at each half-hour's end label, through a new wind-only parameter of the upsampler. Temperature stays linear. A member with fewer than 3 non-null stamps cannot be fitted by the reference's PCHIP, which raises an `IndexError` on 2 stamps. With 2 stamps the member is interpolated linearly, as SciPy's PCHIP does. With fewer than 2 stamps its components are null, so the half-hour is uncovered and takes climatology. The upsampler's PCHIP path must never raise on an incomplete run. A grid point outside the range from the member's first to its last non-null stamp is null, not extrapolated, as the linear path leaves it. A member with exactly one non-null stamp gives null at every half-hour but that stamp's own, and a test pins this.
   2. Per member, in float64, the code derives `speed10` and `speed100` as `hypot(u, v)`, the 100 m bearing as `(atan2(u, v) · 180/π + 180) mod 360`, and its sine and cosine. Deriving per member before summarising matters, because averaging the components first moves wind speed by up to 4.2 m/s.
   3. `summarise_members` takes the mean and the population standard deviation (ddof 0) over the members present of `speed10`, `speed100`, `dir_sin`, `dir_cos`, and `temp`.
   4. The network lead is the half-hour's end label minus the run's `init_time` minus 9 hours, so for the 12:00 UTC origin the 12:30 half-hour has lead 3.5 and the last half-hour (11:30 UTC 14 days later) has lead 338.5. `lead_sin_24h`, `lead_cos_24h`, and `lead_hours_over_100` follow, and the farm columns are one-hot from `farms.json`'s `input_column`.

   The rows come from a grid built independently of the ENS rows: every farm times every half-hour end label in the forecast window (671 per farm). The summary is left-joined onto it, so a stale run, a truncated run, or no run at all still gives all 2,013 rows. `covered` is true where the network lead is at most 338.5 hours (the contract lead from the 00Z run is at most 347.5 hours) and every input column is finite.

   `prepare` returns a `PreparedForecast` whose `checks` and `metadata` are empty (the generic asset adds the shared `weather_checks`, `day_run_missing` and `day_run_incomplete`, before it calls `prepare`, so a package that returned them would report each twice), whose `weather_init_time` is the run used, and whose `run` closure holds the input matrix.
5. **`run` runs the neural network.** `wind_forecaster.forecast.network_quantiles`, for each seed: standardise in float64 (floor of 1e-6 on the standard deviation), cast to float32, forward pass (two GELU layers, 9 outputs), then `mixture_quantiles` with the new `std_scale` argument set to `k`, which reads the 13 levels by bisection. The code adds the offsets to the standardiser's `constant` in float64, with no float32 round trip, clamps each seed's quantiles to 0 to `quantile_cap`, and sorts. The seeds are averaged level by level, clamped and sorted again, and multiplied by each farm's `capacity_scale_mw`.
6. **`assemble` fills the uncovered half-hours.** Covered rows take the network's megawatts. Uncovered rows take the farm's climatology row for the month and half-hour of day of the UTC end label (key `(hour · 2 + minute // 30 − 1) % 48`), clipped at 0 and sorted. Wind has no night rule. `run` returns a `ServedForecast` whose metadata includes `n_climatology_rows`.
7. **The asset delivers the rows.** `forecaster_common.delivery.delivery_rows` applies the cap from `ServedWindFarms.sites` (`capacity_mw` is `capacity_scale_mw`, `unit` is `"MW"`, `max_fraction_of_capacity` is `quantile_cap`), keeps the 671 valid times strictly after the 12:00 UTC origin and before 14 days after it, and stamps `experiment_name="wind_farm_forecaster"`, `power_fcst_model_name="wind_forecaster"`, `power_fcst_model_version=model_release`, and `fold_id="live"`. The asset writes the rows and, for today's partition, checks in to `live-wind-forecasts`.

#### The main branches off the happy path

- **The day's run is missing, and an older run is usable.** The shared `day_run_missing` check reports it, and the forecast uses the freshest usable run within 13 days. That run's leads pass 347.5 hours for the last k days of the forecast, where k is the run's age in days, so those half-hours take climatology. The shared message does not say so, so `WIND_DESCRIPTION` states it, as solar's description does.
- **No run is usable.** Every half-hour takes climatology, `nwp_init_time` is null, and the forecast is still written and checks in.
- **A backfill** reads runs up to its own day, sends no check-in, and does not retry a run more than 36 hours old (the generic asset's behaviour).
- **The bundle is stale.** The generic asset reports `bundle_stale` and forecasts with the old bundle.

#### The main error-handling paths

- **The day's run is incomplete** (fewer than 51 members, a missing stamp, a short run, a missing cell, or a non-finite value). The shared `day_run_incomplete` check names the faults. The summary uses the members present, and any half-hour left with a non-finite input is uncovered and takes climatology.
- **A passing storage fault** in a read or the write is retried by the generic asset's shared retry helper.
- **A bug in a check** is caught by `guarded`, so the forecast is still written, and the bug reaches Sentry with its stack trace.
- **Raises:** a missing bundle, an unknown format version, component kind, or quantile level, a partition before the refit time, and output that fails the `PowerForecast` contract. All are our own deployment faults or bugs.

**Degradation rules, not model switching.** One wind neural network produces every covered half-hour on every row, with the same seeds and the same read-out. The climatology fallback is the inherent-stability rule that production writes a forecast where the network has no weather to read. It applies only to half-hours no weather run within the trained lead covers, and every such row is counted and recorded through `nwp_init_time` and `n_climatology_rows`. The rule does not choose between models on the forecast's inputs.

### Decision 1 (marked): PCHIP interpolation of the wind components

The maintainer confirmed on 2026-12-15 that wind uses PCHIP in v1.0, although research's pre-registered contrast of PCHIP against linear interpolation missed its "no worse than linear" condition (+0.0025 points of capacity, interval −0.0001 to +0.0054, against a +0.001 limit). The bundle's fixtures and `reference_check.py` assume PCHIP. The plan therefore adds a wind-only parameter to `_upsample_nwp_to_half_hourly` (and passes it through `upsample_members`), named `pchip_wind_components` with default `False`, so demand and solar behave as today. If the decision reverses, research must re-export, because the networks were fitted on PCHIP inputs. Issues 1743 and 1752 track the same change for other forecasters.

### What changes, file by file

- **`packages/wind_forecaster/`** (new, modelled on `packages/solar_forecaster/`): `pyproject.toml`, `README.md`, and `src/wind_forecaster/`:
  - `__init__.py`: `MODEL_NAME = "wind_forecaster"`.
  - `bundle.py`: `KIND = "wind_farm_nn_v1"`, `WindFarmBundle`, and `load_bundle`, on `read_bundle_header`.
  - `inputs.py`: `build_inputs` and `InputMatrix`.
  - `forecast.py`: `network_quantiles` and `assemble`.
  - `serving.py`: `ServedWindFarms` (satisfying `ServedForecaster`, with `power_window` returning `None` because the network has no power input), `weather_needs`, `prepare_forecast`, `run_forecast`, and `load_served`. The loader reads `farms.json` through `header.shared_files["farms"]`.
  - No `degradation.py`: wind has no package-specific check, because solar's `climatology_rows` report is not copied (`day_run_incomplete` names the faults that leave a half-hour uncovered, and `n_climatology_rows` counts those half-hours).
- **`packages/forecaster_common/src/forecaster_common/mixture_quantiles.py`:** add keyword `std_scale: float = 1.0`, which multiplies each component's standard deviation after the clamp. Solar's and demand's calls are unchanged.
- **`packages/forecaster_common/src/forecaster_common/nwp_ens_processing.py` and `packages/ml_core/src/ml_core/features/_nwp.py`:** add the wind-only PCHIP parameter (Decision 1).
- **`src/nged_substation_forecast/defs/forecasters.py`:** `WIND_DESCRIPTION` (the operator's account of the asset, rendered in the Dagster UI) and one `LiveForecaster` entry (`name="wind_farm"`).
- **`pyproject.toml` (root):** the `wind_forecaster` dependency and `[tool.uv.sources]` entry.
- **`scripts/deploy/build_and_verify_image.sh` and `scripts/deploy/_image_tag.sh`:** add `wind_farm` to `ENTRIES`, and a tag segment so the tag becomes `<commit>-d<n>-s<n>-w<n>`. `push_and_deploy_image.sh` sources `_image_tag.sh`, so it follows. No logic changes in the Dockerfile or `Settings`: the single `BUNDLES_PATH` holds a `wind_farm` subdirectory. Text that names the two entries changes: the comment at `Dockerfile:59`, the `bundles_path` and `sentry_monitor_forecasts` descriptions in `settings.py`, the `verify_bundle.py` docstring, and the usage and header comments of the three deploy scripts.
- **`uv.lock`:** adding the workspace member needs a regenerated and committed lock, because CI runs `uv sync --locked`. SciPy, which the PCHIP oracle test needs, is only transitive in the lock today, so the plan adds it to the test dependency group.
- **Existing tests that change:**
  - `tests/test_asset_layer_tags.py`: its hard-coded set of production assets gains `live_wind_forecasts`.
  - `tests/test_forecasters.py`: the hard-coded monitor slugs gain `live-wind-forecasts`, and `_WRITE_BUNDLE` gains a `wind_farm` writer, or the test that every entry has a synthetic bundle fails.
  - `tests/test_build_and_verify_image.py`: the `_run` fixture creates a `wind_farm` directory with a `model_release`, and the hard-coded tuples and staged-tree assertions gain `wind_farm`.
  - `tests/test_image_tag.py`: every `_bundles` call writes a wind manifest, the tag splits into four parts, and two cases are added (a wind refit changes the tag, a missing wind `model_release` exits 2).
  - `tests/test_verify_bundle.py`: a synthetic wind bundle passes `main(root, "wind_farm")`, and the same bundle checked as `solar_farm` fails.
  - `tests/test_sentry.py`: no change, because its drift guards read `LIVE_FORECASTERS`.
- **New tests:** `packages/wind_forecaster/tests/`, `tests/test_wind_forecaster_golden.py`, `tests/test_wind_forecast_assets.py` (the generic asset on a synthetic wind bundle: the day's run, an older run, no run, and the refit refusal, as `test_solar_forecast_assets.py` does for solar), and `tests/_wind_farm_nn_v1_bundle_test_data.py`.
- **`docs/live_service/operations.md`:** "The daily wind forecast", "Installing a new wind bundle", a released wind bundles table with the first row (release 0, refit 2026-12, experiment 811, research commit `6717f7eb`), and wind in "Backfilling a missed partition".

### Reuse of existing code

- **Reused unchanged:** `forecaster_common.bundle` (`read_bundle_header`, `check`, `check_quantile_levels`), `forecaster_common.served`, `forecaster_common.weather_run`, `forecaster_common.delivery.delivery_rows`, `forecaster_common.nwp_ens_processing.summarise_members`, the generic `live_forecast_asset`, `contracts.common.DELIVERY_QUANTILES`, and the registry.
- **Reused with one widened argument:** `mixture_quantiles` (`std_scale`) and the upsampler (`pchip_wind_components`).
- **Searched, found, and not reused:** `weather_utils.wind.wind_feature_expressions` has the same `hypot` and bearing formulas, and the demand package derives wind speed per member in `ens_summary.py` for its own columns. Neither is reused: both cast to Float32, but the wind read-out derives in float64 (the reference's arithmetic), and widening them would touch the demand and training paths.
- **Searched, found, and partly reusable:** `ml_core.features._radiation` holds a lazy Polars PCHIP (`_pchip_edge_slope`, which is SciPy's edge rule, and `_shape_long_wave`). Its anchors are interval midpoints, it holds values constant beyond the edges, it does not interpolate across gaps, and a single anchor gets slope 0, whereas wind evaluates at end labels through the non-null stamps across gaps. The implementer reuses `_pchip_edge_slope` if it fits, and otherwise follows `reference_check.py`.
- **Duplicated deliberately:** the bundle loader's file reads and layer checks follow solar's. The shared header reader covers the common part, and the stage-specific checks differ.

### Design-philosophy check

The asset runs in production, so it degrades rather than raising on absent or stale input and records the degradation on the row through `nwp_init_time` (inherent-stability rules: degrade, widen, record). Degradation is measured in missed ENS runs. Every report is `WARN`-level and runs under `guarded`, so a check cannot raise. The Sentry events carry `degraded_asset=live_wind_forecasts` and name the run. The plan serves H1 (a service that mostly runs itself) for the wind farms. The widening constant `k` of 1.2 is part of the single network's read-out, applied on every row, so it is not model switching.

## Tests

For each new test, the assertion that fails on `main` today (every one fails on `main`, because the package, the registry entry, and the parameters do not exist):

- **Golden test (`tests/test_wind_forecaster_golden.py`, skipped without the private fixtures):** it calls the package functions, not the asset, because three of the four fixture origins (2026-10-25, 2026-11-06, 2026-11-28) fall before `refit_time_utc`. For each origin it compares the half-hourly members (2e-4), the summaries (2e-5), each seed's raw outputs, the quantiles before and after the clamp, and the contract megawatts with the tolerances `reference_check.py` states (`HALF_HOUR_TOLERANCE`, `SUMMARY_TOLERANCE`, `RAW_TOLERANCE`, `QUANTILE_TOLERANCE`, `CONTRACT_TOLERANCE_MW`). The test aligns the fixtures with the package's rows on `valid_time`, not by position, because `input_matrix` holds only the covered rows while `outputs_contract` holds 672 per farm. It drops `time_series_id` from `ens_native` so that the rows match what `read_native_nwp` returns to `prepare`. The `stale_run` origin (run 2026-12-05, origin 2026-12-06) falls after `refit_time_utc`, so the same test also sends it through the generic asset on the synthetic-bundle path of `test_wind_forecast_assets.py` and compares `outputs_contract`. It differs from solar's golden test in these ways: the fixtures hold 672 rows per farm including the origin row, which the test drops before comparing with the 671 rows; `outputs_contract` has no `nwp_init_time` column, so the run comes from `ens_native.init_time`; and the standardised inputs are compared by standardising the fixture's own `raw__` columns, because production's summaries are Float32 and cannot match at the reference's 1e-9. The research worker's check found the strict quantile tolerance achievable with Float32 summaries. The coordinator and research manager are told before any tolerance changes.
- **Convention tests that run in CI without private fixtures:** `std_scale` is applied after the log standard-deviation clamp (a row whose log standard deviation lies beyond the upper clamp of 1 distinguishes it from scaling before the clamp); the farm one-hot columns follow `farms.json`'s `input_column` for each `time_series_id` (the file is not in `time_series_id` order); post-processing is per-seed clamp and sort, then the seed mean, then clamp and sort again; the read-out centre `constant` is added in float64 with no float32 round trip; the seed count is checked against `manifest.seeds`, not hard-coded; and a PCHIP oracle (SciPy's `PchipInterpolator`, as a test-only dependency) covers the change from 3-hourly to 6-hourly stamps at 144 hours and both edge slopes. A synthetic bundle whose arithmetic the vendored pure functions of `reference_check.py` reproduce serves as the oracle for the whole path.
- **PCHIP degradation:** a member with 2 non-null stamps is interpolated linearly, a member with fewer than 2 gives null components and an uncovered half-hour, and neither raises.
- **`mixture_quantiles` with `std_scale`:** `std_scale=1.2` equals the same read-out with each standard deviation multiplied by 1.2 after the clamp; `std_scale=1.0` equals today's output (guards solar and demand).
- **Wind-only PCHIP parameter:** with `pchip_wind_components=True`, a hand-built u series is evaluated at half-hours to match the SciPy oracle and differs from linear; with `False`, the output equals today's, and non-wind columns are identical under both settings.
- **Bundle loader:** rejects a wrong format version, kind, quantile level, seed count (against `manifest.seeds`), layer width, and a climatology table with a missing cell (each `ValueError`).
- **Inputs:** the lead is end label minus init minus 9 hours (first 3.5, last 338.5); a one-day-old run leaves the last 24 hours uncovered; no run gives 671 uncovered rows per farm.
- **Serving adapter:** `ServedWindFarms` satisfies `ServedForecaster`; `sites` carries `capacity_scale_mw`, `"MW"`, and the cap; `prepare` returns empty `checks`, so no check is reported twice; `run` returns sorted quantiles at the 13 levels with `n_climatology_rows` in the metadata.
- **Registry and deploy:** the entry appears in `LIVE_FORECASTERS`; `test_build_and_verify_image.py` passes with `wind_farm` in `ENTRIES`; `test_image_tag.py` expects the three-part tag.

## Docs to update

`docs/live_service/operations.md` (the new section, the installing steps, the released wind bundles table, the image tag format, backfilling, and the list of assets at the top); `docs/live_service/aws.md` (the build and push arguments, the tag, and the image paths); `docs/live_service/sentry.md` (the monitors); `docs/architecture/production-deployment.md` (assets, degradations, monitors), `docs/architecture/overview.md`, `docs/architecture/why-dagster-not-airflow.md` (the sensors row), `docs/design-philosophy/inherent-stability.md` (the missed check-in row), and the "The schedules" section of `docs/live_service/operations.md`; `scripts/README.md`; the live-service roadmap page's wind status; `packages/wind_forecaster/README.md`; CLAUDE.md's package table and asset list (CLAUDE.md lists five production assets and omits the solar asset and package, and the harmonised design, so the edit adds solar and wind and describes the registry); and ship-time triage for issue 1733 (promote the surviving decisions, delete any wind "Implementation details" section).

## Verification commands

```bash
uv run ruff check . && uv run ruff format --check . && uv run ty check
uv run pytest
BUNDLES_PATH=<bundles-dir> uv run pytest tests/test_wind_forecaster_golden.py   # DATA_PATH_INTERNAL set to a folder that holds the fixtures' dates
uv run pymarkdown scan -r docs README.md CLAUDE.md packages/*/README.md
uv run pydoclint --config=pyproject.toml .
uv run mkdocs build --strict   # and the docs-link checker, then read the rendered operations page
uv run python scripts/deploy/verify_bundle.py <wind-bundle> wind_farm
python data/ml-experiments/00811-wind-v1-bundle-refit-2026-12/bundle/2026-12/reference_check.py data/ml-experiments/00811-wind-v1-bundle-refit-2026-12/bundle/2026-12
```

## Risks and open questions

1. **Duplicate or share the bundle loader beyond the header reader? Recommendation: keep the stage-specific loading in `wind_forecaster`.** The harmonisation already shares the header, the checks, the weather run, and the delivery rows. Wind's weights, standardisers, read-out constants, and climatology checks follow its own bundle layout, so a wider shared loader needs an abstraction fitted to two callers.
2. **Half-hour labelling of the PCHIP evaluation.** `reference_check.py` evaluates PCHIP at each half-hour's end label through the member's native stamps. The existing linear path already evaluates its point values at the grid's timestamps, which are the end labels, so the new parameter changes the interpolant and not the grid. The long-wave midpoint convention is radiation-only. The golden test on `ens_halfhourly` pins the result, and a gap above tolerance goes to the research manager before any tolerance changes.
3. **Climatology beyond the covered lead.** The bundle's climatology covers the run's last day plus one stale day (to 371.5 hours); production's fallback reads the table for any uncovered half-hour, up to 13 days stale, as solar does. The table has all 576 cells, so the lookup always succeeds. Recommendation: accept, since the rule is "degrade, not raise".
4. **Where `std_scale` and the PCHIP parameter live.** Both widen shared code. Recommendation: widen in place, keep defaults that preserve demand and solar, and guard that with the tests above.
5. **Issue 1725 moves the upsampler to `weather_utils`.** The maintainer decided on 2026-12-15 that this PR adds the parameter to the existing upsampler and leaves the move to issue 1725. Whichever PR lands second rebases onto the first.
6. **Image tag.** The tag grows to `-w<wind model_release>`, matching `-d` and `-s`. The registry-driven scripts and tests make this a small edit.
7. **PCHIP in the shared upsampler or local to `wind_forecaster`.** The simplicity reviewer's alternative: copy `reference_check.py`'s 35-line numpy PCHIP into `wind_forecaster/inputs.py`, run `upsample_members` for temperature only, and leave the shared upsampler untouched. It removes a change to the demand and solar path and the conflict with issue 1725, at the price of duplicating per-member grid logic that issue 1743 or 1752 later promotes to shared code. The plan follows the maintainer's 2026-12-15 decision (shared parameter). Recommendation: keep that decision.
8. **Resolved: the exported manifest lacked fields production reads.** Research fixed it in two steps on 2026-12-15 and 2026-12-16. The first re-export added `components.wind_s.kind` `"wind_farm_nn_v1"`, `libraries_not_applicable` `["holidays", "pvlib"]`, and `research_git.commit` `6717f7eb…`. The third review then found that `read_bundle_header` also reads `manifest["shared_files"]`, so research added `{"config": "config.json", "farms": "farms.json"}`. The corrected bundle is a copy under `data/ml-experiments/00817-bundle-library-pins-2026-12/wind/2026-12` (manifest SHA-256 `58b5ac7a…`), and only `manifest.json` differs from experiment 811's bundle. The plan reads the bundle from that path. The 50 file hashes, the library lists, and the torch version were checked by hand; `verify_bundle.py <bundle> wind_farm` itself cannot run until the registry entry exists, so it is the first check of the implementation.
9. **Climatology clipping.** The reference clips climatology at 0 only. The extra clip to `quantile_cap` times the scale and the sort are no-ops on this bundle (the table's maximum is below the cap, and its minimum, −0.089 for one farm, is clipped at 0). `delivery_rows` applies the cap anyway, so the plan adds no separate cap clip in `assemble`.
10. **Climatology rows inside a stale run carry that run's `nwp_init_time`,** so a reader identifies them only by lead. Solar inherits the same limitation, and the plan keeps it.
11. **The first two reviews predate the harmonisation.** They judged the earlier plan, which wrote its own asset, schedule, sensor, and Sentry code. A third review (Opus) judged this rewritten plan against current `main`; its findings are in the review log.
12. **The released wind model may become arm B of experiment 814.** The maintainer decided on 2026-12-16 that the released wind model is a neural network trained with missing weather: masked weather inputs are filled with a day-of-year climatology of each input, plus a missing-indicator input. Production would then need no climatology fallback for missing weather. No arm B bundle exists yet, and experiment 814's calibration test failed (95.3% of readings inside a 90% band at the widening factor 1.20). Research will build an arm B bundle with a smaller widening factor, its climatology tables, and the indicator input. The experiment 811 bundle is the interim wind model, with the per-farm power-climatology fallback kept until the arm B bundle lands. The plan therefore does not treat the 811 bundle's 16 input columns as final: the loader reads the column list from `columns.json`, and the input builder takes the extra inputs and the fill rule from the bundle. The plan's fallback paths (steps 6 and the degradation sections) and the golden test change when the arm B manifest format is known.

## Review log

### Third review (Opus), of the harmonised plan

- **Accepted, a blocker: the manifest lacked `shared_files`** (risk 8). Verified, and research has fixed it.
- **Accepted: `prepare` must return empty checks,** because the generic asset adds `weather_checks` itself (verified at `live_forecast_asset`), so the plan's earlier version would have reported both checks twice.
- **Accepted: the existing-test edit list was too vague and wrong about `test_asset_layer_tags.py`.** The list now names each file and change.
- **Accepted: text naming the two entries, three more docs pages, `uv.lock`, and SciPy as a test dependency were missing.**
- **Accepted: the reuse section missed the radiation PCHIP code,** and the PCHIP edge behaviour was under-specified. Both are now stated.
- **Accepted: nothing tested the wind asset end to end,** so `tests/test_wind_forecast_assets.py` is added, and the `stale_run` origin also runs through the generic asset.
- **Accepted: small gaps** (`power_window`, `ens_native`, `weights_index.json`, row-count alignment, the `WIND_DESCRIPTION` climatology sentence).

The reviews below judged the pre-harmonisation plan. Findings that concerned code the registry now supplies are marked as superseded.

### Correctness review (Opus)

- **Accepted, a blocker: the manifest lacks `components.wind_s.kind`, `libraries_not_applicable`, and `research_git.commit`** (risk 8). Verified against the manifest. Research re-exported it.
- **Accepted, now partly superseded: the image-tag change spans several scripts and tests, and more tests and docs need wind.** The harmonisation made the scripts and tests registry-driven, so the file-by-file section shrank.
- **Accepted: the search claim was wrong.** `weather_utils.wind.wind_feature_expressions` exists. The reuse section says why it is not reused.
- **Accepted: the PCHIP path could fail closed on a member with fewer than 3 stamps.** The walk through specifies linear for 2 stamps and null for fewer, with tests.
- **Accepted: the golden test cannot be copied from solar unchanged** (origin row, no `nwp_init_time` column, tolerances, Float32 summaries, origins before the refit time).
- **Accepted: convention tests that run in CI** (`std_scale` after the clamp, farm one-hot order, post-processing order, float64 centre, seed count from `manifest.seeds`, a PCHIP oracle).
- **Accepted: staleness.** CLAUDE.md omits the solar asset and package, and `build_and_verify_image.sh` has no dry-run mode.
- **Accepted: risk 2's end-label blocker is not real.** The existing linear path already evaluates at the grid's timestamps, which are the end labels.

### Simplicity review (Sonnet)

- **Accepted: drop solar's fourth degradation report, `climatology_rows`.**
- **Rejected, and raised as risk 7: keep the PCHIP evaluation inside `wind_forecaster`.** The maintainer decided on 2026-12-15 that the wind PR adds the parameter to the existing upsampler, and issue 1752 will want the same PCHIP in every forecaster that reads wind.
- **Rejected: remove `std_scale`.** The widening must follow the log standard-deviation clamp, so one line with default 1.0 is cheaper than a second bisection.
- **Rejected: share solar's bundle loader, replace torch with the numpy reference, fold wind into `solar_forecaster`, or skip the wind schedule and sensor.** The reviewer found each costs more than it saves. The harmonisation has since removed the schedule and sensor code from the plan.
