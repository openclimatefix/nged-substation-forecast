# Plan: move the code the demand, solar, and wind forecasters share into `forecaster_common` (issue 1753)

**Problem.** The solar forecaster of issue 1733 needs code that today lives inside
`packages/substation_demand_forecaster`: the summary of the ECMWF ensemble (ENS) members, pvlib's
sun position, and the read-out of quantiles from a Gaussian mixture. The live solar asset will need
the retry, degradation-report, Sentry check-in, refuse-before-refit, and stale-bundle helpers that
today sit inside `defs/primary_substation_forecast_assets.py`. Issue 1726's rule forbids one
forecaster package importing another, so the solar package cannot import any of this from the
demand package.

**Solution.** A new workspace package, `packages/forecaster_common`, takes the three pieces of
inference code, each generalised just far enough for the solar forecaster's known needs. A new
module, `src/nged_substation_forecast/defs/_live_forecast_helpers.py`, takes the Dagster helpers,
each taking the asset's name rather than reading the demand asset's constant. The demand package and
the demand asset import from the two new places. No forecast value changes; the demand golden tests,
run locally against the December bundle and the real data folder, prove it.

## Verdict, size and departures

**Verdict: worth implementing, roughly as the issue describes.** The maintainer decided the new
package on 2026-12-11, and the solar port cannot start without it.

**Size: complex.** The five triggers:

- **What gets stored:** no change. No Patito contract, Delta table, or asset changes, and the forecast
  rows must not change by one bit.
- **Production serving path:** yes. Every moved function runs inside
  `live_primary_substation_forecasts`.
- **Degradation rule:** touched. The degradation report, the catch-all around each warning, and the
  retry of a passing storage fault move into a shared module. The rules themselves do not change.
- **More than one defensible design:** yes. The package's name, its boundary with `weather_utils`
  and `ml_core`, and the shape of each generalised interface are all choices.
- **Callers you could not name without searching:** no. A grep names every caller (listed below).

**Reviews:** both plan reviews (simplicity, Sonnet; correctness, Sonnet) and all three diff reviews
(cut-it-down, Sonnet; correctness, Opus; mutation pass, Sonnet).

**Departures from the issue body.** The issue lists two candidates that this plan leaves where they
are:

- **Bundle loading (`bundle.py`) stays in the demand package.** The solar bundle layout is the second
  piece of work of issue 1733 and is not agreed yet, so any shared bundle reader written now would
  guess at the layout. The shared parts of the bundle code get designed when the layout is agreed.
- **`scripts/deploy/verify_bundle.py` stays a script.** Its `bundle_faults` and `library_faults`
  read nothing specific to demand; only `main` calls the demand `load_bundle`. The solar step extends
  `main` to check each bundle the image carries, which needs no package.

## Package name and boundary

**Name: `forecaster_common`.** The package holds code that more than one `*_forecaster` package
calls, and the name says so. Alternatives considered: `neural_forecaster_common` (accurate today,
but the ENS summary and the sun position are not neural-network code) and putting the code in
`weather_utils` (rejected below).

**Boundary with `weather_utils`.** `weather_utils` keeps weather physics with no recipe pin and no
dependency beyond Polars. The ENS member summary cannot go into `weather_utils` today: it calls
`ml_core.features._nwp._upsample_nwp_to_half_hourly`, and `ml_core` already depends on
`weather_utils`, so the move would make a dependency cycle. Issue 1725 moves the upsample into
`weather_utils`. Once issue 1725 lands, the summary could follow it there; this plan leaves that
choice to issue 1725. The pinned pvlib sun position belongs with the forecasters, because its pin
(`pvlib==0.16.1`) is a recipe constraint, not a weather-physics one.

**Boundary with `ml_core`.** `ml_core` keeps the upsample (until issue 1725), the NOAA clear-sky
function in `_radiation.py`, the quantile contracts, and the metrics. `ml_core` has no `torch`
dependency, so the mixture read-out, which is `torch` code, stays out of it.

**Overlap with issue 1725.** This refactor does not move the upsample. After it, the upsample has
one caller outside `ml_core` (`forecaster_common.ens_summary`) instead of one in
`substation_demand_forecaster.ens_summary`, so issue 1725 still changes exactly one import.

## Solution

### Walk through

#### The happy path

To forecast the 16 Primaries, `live_primary_substation_forecasts` reads the ENS rows and the cleaned
power through `retry_transient_io` (now in `defs/_live_forecast_helpers.py`, called with
`asset_name=ASSET_NAME`, `max_retries=MAX_RETRIES`, and `retry_delay_seconds=RETRY_DELAY_SECONDS`).
It then calls `substation_demand_forecaster.ens_summary.summarise_runs`, which is now a thin wrapper:
it calls `forecaster_common.ens_summary.summarise_ens_members` with the demand recipe's
`source_columns` (the six served variables plus the two wind components), its `variables` (the seven
summarised names in the neural network's column order), a `derive_per_member` callable that adds
`wind_speed_10m` from the two components, `origin_offset=PUBLICATION_DELAY`, and
`horizon=SUMMARY_HORIZON`. `summarise_ens_members` keeps the order of operations byte for byte: it
selects the columns, joins each site to its H3 cell, upsamples each member to half-hours, renames to
the variable names, applies `derive_per_member`, keeps the valid times in
`(init + origin_offset, init + origin_offset + horizon]`, takes the member mean and the population
standard deviation, casts to Float32, and sorts. The caller hands over a `sites` frame whose
`h3_index` it has already chosen, because the demand forecaster takes the cell containing each
Primary and the solar forecaster will take the cell whose centre is nearest each farm.

The feature code then computes the sun columns. `sun_columns` and `clear_sky_w_m2` in
`features/_sun_and_calendar.py` call `forecaster_common.sun_position.solar_position`, which is
`_solar_position` moved unchanged with its four SPA constants (`SPA_PRESSURE_MBAR`,
`SPA_TEMPERATURE_C`, `SPA_ATMOSPHERIC_REFRACTION_DEG`, `SPA_DELTA_T_S`).

`neural_network.forecast` runs each seed's forward pass and calls
`forecaster_common.mixture_quantiles.mixture_quantiles` with the four read-out constants spelled out
(`mixture_components`, `log_std_clamp`, `bisection_range`, `bisection_steps`) from the bundle's
`NeuralNetConfig`, instead of the `NeuralNetConfig` itself, because the solar bundle's config type
is not the demand one.

The asset writes the rows through `retry_transient_io` with `TRANSIENT_WRITE_ERRORS`, then sends the
check-in with `send_forecast_checkin(settings, monitor_slug=..., monitor_config=...)` from
`_sentry.py`, the generalised form of `send_primary_substation_forecast_checkin`, so the solar asset
can check in to its own monitor with its own schedule.

#### The main branches off the happy path

- **A stale bundle.** `bundle_is_stale(*, refit_month, nwp_init_time, grace_days)` and
  `months_past_refit(*, refit_month, nwp_init_time)` move to the shared module and take the refit
  month as a string rather than the demand `Bundle`. `STALE_GRACE_DAYS` stays a demand constant and
  is passed in, because its justification (ERA5 publishes about 5 days late) belongs to the demand
  refit. `_report_stale_bundle` stays in the demand asset, because its message names the demand
  neural network's offset knots.
- **A partition before the bundle's refit time.** `refuse_a_forecast_before_the_refit_time(*,
  asset_name, origin, refit_time_utc, refit_month, partition_key)` moves to the shared module; the
  demand asset computes `origin` from its partition key and its 12:00 UTC forecast hour.

#### The main error-handling paths

- **A passing storage fault** raises one of `TRANSIENT_READ_ERRORS` or `TRANSIENT_WRITE_ERRORS`, and
  `retry_transient_io` reports the first retry with `report_asset_retry(asset_name=...)` and raises
  `RetryRequested`, exactly as today. The two tuples and the never-retried tuple move with it.
- **A warning report that raises** is caught by `guarded(*, context, asset_name, what, report)`,
  which logs it and reports it with `report_asset_degradation(asset_name=...)`, exactly as today. A
  cancelled run still re-raises.
- **A degradation** goes to Sentry through `report_degradation(*, asset_name, fingerprint_root,
  kind, message, settings)`. The demand asset keeps a private one-line `_report_degradation` that
  binds `ASSET_NAME` and `PRIMARY_SUBSTATION_FORECAST_DEGRADED_FINGERPRINT`, because it is called
  from eight places, each of which would otherwise repeat both constants.

### What changes, file by file

**New package `packages/forecaster_common/`** (`pyproject.toml`, `README.md`,
`src/forecaster_common/__init__.py`, `tests/`):

- `pyproject.toml`: dependencies `ml_core`, `numpy`, `polars`, `pvlib==0.16.1`, `torch==2.14.1`,
  with the comment on why pvlib and torch are pinned moved from the demand package.
- `ens_summary.py`: `summarise_ens_members(nwp, sites, *, source_columns, variables,
  derive_per_member, origin_offset, horizon) -> pl.LazyFrame`, and the module docstring's account
  of why each member is upsampled before the mean (experiment 705's 4.24 m/s finding).
- `sun_position.py`: `solar_position` and the four SPA constants, with their docstring.
- `mixture_quantiles.py`: `mixture_quantiles(*, raw, levels, mixture_components, log_std_clamp,
  bisection_range, bisection_steps)`.

**`packages/substation_demand_forecaster/`:**

- `pyproject.toml`: add `forecaster_common`; drop `pvlib` (no longer imported) and `ml_core` if
  nothing else imports it (checked during implementation). Keep `torch==2.14.1` and `holidays`.
- `ens_summary.py`: keep the constants (`WEATHER_VARIABLES`, `SOURCE_COLUMNS`, `WIND_COMPONENTS`,
  `SUMMARY_COLUMNS`) and `summarise_runs`, which becomes the wrapper described above.
- `features/_sun_and_calendar.py`: delete `_solar_position`; import `solar_position`.
- `features/_common.py`: delete the four `_SPA_*` constants.
- `neural_network.py`: delete `mixture_quantiles`; `forecast` calls the shared one.
- `README.md`: name `forecaster_common` as the home of the shared pieces.

**`src/nged_substation_forecast/`:**

- New `defs/_live_forecast_helpers.py`: `TRANSIENT_READ_ERRORS`, `TRANSIENT_WRITE_ERRORS`, the
  never-retried tuple, `retry_transient_io`, `guarded`, `report_degradation`, `months_past_refit`,
  `bundle_is_stale`, and `refuse_a_forecast_before_the_refit_time`, each with the asset-specific
  values as keyword arguments.
- `defs/primary_substation_forecast_assets.py`: delete the moved functions, import them, and pass
  `asset_name=ASSET_NAME` and the demand constants. Keep `MAX_RETRIES`, `RETRY_DELAY_SECONDS`,
  `STALE_GRACE_DAYS`, `_report_stale_bundle`, and the `_report_degradation` wrapper.
- `_sentry.py`: rename `send_primary_substation_forecast_checkin` to `send_forecast_checkin(settings,
  *, monitor_slug, monitor_config)`. The demand constants `PRIMARY_SUBSTATION_FORECAST_MONITOR_SLUG`
  and `PRIMARY_SUBSTATION_FORECAST_MONITOR_CONFIG` stay where they are.

**Root `pyproject.toml`:** add `forecaster_common = { workspace = true }` to `[tool.uv.sources]`.
The root project gains no direct dependency, because `defs/` imports nothing from the new package.

## Reuse of existing code

The plan adds no new logic; each function in the new package and the new module is an existing
function moved and given keyword arguments where it read a demand constant. The search for existing
homes found `weather_utils` (rejected above: the dependency cycle) and `ml_core` (rejected above: no
`torch`). The second sun-position implementation, the NOAA approximation in
`ml_core.features._radiation._half_hour_clear_sky`, stays separate by the maintainer's decision on
issue 1744, because merging the two would change the shortwave input of every neural network
trained on the upsampler.

## Design-philosophy check

Every moved function runs in production, and each keeps its current degradation behaviour:
`guarded` still catches everything except a cancellation, `report_degradation` still fingerprints
per kind and environment, `send_forecast_checkin` still never raises, and `retry_transient_io` still
never retries a schema or protocol error. No asset check changes. The refactor serves principle 5 ("everything around the model is
general-purpose") in `docs/design-philosophy/design-principles.md`: the code around each forecaster's
neural network takes the sites, the variables, and the asset's name as arguments, so the solar
forecaster reuses it without forking it.

## Tests

The demand golden tests are the proof that no forecast changes: 31 tests pass on `main` with the
December bundle (run 2026-12-11), and the same 31 must pass, none skipped, before every push.

- **New `packages/forecaster_common/tests/test_ens_summary.py`:**
  `test_derive_per_member_runs_before_the_mean_and_std` gives two members whose derived variable is a
  non-linear function (product of two columns) of the members' values, with a `sites` frame of its
  own, and asserts that the mean of the derived variable equals the mean of the per-member products,
  not the product of the means; and that the window keeps `(init + origin_offset, init +
  origin_offset + horizon]` at a non-demand `origin_offset` and `horizon`. Fails on `main` only by
  import, because the function is new; the demand test
  `test_ens_summary_takes_wind_speed_per_member_before_averaging` already pins the demand wrapper.
- **New `packages/forecaster_common/tests/test_mixture_quantiles.py`:** move
  `test_one_component_mixture_gives_the_normal_quantiles` and
  `test_three_component_mixture_clamps_log_std_and_inverts_the_cdf` from the demand tests, calling
  the shared function with explicit constants.
- **The sun-position test stays in the demand package.**
  `test_sun_columns_use_pvlib_spa_at_the_half_hour_midpoint` tests `sun_columns` against pvlib
  directly, so it keeps pinning the moved function through its demand caller.
- **`tests/test_live_primary_substation_forecasts.py`:** repoint the calls of `_retry_transient_io`,
  `TRANSIENT_*`, and the check-in monkeypatch to their new names; pass `asset_name`, `max_retries`,
  and `retry_delay_seconds` where the tests call the helper directly.
- **`tests/test_sentry.py`:** call `send_forecast_checkin` with the demand slug and config.

## Docs to update

- `CLAUDE.md`: the packages table gains `forecaster_common`.
- `docs/architecture/production-deployment.md` and `docs/live_service/sentry.md`: rename
  `send_primary_substation_forecast_checkin`.
- `docs/architecture/testing.md` line 32: pvlib is now pinned by `forecaster_common`.
- `packages/forecaster_common/README.md`: what the package holds and the rule that no forecaster
  package imports another. Add an API page under `docs/api/` only if the other workspace packages
  of its kind have one (`substation_demand_forecaster` has none today, so none).
- Issue 1726's "End state" section: the maintainer's comment asks for an update once the name and
  boundary are settled; the PR body proposes the wording rather than editing the issue.

## Verification commands

```bash
uv sync
uv run ruff check . && uv run ruff format --check .
uv run ty check
uv run pytest
uv run pymarkdown scan -r docs README.md CLAUDE.md packages/*/README.md
PRIMARY_SUBSTATION_BUNDLE_PATH=/home/jack/dev/nged-substation-forecast/data/ml-experiments/00741-primary-substation-nn-v1-bundle-rename/bundles_column_renames/drop/2026-12 \
  DATA_PATH_INTERNAL=/home/jack/dev/nged-substation-forecast/data \
  uv run pytest tests/test_substation_demand_forecaster_golden.py
```

Plus the CI steps the skill's set omits (pydoclint, the docs-link checker), and `uv run dg check
defs` or the equivalent definitions load, because the asset module's imports change.

## Risks and open questions

- **Is `forecaster_common` the right name?** Recommendation: yes; see "Package name and boundary".
- **Should the ENS summary move into `weather_utils` once issue 1725 lands?** Recommendation: decide
  in issue 1725; either home keeps issue 1726's rule.
- **Should the Dagster helpers wait for the solar asset to exist?** They have one caller until the
  third piece of issue 1733 lands. Recommendation: move them now, because the maintainer named them
  in the decision on issue 1726 and the move is mechanical.
