# Plan: move the code the demand, solar, and wind forecasters share into `forecaster_common` (issue 1753)

**Problem.** The solar forecaster of issue 1733 needs code that today lives inside
`packages/substation_demand_forecaster`: the summary of the ECMWF ensemble (ENS) members, pvlib's
sun position, and the read-out of quantiles from a Gaussian mixture. Issue 1726's rule forbids one
forecaster package importing another, so the solar package cannot import any of this from the
demand package.

**Solution.** A new workspace package, `packages/forecaster_common`, takes those three pieces of
inference code, each generalised just far enough for the solar forecaster's known needs. The demand
package imports them from there. No forecast value changes; the demand golden tests, run locally
against the December bundle and the real data folder, prove it.

## Verdict, size and departures

**Verdict: worth implementing, roughly as the issue describes.** The maintainer decided the new
package on 2026-12-11, and the solar port cannot start without it.

**Size: complex.** The five triggers:

- **What gets stored:** no change. No Patito contract, Delta table, or asset changes, and the forecast
  rows must not change by one bit.
- **Production serving path:** yes. Every moved function runs inside
  `live_primary_substation_forecasts`.
- **Degradation rule:** no. The asset's degradation paths are not touched (see the departures below).
- **More than one defensible design:** yes. The package's name, its boundary with `weather_utils`
  and `ml_core`, and the shape of each generalised interface are all choices.
- **Callers you could not name without searching:** no. A grep names every caller.

**Reviews:** both plan reviews (simplicity, Sonnet; correctness, Sonnet) and all three diff reviews
(cut-it-down, Sonnet; correctness, Opus; mutation pass, Sonnet).

**Departures from the issue body.** The issue lists three candidates that this plan leaves where
they are:

- **Bundle loading (`bundle.py`) stays in the demand package.** The solar bundle layout is the second
  piece of work of issue 1733 and is not agreed yet, so any shared bundle reader written now would
  guess at the layout. The shared parts of the bundle code get designed when the layout is agreed.
- **`scripts/deploy/verify_bundle.py` stays a script.** Its `bundle_faults` and `library_faults`
  read nothing specific to demand; only `main` calls the demand `load_bundle`. The solar step extends
  `main` to check each bundle the image carries, which needs no package.
- **The live asset's Dagster helpers stay in `defs/primary_substation_forecast_assets.py`, and the
  Sentry check-in stays as it is.** The helpers are `_retry_transient_io`, `_guarded`,
  `_report_degradation`, `months_past_refit`, `bundle_is_stale`,
  `_refuse_a_forecast_before_the_refit_time`, and `send_primary_substation_forecast_checkin`. Their
  one second consumer, the live solar asset, is the third piece of issue 1733 and does not exist
  yet. Every keyword argument a shared version would take now (the asset's name, the retry count
  and delay, the fingerprint, the stale-bundle grace days, the monitor's schedule) would be a guess
  at what the solar asset needs. Issue 1726's rule binds forecaster packages, not `defs/`, so
  nothing stops the solar asset's first commit moving these helpers into a shared `defs/` module,
  with the real second caller shaping the arguments. The simplicity review proposed this deferral.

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
one caller outside `ml_core` (`forecaster_common.nwp_ens_processing`) instead of one in
`substation_demand_forecaster.ens_summary`, so issue 1725 still changes exactly one import.

## Solution

### Walk through

#### The happy path

To forecast the 16 Primaries, `live_primary_substation_forecasts` calls
`substation_demand_forecaster.ens_summary.summarise_runs` exactly as today. `summarise_runs` now
makes three calls:

1. `forecaster_common.nwp_ens_processing.upsample_members(nwp, sites, source_columns=...)` selects the
   `source_columns` from the `nwp` rows, joins each site to its H3 cell, upsamples each member to
   half-hours with `_upsample_nwp_to_half_hourly`, and renames each `nwp` column to its variable
   name. Demand passes the six served variables plus the two wind components (identity names). The
   caller hands over a `sites` frame (`time_series_id`, `h3_index`, `latitude`, `longitude`) whose
   `h3_index` it has already chosen, because the demand forecaster takes the cell containing each
   Primary and the solar forecaster will take the cell whose centre is nearest each farm.
2. Demand adds `wind_speed_10m` from the two components with an ordinary `.with_columns`, as today.
   The solar forecaster will add its physics-based power and its Faiman cell temperature at this
   point, so each per-member variable is derived before the members are averaged.
3. `forecaster_common.nwp_ens_processing.summarise_members(half_hourly, variables=..., origin_offset=...,
   horizon=...)` keeps the valid times in `(init + origin_offset, init + origin_offset + horizon]`,
   takes the member mean and the population standard deviation of each of the `variables`, casts the
   summary columns to Float32, and sorts. Demand passes `WEATHER_VARIABLES`,
   `origin_offset=PUBLICATION_DELAY`, and `horizon=SUMMARY_HORIZON`. Solar's horizon will differ
   (its trained lead is 348 hours), which is why the window is an argument.

The three calls build the same lazy query, operation for operation, as today's `summarise_runs`.

The feature code then computes the sun columns. `sun_columns` and `clear_sky_w_m2` in
`features/_sun_and_calendar.py` call `forecaster_common.sun_position.solar_position`, which is
`_solar_position` moved unchanged with its four SPA constants (`_SPA_PRESSURE_MBAR`,
`_SPA_TEMPERATURE_C`, `_SPA_ATMOSPHERIC_REFRACTION_DEG`, `_SPA_DELTA_T_S`).

`neural_network.forecast` runs each seed's forward pass and calls
`forecaster_common.mixture_quantiles.mixture_quantiles` with the four read-out constants spelled out
(`mixture_components`, `log_std_clamp`, `bisection_range`, `bisection_steps`) from the bundle's
`NeuralNetConfig`, instead of the `NeuralNetConfig` itself, because the solar forecaster will read
the constants from a bundle of its own layout.

#### The main branches off the happy path

None change. A missing or older ENS run still reaches `summarise_runs` as fewer rows; the window
filter and the aggregation treat them as today.

#### The main error-handling paths

None change. `_upsample_nwp_to_half_hourly` is still called with `strict_radiation_schedule=False`,
so one run with an unusual radiation lead still leaves its radiation null rather than failing. The
upsample still raises on a column it does not know, which `upsample_members` avoids, as today, by
dropping `h3_index` and renaming `init_time` before the call.

### What changes, file by file

**New package `packages/forecaster_common/`** (`pyproject.toml`, `README.md`,
`src/forecaster_common/__init__.py`, `tests/`):

- `pyproject.toml`: build backend `uv_build`, as `weather_utils` and the demand package use;
  dependencies `ml_core`, `numpy`, `polars`, `pvlib==0.16.1`, `torch==2.15.0`, with the comment on
  why pvlib and torch are pinned moved from the demand package.
- `nwp_ens_processing.py`: `upsample_members(nwp, sites, *, source_columns) -> pl.LazyFrame` and
  `summarise_members(half_hourly, *, variables, origin_offset, horizon) -> pl.LazyFrame`, and the
  module docstring's account of why each member is upsampled before the mean (experiment 705's
  4.24 m/s finding).
- `sun_position.py`: `solar_position` and the four SPA constants, with the constants' docstring on
  pvlib's sea-level defaults and the fixed 67-second `delta_t` (now at `features/_common.py`).
- `mixture_quantiles.py`: `mixture_quantiles(*, raw, levels, mixture_components, log_std_clamp,
  bisection_range, bisection_steps)`.

**`packages/substation_demand_forecaster/`:**

- `pyproject.toml`: add `forecaster_common`; drop `pvlib` (no longer imported) and `ml_core` if
  nothing else imports it (checked during implementation). Keep `torch==2.15.0` and `holidays`.
- `ens_summary.py`: keep the constants (`WEATHER_VARIABLES`, `SOURCE_COLUMNS`, `WIND_COMPONENTS`,
  `SUMMARY_COLUMNS`) and `summarise_runs`, which becomes the three calls above.
- `features/_sun_and_calendar.py`: delete `_solar_position`; import `solar_position`. The comment
  above it on the two sun-position functions and issue 1744 moves with the function.
- `features/_common.py`: delete the four `_SPA_*` constants.
- `neural_network.py`: delete `mixture_quantiles`; `forecast` calls the shared one.
- `tests/test_neural_network.py`: move the two mixture tests (below), and repoint the third caller,
  `test_forecast_scales_each_seed_by_its_primary_and_averages_the_seeds` (line 78), to the shared
  function with the four constants from `bundle.neural_net`.
- `tests/test_features.py` keeps `from pvlib import spa` as its independent reference. The demand
  package no longer declares pvlib, but the root `dev` group does (`pvlib>=0.11.0`), and that group
  is what puts the test dependencies in the environment, as for `ml_core`'s `test_radiation.py`.
- `README.md`: name `forecaster_common` as the home of the shared pieces.

**`packages/ml_core/src/ml_core/features/_radiation.py`:** the comment at line 109 names
`substation_demand_forecaster.features._sun_and_calendar._solar_position`; repoint it to
`forecaster_common.sun_position.solar_position`. A comment only; no code in `ml_core` changes.

**`uv.lock`:** regenerated with `uv lock` and committed, because the Dockerfile and CI install with
`--frozen` and the new workspace member changes the lock. `[tool.uv.workspace] members =
["packages/*"]` picks the package up, and the Dockerfile's `COPY packages/` copies it, unchanged.

**Root `pyproject.toml`:** add `forecaster_common = { workspace = true }` to `[tool.uv.sources]`,
and move the comment on the dev group's `pvlib` that names `substation_demand_forecaster` as the
runtime pin to name `forecaster_common`. The root project gains no direct dependency.

## Reuse of existing code

The plan adds no new logic; each function in the new package is an existing function moved, and
split or given keyword arguments where it read a demand constant. The search for existing homes
found `weather_utils` (rejected above: the dependency cycle) and `ml_core` (rejected above: no
`torch`). The second sun-position implementation, the NOAA approximation in
`ml_core.features._radiation._half_hour_clear_sky`, stays separate by the maintainer's decision on
issue 1744, because merging the two would change the shortwave input of every neural network
trained on the upsampler.

## Design-philosophy check

Every moved function runs in production, and none changes behaviour, so no degradation path and no
asset check changes. The refactor serves principle 5 ("everything around the model is
general-purpose") in `docs/design-philosophy/design-principles.md`: the shared code takes the sites,
the variables, and the window as arguments, so the solar forecaster reuses it without forking it.

## Tests

The demand golden tests are the proof that no forecast changes: 31 tests pass on `main` with the
December bundle (run 2026-12-11), and the same 31 must pass, none skipped, before every push. The
golden test file is not edited, so it tests the demand package through its unchanged public names.

- **New `packages/forecaster_common/tests/test_nwp_ens_processing.py`:**
    - `test_upsample_members_keeps_each_member_and_the_std_is_the_population_one` upsamples two members
      with a `sites` frame of its own, derives a product of two columns between the two calls, and
      asserts the summary mean equals the mean of the per-member products and the standard deviation
      uses `ddof=0`. This pins the contract of the two shared functions; it cannot pin the order of
      derivation and averaging, because the test itself orders the calls. The existing demand test
      `test_ens_summary_takes_wind_speed_per_member_before_averaging` (`test_neural_network.py:243`)
      stays as the test of that order in `summarise_runs`.
    - `test_the_summary_keeps_valid_times_inside_the_window` uses a non-demand `origin_offset` and
      `horizon`, with half-hourly input rows at exactly `init + origin_offset`, the half-hour after it,
      `init + origin_offset + horizon`, and the half-hour after that. It asserts that the row at the
      origin and the row past the horizon are dropped and the other two kept, so a `>=` for `>` or a
      `<` for `<=` fails it.
    - Both fail on `main` by import, because the functions are new.
- **New `packages/forecaster_common/tests/test_mixture_quantiles.py`:** move
  `test_one_component_mixture_gives_the_normal_quantiles` and
  `test_three_component_mixture_clamps_log_std_and_inverts_the_cdf` from the demand tests, calling
  the shared function with explicit constants rather than a demand bundle.
- **The sun-position test stays in the demand package.**
  `test_sun_columns_use_pvlib_spa_at_the_half_hour_midpoint` tests `sun_columns` against pvlib
  directly, so it keeps pinning the moved function through its demand caller.

## Docs to update

- `CLAUDE.md`: the packages table gains `forecaster_common`.
- `docs/architecture/testing.md` line 32: pvlib is now pinned by `forecaster_common`.
- `packages/forecaster_common/README.md`: what the package holds and the rule that no forecaster
  package imports another. No API page under `docs/api/`, because `substation_demand_forecaster`
  has none either.
- Issue 1726's "End state" section: the maintainer's comment asks for an update once the name and
  boundary are settled; the PR body proposes the wording rather than editing the issue.

## Verification commands

```bash
uv sync
uv run ruff check . && uv run ruff format --check .
uv run ty check
uv run pytest
uv run pymarkdown scan -r docs README.md CLAUDE.md packages/*/README.md
# The demand golden tests, with the bundle and data paths from the brief:
uv run pytest tests/test_substation_demand_forecaster_golden.py
```

Plus the CI steps the skill's set omits (pydoclint, the docs-link checker).

## Risks and open questions

- **Is `forecaster_common` the right name?** Recommendation: yes; see "Package name and boundary".
- **Should the ENS summary move into `weather_utils` once issue 1725 lands?** Recommendation: decide
  in issue 1725; either home keeps issue 1726's rule.
- **Should the Dagster helpers move now, as the decision on issue 1726 lists?** Recommendation: no;
  move them in the solar asset's first commit, for the reason under "Departures".

## Review findings rejected

- **Simplicity review: drop `origin_offset` and `horizon` from the summary.** Rejected: the solar
  trained lead (348 hours) differs from demand's summary horizon (351 hours).
- **Correctness review:** no finding rejected.
- **Simplicity review: pass a duck-typed config to `mixture_quantiles` instead of four keyword
  arguments.** Rejected: four explicit numbers are plainer than a protocol type.
