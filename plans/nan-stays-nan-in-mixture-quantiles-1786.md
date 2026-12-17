# Plan: keep a NaN network output NaN in `mixture_quantiles` (issue 1786, NaN part only)

**Problem.** `forecaster_common.mixture_quantiles` reads quantiles off a Gaussian mixture by
bisection. When a row of the neural network's raw output holds NaN, every comparison
`cdf < level` is false, so the bisection always keeps the lower half and returns a finite value
near `-bisection_range`. The clamp or sort that follows hides the fault, so a broken forward pass
reaches the `PowerForecast` contract as a plausible number. The wind forecaster guards its own call
(`network_quantiles` sets a row with a non-finite output to NaN after the read-out). The solar
forecaster's `weather_to_power_quantiles` and the demand forecaster's `forecast` have no guard.

**Solution.** `mixture_quantiles` itself returns NaN at every level of a row whose raw output holds
any non-finite value, which is the rule wind's guard applies today. Finite rows go through the same
arithmetic as now, so every finite output stays bit-identical. Wind's guard then does nothing and
is deleted. One test per forecaster pins the NaN behaviour.

## Verdict, size and departures

**Verdict: worth doing now, restricted to the NaN part.** Sharing the wind and solar read-out tail
stays in issue 1786 for Fleet v1.1 planning; this PR does not touch it.

**Size: Complex**, on the five triggers:

- What gets stored: no schema, table, or asset changes. For finite outputs the stored rows are
  unchanged. A broken forward pass in solar or demand, which today would store plausible numbers,
  now fails the contract validation and stores no rows.
- Production serving path: **yes** — all three live forecasters call `mixture_quantiles`.
- Degradation rule: no rule changes. The NaN rows reach the existing contract check, which raises
  as `inherent-stability.md` allows for our own bug.
- More than one defensible design: no. The issue names the place (`mixture_quantiles`) and the
  rule (any non-finite raw value, as wind's guard) is the one already served.
- Callers I could not name without searching: no. The three callers are wind's `network_quantiles`,
  solar's `weather_to_power_quantiles`, and demand's `neural_network.forecast`, plus one test
  helper in `substation_demand_forecaster/tests/test_neural_network.py`.

Reviews: both plan reviews (simplicity, then correctness) and the three diff reviews (cut-down,
correctness, mutation).

**Departures from the issue body:**

- Only the NaN fix; the shared tail is left for a later PR.
- The issue says no NaN test exists for any forecaster. Wind already has
  `test_a_nan_forward_pass_leaves_nan_quantiles`; it stays and becomes the wind test of the shared
  fix once wind's guard is deleted.

## Solution

### Walk through

**Happy path.** Each forecaster's forward pass returns `raw`, float32 (rows, 3k). It calls
`mixture_quantiles(raw=raw, ...)`, which runs the bisection as today and computes `0.5 * (lo +
hi)`. Before returning, the function keeps that value on rows where `torch.isfinite(raw).all(dim=1)`
holds and puts NaN on the others, with `torch.where`. On a finite row `torch.where` selects the
existing value, so the result is bit-identical.

**Branches off the happy path.**

- *Wind.* `network_quantiles` calls `mixture_quantiles` twice per seed, on the unmasked rows and the
  masked rows. A broken row is NaN in `offsets`; adding `centre` keeps NaN, and `np.clip` and
  `np.sort` keep NaN, so the row's per-seed and seed-mean quantiles are NaN. The `broken` mask and
  `offsets[broken] = nan` line are deleted as redundant.
- *Solar.* `weather_to_power_quantiles` adds the centre, then `torch.clamp(0, cap)` and
  `torch.sort`; both keep NaN (checked: `torch.tensor([nan]).clamp(0, 0.5)` is `nan`). The seed
  mean is NaN, so `calibrator_inputs` passes NaN into the calibrator, whose output and quantiles
  are NaN. `assemble` puts the calibrated quantiles on daylight rows a run covers, so a broken row
  stays NaN; night rows (zero) and climatology rows are unaffected.
- *Demand.* `forecast` scales by the target's mean and standard deviation, sorts, and averages in
  float32; each keeps NaN.

**Error handling.** Each forecaster's `run` returns the NaN quantiles to the generic asset, which
calls `delivery_rows`. The upper-bound clip excludes NaN explicitly and the MVA floor uses
`clip(lower_bound=0.0)`, so NaN survives to `PowerForecast.validate`, whose finite check on every
quantile column raises `DataFrameValidationError`. The asset run fails, the failure hook reports the
error to Sentry, no rows are written for that partition, and the Sentry cron monitor records a
failed check-in. This is the path wind already takes, and the path `inherent-stability.md` reserves
for our own bugs: no outside input can produce a non-finite network output, because each forecaster
replaces missing or non-finite inputs before the forward pass (demand's `nan_to_num`, solar's
`covered` mask, wind's masking with fill values).

### File by file

- `packages/forecaster_common/src/forecaster_common/mixture_quantiles.py`: after the bisection,
  `torch.where(torch.isfinite(raw).all(dim=1, keepdim=True), 0.5 * (lo + hi), nan)`; the docstring
  says a row with a non-finite raw value gives NaN at every level.
- `packages/wind_forecaster/src/wind_forecaster/forecast.py`: delete the `broken` mask, its comment,
  and `offsets[broken] = float("nan")` — a pure deletion. The docstring sentence "A row whose
  forward pass gives a non-finite output has NaN quantiles" stays true. If the wind golden tests or
  `test_a_nan_forward_pass_leaves_nan_quantiles` change on deletion, keep the guard instead.
- `packages/substation_demand_forecaster/src/substation_demand_forecaster/neural_network.py`: no
  change. Its module docstring mentions `mixture_quantiles`; check it still reads true.

### Reuse of existing code

No new function. `torch.where` and `torch.isfinite` are what wind's guard already used.

## Design-philosophy check

Production path. No input degradation changes. A non-finite network output is our own bug
(`inherent-stability.md`: raising is for our own bugs, such as a contract violation), and the
change routes it to the contract check instead of writing a plausible wrong forecast.

## Tests

Each new test fails on `main` because the bisection returns a finite value for the NaN row.

- `packages/forecaster_common/tests/test_mixture_quantiles.py`: a three-row raw tensor whose middle
  row holds a NaN (and a second test row holding `inf`) gives NaN at every level of that row, and the
  other rows equal the read-out of those rows alone, exactly (`assert_array_equal`).
- `packages/solar_forecaster/tests/test_forecast.py`: with one `weather_to_power` seed whose final
  bias holds NaN, the per-seed and seed-mean quantiles of every row the stage ran on are NaN, and
  the assembled megawatts are NaN on those rows (the path to `delivery_rows`).
- `packages/substation_demand_forecaster/tests/test_neural_network.py`: with seed 0's embedding row
  for Primary 0 set to NaN, `forecast`'s seed-0 and mean quantiles are NaN on Primary 0's rows and
  finite on Primary 1's rows.
- Wind: the existing `test_a_nan_forward_pass_leaves_nan_quantiles` covers the fix once the guard is
  gone; no new wind test.

## Docs to update

- `packages/forecaster_common` docstrings only. No `docs/` page describes the bisection's NaN
  behaviour (grep for `mixture_quantiles` and `NaN` in `docs/` and the skills before finishing).
- Issue 1786's body: say the NaN part is done in this PR and what remains.

## Verification

`ruff check`, `ruff format --check`, `ty check`, pydoclint, `pymarkdown`, `check_docs_links.py`,
`pytest` (whole suite), and the three golden tests with the real bundles under `data/bundles`
(`tests/test_substation_demand_forecaster_golden.py`, `tests/test_solar_forecaster_golden.py`,
`tests/test_wind_forecaster_golden.py`), confirming they run rather than skip.

## Risks and open questions

- A NaN row fails the whole partition rather than one site. Recommendation: keep. A non-finite
  output is a bug in the weights or the code, and one broken site's rows would mean the bundle is
  broken for every site.
