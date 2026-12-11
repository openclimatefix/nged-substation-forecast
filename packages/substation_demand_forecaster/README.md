# substation_demand_forecaster

**This package computes the demand forecast of Primary substation neural net v1 for the 16
Primaries, from an exported bundle and production's own `nwp` and `cleaned_power_time_series`
tables.** Primary substation neural net v1 is step 5 of the eight steps in which research experiment
677 built the demand-forecasting neural network up one component at a time. The neural net is
trained in the research repository,
[nged-ml-research](https://github.com/openclimatefix/nged-ml-research), which exports one bundle per
monthly refit. A bundle is a directory holding the weights of each seed, the standardisers, the
column order, every constant of the recipe, and golden fixtures. The bundle's own `README.md`
describes its layout. The package imports nothing from the research repository: the forward pass is
a line-by-line port of the functional reference that each bundle ships as `reference_check.py`.
The code it shares with the other forecasters, the ENS member summary, the sun position, and the
read-out of quantiles from a Gaussian mixture, lives in `forecaster_common`.

**The modules run in the order of the forecast:**

- `bundle`: reads a bundle into a frozen `Bundle`, and raises `ValueError` on a format version,
  a recipe, or a constant that the code does not implement.
- `ens_summary`: the member mean and population standard deviation of each ECMWF ensemble (ENS) run,
  per Primary and half-hour.
- `features`: the 60 input columns of one forecast, and the expected-weather rows that the lag
  branch of the neural network reads.
- `neural_network`: the forward pass of every seed, and the quantiles read out of each row's
  Gaussian mixture.

**The golden tests compare every stage with a bundle's fixtures, and run only when the bundle
directory that `Settings().primary_substation_bundle_path` names holds fixtures.**
`PRIMARY_SUBSTATION_BUNDLE_PATH` sets that path, which otherwise defaults to
`primary_substation_bundle` under the local artifacts folder. The golden tests read production's
Delta tables, so they need `DATA_PATH_INTERNAL` set as well:

```bash
PRIMARY_SUBSTATION_BUNDLE_PATH=/path/to/bundle \
    uv run pytest tests/test_substation_demand_forecaster_golden.py
```

**Run the golden tests locally before merging any change to `features` or `neural_network`.**
Several faults in the feature code are caught only by the golden tests, which skip in CI because CI
has no bundle. Point `PRIMARY_SUBSTATION_BUNDLE_PATH` at the bundle the service serves.
