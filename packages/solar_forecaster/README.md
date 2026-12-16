# solar_forecaster

**This package computes the forecast of Solar farm neural net v1 for the metered solar farms, from
an exported bundle and production's own `nwp` table.** The neural network reads no power data.

Solar farm neural net v1 is trained in the research repository,
[nged-ml-research](https://github.com/openclimatefix/nged-ml-research), which exports one bundle per
monthly refit: the weights of each seed of each stage, the standardisers, the column order, every
constant of the recipe, each farm's climatology quantiles, and golden fixtures. The package imports
nothing from the research repository. The package takes the summary of the ECMWF ensemble (ENS)
members, the sun position, and the mixture quantile read-out from `forecaster_common`.

The [released solar bundles](https://openclimatefix.github.io/nged-substation-forecast/live_service/operations/#released-solar-bundles)
table in the operations guide maps each release to the research experiments and the research commit
that trained the release.

**The modules run in the order of the forecast:**

- `bundle`: reads a bundle into a frozen `SolarFarmBundle`, and raises `ValueError` on a format
  version, a component kind, a column, or a constant that the code does not implement.
- `inputs`: the input columns of one forecast, per farm and half-hour, and whether a weather run
  covers each half-hour.
- `forecast`: each stage's forward pass and seed average, and the assembly of the quantiles in
  megawatts, with the climatology fallback and the night zeros.
- `degradation`: the message of the `climatology_rows` check, which reports the daylight
  half-hours that took the climatology table although a weather run covered them.
- `serving`: `ServedSolarFarms`, the adapter that lets the live forecast asset serve the bundle
  through `forecaster_common.served.ServedForecaster`: what the forecast reads, how it prepares the
  input columns, and the run of both stages.

**The golden tests compare every stage with a bundle's fixtures, and run only when the bundle
directory `<bundles_path>/solar_farm` holds fixtures.** `BUNDLES_PATH` sets the bundles directory,
which otherwise defaults to `bundles` under the local artifacts folder:

```bash
BUNDLES_PATH=/path/to/bundles uv run pytest tests/test_solar_forecaster_golden.py
```

**Run the golden tests locally before merging any change to `inputs` or `forecast`.** The golden
tests skip in CI, because CI has no bundle.
