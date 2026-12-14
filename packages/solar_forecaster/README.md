# solar_forecaster

**This package computes the forecast of Solar farm neural net v1 for the metered solar farms, from
an exported bundle and production's own `nwp` table.** The model has two stages, and every
daylight half-hour a weather run covers passes through both. The first stage, `weather_to_power`,
reads the ECMWF ensemble (ENS) mean weather and the sun's position and emits a Gaussian mixture over
the farm's power. The second stage, the calibrator, keeps that mixture's median and rescales its
other quantiles from the ENS spread, the lead, the sun's elevation, and the day of year. The model
reads no power data.

The model is trained in the research repository,
[nged-ml-research](https://github.com/openclimatefix/nged-ml-research), which exports one bundle per
monthly refit: the weights of each seed of each stage, the standardisers, the column order, every
constant of the recipe, each farm's climatology quantiles, and golden fixtures. The package imports
nothing from the research repository. It takes the ENS member summary, the sun position, and the
mixture quantile read-out from `forecaster_common`.

**The modules run in the order of the forecast:**

- `bundle`: reads a bundle into a frozen `SolarBundle`, and raises `ValueError` on a format version,
  a component kind, a column, or a constant that the code does not implement.
- `inputs`: the input columns of one forecast, per farm and half-hour, and whether a weather run
  covers each half-hour.
- `forecast`: each stage's forward pass and seed average, and the assembly of the quantiles in
  megawatts, with the climatology fallback and the night zeros.

**The golden tests compare every stage with a bundle's fixtures, and run only when the bundle
directory that `Settings().solar_bundle_path` names holds fixtures.** `SOLAR_BUNDLE_PATH` sets that
path, which otherwise defaults to `solar_bundle` under the local artifacts folder:

```bash
SOLAR_BUNDLE_PATH=/path/to/bundle uv run pytest tests/test_solar_forecaster_golden.py
```

**Run the golden tests locally before merging any change to `inputs` or `forecast`.** The golden
tests skip in CI, because CI has no bundle.
