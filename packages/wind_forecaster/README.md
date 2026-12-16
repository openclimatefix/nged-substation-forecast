# wind_forecaster

**This package computes the forecast of Wind farm neural net v2 for the metered wind farms, from an
exported bundle and production's own `nwp` table.** The neural network reads no power data.

Wind farm neural net v2 is trained in the research repository,
[nged-ml-research](https://github.com/openclimatefix/nged-ml-research), which exports one bundle per
refit: the weights of each seed, the standardisers, the column order, the fill values of a masked
row, every constant of the recipe, and golden fixtures. The package imports nothing from the
research repository. The package takes the interpolation and summary of the ECMWF ensemble (ENS)
members and the mixture quantile read-out from `forecaster_common`, and the wind speed and bearing
from `weather_utils`.

The [released wind bundles](https://openclimatefix.github.io/nged-substation-forecast/live_service/operations/#released-wind-bundles)
table in the operations guide maps each release to the research experiments and the research commit
that trained the release.

**One neural network serves every half-hour, missing weather included.** The neural network was
trained with some weather masked, so a half-hour whose weather the run in use does not supply is a
masked row: its weather inputs take the bundle's fill values, its `masked` input is 1.0, and its
quantiles are read with a wider spread. The package has no climatology table.

**The modules run in the order of the forecast:**

- `bundle`: reads a bundle into a frozen `WindFarmBundle`, and raises `ValueError` on a format
  version, a component kind, a column, or a constant that the code does not implement.
- `inputs`: the input columns of one forecast, per farm and half-hour, and which rows are masked.
- `forecast`: the forward pass of every seed, the read-out of the quantiles, the seed average, and
  the quantiles in megawatts.
- `serving`: `ServedWindFarms`, the adapter that lets the live forecast asset serve the bundle
  through `forecaster_common.served.ServedForecaster`: what the forecast reads, how it prepares the
  input columns, and the run of the neural network.

**The golden tests compare every stage with a bundle's fixtures, and run only when the bundle
directory `<bundles_path>/wind_farm` holds fixtures.** `BUNDLES_PATH` sets the bundles directory,
which otherwise defaults to `bundles` under the local artifacts folder:

```bash
BUNDLES_PATH=/path/to/bundles uv run pytest tests/test_wind_forecaster_golden.py
```

**Run the golden tests locally before merging any change to `inputs` or `forecast`.** The golden
tests skip in CI, because CI has no bundle.
