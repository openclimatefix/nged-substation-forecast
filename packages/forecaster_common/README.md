# forecaster_common

**This package holds the inference code that the demand forecaster shares with the solar and wind
forecasters being built for the live service, so that no forecaster package imports another.** Each
forecaster package, such as `substation_demand_forecaster`, owns its own path from inputs to
forecast; code moves here only when a second forecaster is known to need it.

- `ens_summary`: the member mean and population standard deviation of each ECMWF ensemble (ENS)
  run, per site and half-hour, with a step between the upsample and the summary where the caller
  derives its own per-member variables.
- `sun_position`: the sun's apparent zenith and azimuth from pvlib's solar position algorithm (SPA),
  with the constants research used.
- `mixture_quantiles`: the quantile levels of each row's Gaussian mixture, read off its cumulative
  distribution function by bisection.

The package pins `pvlib` and `torch` to the versions research trains with, because a different
version can change the sun columns or the quantiles a bundle was trained to produce.
