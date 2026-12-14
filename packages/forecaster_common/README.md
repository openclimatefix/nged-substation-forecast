# forecaster_common

**This package holds the inference code that the demand forecaster shares with the solar and wind
forecasters being built for the live service, so that no forecaster package imports another.** Each
forecaster package, such as `substation_demand_forecaster`, owns its own path from inputs to
forecast. Code moves here only when a second forecaster is known to need it.

- `nwp_ens_processing`: each ECMWF ensemble (ENS) member upsampled to half-hours at each site
  (`upsample_members`), and the member mean and population standard deviation of each run
  (`summarise_members`).
- `sun_position`: the sun's apparent zenith and azimuth from pvlib's solar position algorithm (SPA),
  with the constants the research repository used.
- `mixture_quantiles`: the quantile levels of each row's Gaussian mixture, read off the mixture's
  cumulative distribution function (CDF) by bisection.
