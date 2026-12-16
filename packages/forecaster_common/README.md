# forecaster_common

**This package holds the inference code that the demand, solar, and wind forecasters of the live
service share.** Each forecaster package, such as
`substation_demand_forecaster`, owns its own code path from inputs to forecast. `forecaster_common`
only contains code that is used by two or more forecasters.

- `bundle`: the header every research bundle shares. `read_bundle_header` checks the format
  version, the single component, and its kind, and returns a `BundleHeader` holding the bundle's
  `BundleRelease`. `check` and `check_quantile_levels` raise `ValueError` for a constant the code
  does not implement.
- `nwp_ens_processing`: each ECMWF ensemble (ENS) member upsampled to half-hours at each site
  (`upsample_members`), the member mean and population standard deviation of each run
  (`summarise_members`), and the names of the wind components (`WIND_COMPONENTS_10M` and
  `WIND_COMPONENT_COLUMNS`).
- `sun_position`: the sun's apparent zenith and azimuth from pvlib's solar position algorithm (SPA),
  with the constants the research repository used.
- `mixture_quantiles`: the quantile levels of each row's Gaussian mixture, read off the mixture's
  cumulative distribution function (CDF) by bisection.
- `served`: the `ServedForecaster` interface that the generic live forecast asset drives. A
  package's adapter around its bundle satisfies it. The module also holds the standard `ServedSites`
  frame, the `WeatherNeeds` of a forecaster, and the `PreparedForecast` that carries a forecast's
  input checks and its `run` closure.
- `weather_run`: the choice of the 00Z ENS run a forecast uses (`choose_weather_run`) and the checks
  on that run (`weather_checks`, `describe_run_faults`).
- `delivery`: the conversion of quantiles in megawatts into `PowerForecast` rows
  (`delivery_rows`): the clamp, the 14-day window, and the contract columns.
