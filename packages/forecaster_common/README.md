# forecaster_common

**This package holds the inference code that the demand forecaster shares with the solar and wind
forecasters being built for the live service.** Each forecaster package, such as
`substation_demand_forecaster`, owns its own code path from inputs to forecast. `forecaster_common`
only contains code that is used by two or more forecasters.

- `bundle`: the header every research bundle shares. `read_bundle_header` reads `manifest.json` and
  `config.json`, checks the format version, the single component, and its kind, and returns a
  `BundleHeader`: the component's manifest entry, the shared file paths, the parsed config, and a
  `BundleRelease` (release number, research commit, refit month, and refit time). `check` and
  `check_quantile_levels` raise `ValueError` for a constant the code does not implement.
- `nwp_ens_processing`: each ECMWF ensemble (ENS) member upsampled to half-hours at each site
  (`upsample_members`), and the member mean and population standard deviation of each run
  (`summarise_members`).
- `sun_position`: the sun's apparent zenith and azimuth from pvlib's solar position algorithm (SPA),
  with the constants the research repository used.
- `mixture_quantiles`: the quantile levels of each row's Gaussian mixture, read off the mixture's
  cumulative distribution function (CDF) by bisection.
