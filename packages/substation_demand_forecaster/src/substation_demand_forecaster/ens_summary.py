"""The 51-member ECMWF ensemble (ENS) summary that the Primary substation neural net v1 reads.

Each member is interpolated to half-hours on its own, wind speed is derived from each member's
interpolated components, and only then are the member mean and the population standard deviation
taken. The order matters because averaging the members first biases the wind speed, as
`forecaster_common.nwp_ens_processing` records.
"""

from typing import Final

import patito as pt
import polars as pl
from contracts.weather_schemas import Nwp, NwpSite
from forecaster_common.nwp_ens_processing import summarise_members, upsample_members

from substation_demand_forecaster.bundle import PUBLICATION_DELAY, SUMMARY_HORIZON

WEATHER_VARIABLES: Final[tuple[str, ...]] = (
    "shortwave",
    "longwave",
    "temperature_2m",
    "dew_point_temperature_2m",
    "pressure_surface",
    "precipitation",
    "wind_speed_10m",
)
"""The seven weather variables, in the neural network's column order."""

SOURCE_COLUMNS: Final[dict[str, str]] = {
    "shortwave": "downward_short_wave_radiation_flux_surface",
    "longwave": "downward_long_wave_radiation_flux_surface",
    "temperature_2m": "temperature_2m",
    "dew_point_temperature_2m": "dew_point_temperature_2m",
    "pressure_surface": "pressure_surface",
    "precipitation": "precipitation_surface",
}
"""The `nwp` column behind each weather variable that the table serves directly."""

WIND_COMPONENTS: Final[tuple[str, str]] = ("wind_u_10m", "wind_v_10m")

SUMMARY_COLUMNS: Final[tuple[str, ...]] = tuple(
    f"{statistic}_{variable}" for statistic in ("mean", "std") for variable in WEATHER_VARIABLES
)
"""The 14 summary columns: the seven means, then the seven standard deviations."""


def summarise_runs(nwp: pl.LazyFrame, primaries: pl.DataFrame) -> pl.LazyFrame:
    """Return the ENS member mean and population standard deviation of each run, per Primary.

    Precipitation is returned as stored; the input matrix applies `log1p` to it.

    Args:
        nwp: Rows of the `nwp` table with `h3_index`, `init_time`, `ensemble_member`,
            `valid_time`, and the `SOURCE_COLUMNS` and `WIND_COMPONENTS` values, for one or more
            runs of one weather model.
        primaries: `PrimarySubstationBundle.primaries`; each Primary takes the weather of its H3
            cell.

    Returns:
        One row per (`nwp_init_time`, `time_series_id`, `valid_time`) for valid times after the
        run's native origin (initialisation time plus `PUBLICATION_DELAY`) up to `SUMMARY_HORIZON`
        after it: `nwp_init_time` and `valid_time` (Datetime, UTC), `time_series_id` (Int32), and
        the `SUMMARY_COLUMNS` (Float32).
    """
    half_hourly = upsample_members(
        nwp=pt.LazyFrame.from_existing(nwp).set_model(Nwp),
        sites=pt.DataFrame(primaries.select(NwpSite.columns)).set_model(NwpSite),
        source_columns=SOURCE_COLUMNS | {component: component for component in WIND_COMPONENTS},
    )
    u, v = (pl.col(component) for component in WIND_COMPONENTS)
    # `PUBLICATION_DELAY` makes nothing wait for a run: the asset passes the freshest usable run on
    # disk. Run init + 9 hours is the native origin O, 09:00 UTC, at which research trained the
    # neural net to treat the 00Z run as available. Lead times, lag ages, and the half-hour indices
    # the lags pick all count from O, so counting from the run's real arrival time would shift
    # every input away from what the neural net saw in training. The summary keeps valid times in
    # (O, O + `SUMMARY_HORIZON`], the 351 hours research summarised.
    return summarise_members(
        half_hourly.with_columns(wind_speed_10m=(u**2 + v**2).sqrt()),
        variables=WEATHER_VARIABLES,
        origin_offset=PUBLICATION_DELAY,
        horizon=SUMMARY_HORIZON,
    )
