"""The sun's position from pvlib's solar position algorithm (SPA), at research's constants."""

from typing import Final

import numpy as np
from pvlib import spa

_SEA_LEVEL_PRESSURE_PA: Final[float] = 101325.0
SPA_TEMPERATURE_C: Final[float] = 12.0
SPA_ATMOSPHERIC_REFRACTION_DEG: Final[float] = 0.5667
SPA_DELTA_T_S: Final[float] = 67.0
"""`pvlib.solarposition.get_solarposition`'s defaults, as the research repository used.

`get_solarposition` passes no `delta_t`, so `spa_python` uses the fixed default of 67 seconds rather
than the year's estimate.
"""


# Production computes the sun's position twice: here, with pvlib's SPA, and in
# `ml_core.features._radiation._half_hour_clear_sky`, with a NOAA approximation. Issue #1744
# (https://github.com/openclimatefix/nged-substation-forecast/issues/1744), under the v1.1 epic,
# tracks refactoring the two into one shared sun-position function.
def solar_position(
    *,
    microseconds: np.ndarray,
    latitude: float,
    longitude: float,
    altitude_m: float = 0.0,
    pressure_pa: float = _SEA_LEVEL_PRESSURE_PA,
) -> np.ndarray:
    """Return the apparent zenith and azimuth in degrees at UTC timestamps, shape (2, n).

    The defaults put the site at sea level, as the research code behind the demand forecaster did.
    `pvlib.location.Location(latitude, longitude).get_solarposition`, which the research code behind
    the solar forecaster called, looks the site's altitude up and sets the pressure from it, so the
    solar forecaster passes both.

    Args:
        microseconds: UTC timestamps in microseconds since the Unix epoch.
        latitude: Degrees north.
        longitude: Degrees east.
        altitude_m: The site's altitude in metres above sea level.
        pressure_pa: The air pressure at the site in pascals, which sets the refraction.

    Returns:
        Float64 (2, n): the apparent zenith, then the azimuth.
    """
    position = spa.solar_position(
        microseconds.astype(np.float64) / 1e6,
        latitude,
        longitude,
        altitude_m,
        # `spa.solar_position` takes millibars.
        pressure_pa / 100.0,
        SPA_TEMPERATURE_C,
        SPA_DELTA_T_S,
        SPA_ATMOSPHERIC_REFRACTION_DEG,
    )
    apparent_zenith, azimuth = position[0], position[4]
    return np.stack([apparent_zenith, azimuth])
