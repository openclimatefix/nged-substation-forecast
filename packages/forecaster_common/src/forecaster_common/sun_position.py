"""The sun's position from pvlib's solar position algorithm (SPA), at research's constants."""

from typing import Final

import numpy as np
from pvlib import spa

_SPA_PRESSURE_MBAR: Final[float] = 1013.25
_SPA_TEMPERATURE_C: Final[float] = 12.0
_SPA_ATMOSPHERIC_REFRACTION_DEG: Final[float] = 0.5667
_SPA_DELTA_T_S: Final[float] = 67.0
"""`pvlib.solarposition.get_solarposition`'s defaults at sea level, as the research repository used.

`get_solarposition` passes no `delta_t`, so `spa_python` uses the fixed default of 67 seconds rather
than the year's estimate.
"""


# Production computes the sun's position twice: here, with pvlib's SPA, and in
# `ml_core.features._radiation._half_hour_clear_sky`, with a NOAA approximation. Issue #1744
# (https://github.com/openclimatefix/nged-substation-forecast/issues/1744), under the v1.1 epic,
# tracks refactoring the two into one shared sun-position function.
def solar_position(*, microseconds: np.ndarray, latitude: float, longitude: float) -> np.ndarray:
    """Return the apparent zenith and azimuth in degrees at UTC timestamps, shape (2, n).

    Args:
        microseconds: UTC timestamps in microseconds since the Unix epoch.
        latitude: Degrees north.
        longitude: Degrees east.

    Returns:
        Float64 (2, n): the apparent zenith, then the azimuth.
    """
    position = spa.solar_position(
        microseconds.astype(np.float64) / 1e6,
        latitude,
        longitude,
        0.0,
        _SPA_PRESSURE_MBAR,
        _SPA_TEMPERATURE_C,
        _SPA_DELTA_T_S,
        _SPA_ATMOSPHERIC_REFRACTION_DEG,
    )
    apparent_zenith, azimuth = position[0], position[4]
    return np.stack([apparent_zenith, azimuth])
