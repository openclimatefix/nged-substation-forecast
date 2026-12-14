"""Tests of the sun position against pvlib's own `Location.get_solarposition`."""

from datetime import datetime, timedelta

import numpy as np
from forecaster_common.sun_position import solar_position
from pvlib.atmosphere import alt2pres
from pvlib.location import Location

_LATITUDE, _LONGITUDE, _ALTITUDE_M = 52.2, -2.1, 180.0
# Naive UTC, because numpy's datetime64 has no time zone.
_STAMPS = np.array(
    [datetime(2026, 6, 21) + timedelta(minutes=15 + 30 * k) for k in range(48)],
    dtype="datetime64[us]",
)


def _reference(location: Location) -> np.ndarray:
    position = location.get_solarposition(_STAMPS)
    return np.stack([position["apparent_zenith"].to_numpy(), position["azimuth"].to_numpy()])


def test_a_sites_altitude_and_pressure_match_pvlibs_location() -> None:
    out = solar_position(
        microseconds=_STAMPS.astype(np.int64),
        latitude=_LATITUDE,
        longitude=_LONGITUDE,
        altitude_m=_ALTITUDE_M,
        pressure_pa=alt2pres(_ALTITUDE_M),
    )
    reference = _reference(Location(_LATITUDE, _LONGITUDE, altitude=_ALTITUDE_M))
    np.testing.assert_allclose(out, reference, rtol=0, atol=1e-7)


def test_the_defaults_are_sea_level() -> None:
    out = solar_position(
        microseconds=_STAMPS.astype(np.int64), latitude=_LATITUDE, longitude=_LONGITUDE
    )
    reference = _reference(Location(_LATITUDE, _LONGITUDE, altitude=0.0))
    np.testing.assert_allclose(out, reference, rtol=0, atol=1e-7)
    # Refraction at the higher site's lower pressure lifts the low sun by less.
    high = solar_position(
        microseconds=_STAMPS.astype(np.int64),
        latitude=_LATITUDE,
        longitude=_LONGITUDE,
        altitude_m=_ALTITUDE_M,
        pressure_pa=alt2pres(_ALTITUDE_M),
    )
    assert not np.array_equal(out, high)
