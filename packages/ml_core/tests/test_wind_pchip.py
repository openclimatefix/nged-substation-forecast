"""PCHIP interpolation of the wind components in the half-hourly upsampler."""

from datetime import UTC, datetime, timedelta
from typing import Final

import numpy as np
import polars as pl
import pytest
from ml_core.features._nwp import WIND_COMPONENT_COLUMNS, _upsample_nwp_to_half_hourly
from polars.testing import assert_frame_equal
from scipy.interpolate import PchipInterpolator

_INIT: Final[datetime] = datetime(2026, 3, 1, tzinfo=UTC)
_KEYS: Final[tuple[str, ...]] = ("nwp_init_time", "ensemble_member", "valid_time")
# ECMWF ENS steps: 3-hourly to 144 hours, then 6-hourly, so the spacing changes inside the run.
_ENS_HOURS: Final[np.ndarray] = np.array([*range(0, 145, 3), *range(150, 217, 6)], dtype=float)


def _member_values(*, seed: int) -> np.ndarray:
    """Return a wind trajectory per component with sign changes, flat stretches and extremes."""
    rng = np.random.default_rng(seed)
    values = rng.normal(scale=6.0, size=(len(_ENS_HOURS), len(WIND_COMPONENT_COLUMNS)))
    # A repeated value gives a zero secant, which must give a zero interior slope.
    values[10:13, 0] = 4.0
    return values


def _native(
    *,
    hours: np.ndarray,
    values: np.ndarray,
    members: int = 1,
    dtype: type[pl.DataType] = pl.Float64,
) -> pl.DataFrame:
    """Return native rows of one run, every member holding `values` (shape (stamps, 4))."""
    frames = [
        pl.DataFrame(
            {
                "nwp_init_time": [_INIT] * len(hours),
                "ensemble_member": [member] * len(hours),
                "valid_time": [_INIT + timedelta(hours=float(hour)) for hour in hours],
                **{name: values[:, i] for i, name in enumerate(WIND_COMPONENT_COLUMNS)},
                "temperature_2m": 10.0 + np.sin(hours / 7.0),
                "pressure_surface": 100_000.0 + 50.0 * np.cos(hours / 11.0),
            }
        )
        for member in range(members)
    ]
    return (
        pl.concat(frames)
        .with_columns(
            pl.col("nwp_init_time", "valid_time").cast(pl.Datetime("us", "UTC")),
            pl.col("ensemble_member").cast(pl.Int8),
        )
        .cast(dict.fromkeys((*WIND_COMPONENT_COLUMNS, "temperature_2m"), dtype))
    )


def _upsample(native: pl.DataFrame, *, pchip: bool) -> pl.DataFrame:
    return (
        _upsample_nwp_to_half_hourly(native.lazy(), pchip_wind_components=pchip)
        .collect()
        .sort(*_KEYS)
    )


def _grid_hours(result: pl.DataFrame) -> np.ndarray:
    return (result["valid_time"] - _INIT).dt.total_microseconds().to_numpy() / 3.6e9


def _oracle(*, hours: np.ndarray, values: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Return SciPy's PCHIP through the non-null stamps, NaN where the answer should be null."""
    present = ~np.isnan(values)
    hours, values = hours[present], values[present]
    out = np.full(len(targets), np.nan)
    if len(hours) == 1:
        out[targets == hours[0]] = values[0]
    elif len(hours) >= 2:
        inside = (targets >= hours[0]) & (targets <= hours[-1])
        out[inside] = PchipInterpolator(hours, values)(targets[inside])
    return out


def _wind(result: pl.DataFrame) -> np.ndarray:
    """Return the wind columns as a float64 array, with null as NaN."""
    return result.select(WIND_COMPONENT_COLUMNS).fill_null(np.nan).to_numpy().astype(np.float64)


@pytest.mark.parametrize("dtype", [pl.Float32, pl.Float64])
def test_pchip_leaves_every_other_column_and_every_dtype_unchanged(
    dtype: type[pl.DataType],
) -> None:
    native = _native(hours=_ENS_HOURS, values=_member_values(seed=5), members=3, dtype=dtype)
    with_pchip = _upsample(native, pchip=True)
    without = _upsample(native, pchip=False)
    assert with_pchip.schema == without.schema
    assert_frame_equal(
        with_pchip.drop(WIND_COMPONENT_COLUMNS), without.drop(WIND_COMPONENT_COLUMNS)
    )


def test_random_null_patterns_match_the_oracle_and_never_raise() -> None:
    rng = np.random.default_rng(8)
    members = 40
    values = _member_values(seed=9)
    native = _native(hours=_ENS_HOURS, values=values, members=members)
    # Member m keeps each stamp with a probability that falls from 1 to 0 across the members, so
    # the members range from complete runs down to runs with one, two, or no stamps.
    keep = rng.random((members, len(_ENS_HOURS))) < np.linspace(1.0, 0.0, members)[:, None]
    keep[1] = False
    keep[1, 5] = True
    keep[2] = False
    keep[2, [5, 9]] = True
    native = native.with_columns(
        pl.when(pl.Series(keep.ravel())).then(pl.col(name)).alias(name)
        for name in WIND_COMPONENT_COLUMNS
    )
    result = _upsample(native, pchip=True)
    for member in range(members):
        part = result.filter(pl.col("ensemble_member") == member)
        targets = _grid_hours(part)
        member_values = np.where(keep[member][:, None], values, np.nan)
        expected = np.stack(
            [
                _oracle(hours=_ENS_HOURS, values=member_values[:, i], targets=targets)
                for i in range(4)
            ],
            axis=1,
        )
        np.testing.assert_allclose(_wind(part), expected, rtol=0, atol=1e-9)
    assert result["temperature_2m"].null_count() == 0


def test_the_wind_components_are_linear_by_default() -> None:
    values = _member_values(seed=3)
    result = (
        _upsample_nwp_to_half_hourly(_native(hours=_ENS_HOURS, values=values).lazy())
        .collect()
        .sort(*_KEYS)
    )
    targets = _grid_hours(result)
    expected = np.stack(
        [np.interp(targets, _ENS_HOURS, values[:, i]) for i in range(4)],
        axis=1,
    )
    np.testing.assert_allclose(_wind(result), expected, rtol=0, atol=1e-9)
