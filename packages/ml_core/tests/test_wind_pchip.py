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


def _reference_pchip(*, x: np.ndarray, y: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Copy of `pchip()` in research's bundle check, the specification of the wind arithmetic.

    Source: data/ml-experiments/00817-bundle-library-pins-2026-12/wind/2026-12/reference_check.py
    """
    h = np.diff(x)
    delta = np.diff(y, axis=0) / h[:, None]
    slope = np.zeros_like(y)
    for k in range(1, len(x) - 1):
        d0, d1 = delta[k - 1], delta[k]
        w1, w2 = 2 * h[k] + h[k - 1], h[k] + 2 * h[k - 1]
        same = d0 * d1 > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            harmonic = (w1 + w2) / (w1 / d0 + w2 / d1)
        slope[k] = np.where(same, harmonic, 0.0)

    def edge(h0: float, h1: float, m0: np.ndarray, m1: np.ndarray) -> np.ndarray:
        d = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
        d = np.where(np.sign(d) != np.sign(m0), 0.0, d)
        return np.where((np.sign(m0) != np.sign(m1)) & (np.abs(d) > 3 * np.abs(m0)), 3 * m0, d)

    slope[0] = edge(h[0], h[1], delta[0], delta[1])
    slope[-1] = edge(h[-1], h[-2], delta[-1], delta[-2])
    index = np.clip(np.searchsorted(x, targets, side="right") - 1, 0, len(x) - 2)
    t = ((targets - x[index]) / h[index])[:, None]
    hh = h[index][:, None]
    h00, h10 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t
    h01, h11 = -2 * t**3 + 3 * t**2, t**3 - t**2
    return (
        h00 * y[index] + h10 * hh * slope[index] + h01 * y[index + 1] + h11 * hh * slope[index + 1]
    )


def _wind(result: pl.DataFrame) -> np.ndarray:
    """Return the wind columns as a float64 array, with null as NaN."""
    return result.select(WIND_COMPONENT_COLUMNS).fill_null(np.nan).to_numpy().astype(np.float64)


def test_pchip_matches_scipy_across_the_change_from_3_to_6_hourly_steps() -> None:
    values = _member_values(seed=1)
    result = _upsample(_native(hours=_ENS_HOURS, values=values), pchip=True)
    targets = _grid_hours(result)
    assert targets[-1] == 216.0
    expected = np.stack(
        [_oracle(hours=_ENS_HOURS, values=values[:, i], targets=targets) for i in range(4)], axis=1
    )
    np.testing.assert_allclose(_wind(result), expected, rtol=0, atol=1e-9)


def test_pchip_matches_the_numpy_reference_of_the_research_bundle() -> None:
    values = _member_values(seed=2)
    result = _upsample(_native(hours=_ENS_HOURS, values=values), pchip=True)
    targets = _grid_hours(result)
    expected = _reference_pchip(x=_ENS_HOURS, y=values, targets=targets)
    np.testing.assert_allclose(_wind(result), expected, rtol=0, atol=1e-9)


def test_pchip_is_not_linear_between_stamps() -> None:
    values = _member_values(seed=3)
    native = _native(hours=_ENS_HOURS, values=values)
    largest_gap = np.abs(
        _wind(_upsample(native, pchip=True)) - _wind(_upsample(native, pchip=False))
    )
    assert largest_gap.max() > 0.1


def test_the_default_keeps_linear_wind_interpolation() -> None:
    values = _member_values(seed=4)
    native = _native(hours=_ENS_HOURS, values=values)
    default = _upsample_nwp_to_half_hourly(native.lazy()).collect().sort(*_KEYS)
    assert_frame_equal(default, _upsample(native, pchip=False))
    targets = _grid_hours(default)
    linear = np.stack([np.interp(targets, _ENS_HOURS, values[:, i]) for i in range(4)], axis=1)
    np.testing.assert_allclose(_wind(default), linear, rtol=0, atol=1e-12)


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


def test_two_stamps_interpolate_linearly() -> None:
    hours = np.array([0.0, 6.0])
    values = np.array([[1.0, -2.0, 0.0, 8.0], [4.0, 2.0, 0.0, -4.0]])
    result = _upsample(_native(hours=hours, values=values), pchip=True)
    targets = _grid_hours(result)
    linear = np.stack([np.interp(targets, hours, values[:, i]) for i in range(4)], axis=1)
    np.testing.assert_allclose(_wind(result), linear, rtol=0, atol=1e-12)


def test_one_stamp_is_returned_only_at_its_own_half_hour() -> None:
    hours = np.array([0.0, 3.0, 6.0])
    values = np.full((3, 4), np.nan)
    values[1] = [3.0, 4.0, 5.0, 6.0]
    result = _upsample(_native(hours=hours, values=values), pchip=True)
    at_stamp = result["valid_time"] == _INIT + timedelta(hours=3)
    assert result.filter(at_stamp).select(WIND_COMPONENT_COLUMNS).row(0) == (3.0, 4.0, 5.0, 6.0)
    assert result.filter(~at_stamp).select(WIND_COMPONENT_COLUMNS).null_count().row(0) == (12,) * 4


def test_no_stamps_give_null_wind_and_keep_the_other_columns() -> None:
    hours = np.array([0.0, 3.0, 6.0])
    result = _upsample(_native(hours=hours, values=np.full((3, 4), np.nan)), pchip=True)
    assert result.select(WIND_COMPONENT_COLUMNS).null_count().row(0) == (13,) * 4
    assert result["temperature_2m"].null_count() == 0


def test_an_interior_null_or_nan_is_skipped() -> None:
    values = _member_values(seed=6)
    nulls = (
        _native(hours=_ENS_HOURS, values=values)
        .with_row_index()
        .with_columns(
            pl.when(pl.col("index").is_in([7, 30, 52]))
            .then(None)
            .otherwise(pl.col(name))
            .alias(name)
            for name in WIND_COMPONENT_COLUMNS
        )
    )
    nulls = nulls.with_columns(
        wind_u_10m=pl.when(pl.col("index") == 20).then(float("nan")).otherwise("wind_u_10m")
    ).drop("index")
    result = _upsample(nulls, pchip=True)
    targets = _grid_hours(result)
    missing = values.copy()
    missing[[7, 30, 52]] = np.nan
    missing[20, 0] = np.nan
    expected = np.stack(
        [_oracle(hours=_ENS_HOURS, values=missing[:, i], targets=targets) for i in range(4)], axis=1
    )
    np.testing.assert_allclose(_wind(result), expected, rtol=0, atol=1e-9)
    # The interpolant bridges the gap at stamp 30 (90 hours) rather than leaving it null.
    assert not np.isnan(_wind(result)[targets == 90.0]).any()


def test_half_hours_beyond_the_last_non_null_stamp_are_null() -> None:
    values = _member_values(seed=7)
    values[-5:] = np.nan
    values[:2] = np.nan
    result = _upsample(_native(hours=_ENS_HOURS, values=values), pchip=True)
    targets = _grid_hours(result)
    wind = _wind(result)
    inside = (targets >= _ENS_HOURS[2]) & (targets <= _ENS_HOURS[-6])
    assert np.isnan(wind[~inside]).all()
    assert not np.isnan(wind[inside]).any()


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


def test_an_interval_ending_off_the_half_hour_grid_is_null_rather_than_extrapolated() -> None:
    # The stamp at 4.25 hours lies between half-hours, so the grid rows from 4.5 to 8.5 hours
    # have no bracketing pair of stamps on the grid.
    hours = np.array([0.0, 3.0, 4.25, 9.0, 12.0])
    values = np.tile(np.array([[1.0], [5.0], [2.0], [7.0], [3.0]]), (1, 4))
    result = _upsample(_native(hours=hours, values=values), pchip=True)
    targets = _grid_hours(result)
    wind = _wind(result)
    off_grid = (targets > 4.25) & (targets < 9.0)
    assert np.isnan(wind[off_grid]).all()
    assert not np.isnan(wind[~off_grid]).any()
