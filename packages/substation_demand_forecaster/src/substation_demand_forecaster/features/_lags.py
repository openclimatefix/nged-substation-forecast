"""The day-lag and week-lag power columns."""

import numpy as np
import polars as pl

from substation_demand_forecaster.bundle import LagConfig, PrimarySubstationBundle
from substation_demand_forecaster.features._common import STEPS_PER_DAY
from substation_demand_forecaster.features._time import half_hour_index


def lag_indices(
    *, target_index: np.ndarray, origin_index: np.ndarray, lags: LagConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Return the day and week lag half-hour indices of each target.

    The day lag is the latest same-half-hour-of-day reading at least `cap_steps` before the
    origin; the week lag the latest same-half-hour-of-week reading.
    """
    newest = origin_index - lags.cap_steps
    gap = target_index - newest
    day = target_index - STEPS_PER_DAY * np.ceil(gap / STEPS_PER_DAY).astype(np.int64)
    week = target_index - lags.week_steps * np.ceil(gap / lags.week_steps).astype(np.int64)
    return day, week


def lag_columns(
    *, power: np.ndarray, lag_index: np.ndarray, target_index: np.ndarray, which: int,
    bundle: PrimarySubstationBundle,
) -> np.ndarray:  # fmt: skip
    """Return one lag's standardised value, missing flag, and age code, float32 (rows, 3).

    A missing lag (no cleaned reading, or a negative index) reads value 0, flag 1, and the largest
    age code, the encoding the neural network was trained with.

    Args:
        power: The lag's cleaned power as a fraction of effective capacity, NaN when missing.
        lag_index: The lag's half-hour index.
        target_index: The target's half-hour index.
        which: 0 for the day lag, 1 for the week lag.
        bundle: The bundle's lag rule and statistics.

    Returns:
        Float32 (rows, 3).
    """
    config = bundle.lags
    missing = ~np.isfinite(power) | (lag_index < 0)
    mean = np.float64(bundle.standardisers.lag_mean[which])
    std = max(np.float64(bundle.standardisers.lag_std[which]), np.float64(config.std_floor))
    z = np.clip((power.astype(np.float64) - mean) / std, -config.clip_sd, config.clip_sd)
    age = (target_index - lag_index) * 0.5 / config.age_scale_hours
    missing_age = (config.missing_age_code_day, config.missing_age_code_week)[which]
    out = np.zeros((len(power), 3), dtype=np.float32)
    out[:, 0] = np.where(missing, 0.0, z)
    out[:, 1] = missing
    out[:, 2] = np.where(missing, missing_age, age)
    return out


def _power_on_half_hour_window(
    *, cleaned_power: pl.DataFrame, bundle: PrimarySubstationBundle, first: int, length: int
) -> np.ndarray:
    """Return each Primary's cleaned power over effective capacity on a half-hour window.

    Args:
        cleaned_power: `time_series_id`, `time`, and `power` of the cleaned readings.
        bundle: The bundle's Primaries and their effective capacities.
        first: The window's first half-hour index.
        length: The window's length in half-hours.

    Returns:
        Float32 (primaries, length), covering half-hour indices `first` to `first + length - 1`.
    """
    frame = (
        cleaned_power.select("time_series_id", "time", "power")
        .join(
            bundle.primaries.select("time_series_id", "primary_index", "effective_capacity_mw"),
            on="time_series_id",
            how="inner",
        )
        .with_columns(position=pl.col("time").dt.epoch("us"))
    )
    position = half_hour_index(frame["position"].to_numpy()) - first
    inside = (position >= 0) & (position < length)
    out = np.full((bundle.primaries.height, length), np.nan, dtype=np.float32)
    fraction = frame["power"].cast(pl.Float64) / frame["effective_capacity_mw"]
    out[frame["primary_index"].to_numpy()[inside], position[inside]] = fraction.to_numpy()[inside]
    return out
