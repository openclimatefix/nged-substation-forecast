"""Half-hour index and native-origin helpers."""

from datetime import datetime

import numpy as np
import polars as pl

from substation_demand_forecaster.bundle import (
    HALF_HOUR_INDEX_START,
    HALF_HOUR_INDEX_STEP,
    PUBLICATION_DELAY,
)
from substation_demand_forecaster.features._common import (
    HALF_HOUR_INDEX_START_MICROSECONDS,
    STEP_MICROSECONDS,
)


def half_hour_index(microseconds: np.ndarray) -> np.ndarray:
    """Return research's half-hour index of UTC microsecond stamps (Int64)."""
    return ((microseconds - HALF_HOUR_INDEX_START_MICROSECONDS) // STEP_MICROSECONDS).astype(
        np.int64
    )


def _stamps_microseconds(half_hour_index: np.ndarray) -> np.ndarray:
    return HALF_HOUR_INDEX_START_MICROSECONDS + half_hour_index.astype(np.int64) * STEP_MICROSECONDS


def _series_of_microseconds(microseconds: np.ndarray) -> pl.Series:
    return pl.Series(microseconds).cast(pl.Datetime("us", "UTC"))


def native_origin(nwp_init_time: datetime) -> datetime:
    """Return the native origin of a 00Z ENS run: its initialisation time plus 9 hours."""
    return nwp_init_time + PUBLICATION_DELAY


def _origin_index(nwp_init_time: datetime) -> int:
    return int((native_origin(nwp_init_time) - HALF_HOUR_INDEX_START) / HALF_HOUR_INDEX_STEP)


def _stamp_microseconds(index: int) -> int:
    return HALF_HOUR_INDEX_START_MICROSECONDS + index * STEP_MICROSECONDS
