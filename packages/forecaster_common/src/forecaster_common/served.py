"""The interface between the live forecast asset and a forecaster package that serves a bundle.

The asset knows Dagster, Delta Lake, Sentry, and the delivery contract. A forecaster package
knows its bundle, its input columns, and its neural network. A package's adapter around its
bundle satisfies `ServedForecaster`. One generic asset drives every package through
`ServedForecaster`.

The forecast runs in two phases, so that every input degradation reaches Sentry before the neural
network runs. `ServedForecaster.prepare` builds the inputs and returns the input checks with a
`run` closure. The asset sends the checks' reports, and then calls `run`, which runs the neural
network and returns the output checks.
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Protocol, runtime_checkable

import patito as pt
import polars as pl

from forecaster_common.bundle import BundleRelease

type Check = Callable[[], str | None]
"""A degradation check: returns the degradation's message, or `None` when nothing is degraded.

A check computes its values inside the callable, so the asset's `guarded` catches a bug in that
computation. The asset puts its own name in front of the message."""

type Checks = dict[str, Check]
"""The degradation checks, keyed by the kind of degradation, which names the Sentry issue."""

type MetadataValue = str | int | float | bool
type Metadata = dict[str, MetadataValue | Callable[[], MetadataValue]]
"""Run metadata. A value that is a callable is evaluated under `guarded`, and its key is left out
if the callable raises."""


@dataclass(frozen=True)
class WeatherNeeds:
    """The ECMWF ensemble (ENS) rows a forecaster reads from the `nwp` table."""

    columns: tuple[str, ...]
    """The weather columns to read."""
    cells: frozenset[int]
    """The H3 cells of the sites."""
    oldest_run_days: int
    """How many days before the day's run the read reaches."""
    day_run_missing_sentence: str
    """The sentence that ends both `day_run_missing` messages, for a forecast from an older run and
    for a forecast from no run: what the forecaster does with the half-hours that lack weather."""
    day_run_incomplete_sentence: str
    """The sentence that ends the `day_run_incomplete` message: what the forecaster does with the
    weather of a run that falls short of a whole run."""


class ServedSites(pt.Model):
    """The standard sites frame, with one row per site a bundle forecasts.

    Each package maps its own site file to this frame and keeps the columns its own features need
    on its bundle's own fields.
    """

    time_series_id: int = pt.Field(dtype=pl.Int32, unique=True)
    capacity_mw: float = pt.Field(
        dtype=pl.Float64, description="The capacity that scales the neural network's output."
    )
    unit: Literal["MW", "MVA"] = pt.Field(dtype=pl.String)
    max_fraction_of_capacity: float | None = pt.Field(
        dtype=pl.Float64,
        description=(
            "The bundle's upper bound on each quantile, as a fraction of `capacity_mw`; null when"
            " the bundle sets none."
        ),
    )


@dataclass(frozen=True)
class ServedForecast:
    """What `PreparedForecast.run` returns."""

    quantiles_mw: pl.DataFrame
    """`time_series_id` (Int32), `valid_time` (Datetime, UTC), and one Float64 column per
    `POWER_FCST_QUANTILE_COLUMNS` entry, in megawatts or megavolt-amperes."""
    checks: Checks
    metadata: Metadata


@dataclass(frozen=True)
class PreparedForecast:
    """The inputs of one forecast, built and ready to run."""

    checks: Checks
    metadata: Metadata
    weather_init_time: datetime | None
    """The 00Z run that the forecast actually uses, which may differ from the run the asset chose;
    `None` for a forecast with no weather run."""
    run: Callable[[], ServedForecast]
    """Runs the neural network on the prepared inputs. The closure holds the inputs."""


@runtime_checkable
class ServedForecaster(Protocol):
    """A forecaster that the generic live forecast asset can serve, wrapping a package's bundle."""

    @property
    def release(self) -> BundleRelease:
        """Which refit of which research code the bundle is."""
        ...

    @property
    def weather(self) -> WeatherNeeds | None:
        """What to read from the `nwp` table, or `None` for a forecaster that reads no weather."""
        ...

    @property
    def sites(self) -> pt.DataFrame[ServedSites]:
        """The sites the bundle forecasts, in the standard sites frame."""
        ...

    def power_window(self, nwp_init_time: datetime) -> tuple[datetime, datetime] | None:
        """Return the window `(lo, hi]` of cleaned power that `prepare` reads, or `None`.

        `lo` is excluded and `hi` is included. A package that reads no power returns `None`.

        Args:
            nwp_init_time: The day's 00Z run.

        Returns:
            The window, or `None`.
        """
        ...

    def prepare(
        self,
        *,
        nwp_init_time: datetime,
        weather_init_time: datetime | None,
        weather: pl.DataFrame | None,
        cleaned_power: pl.DataFrame | None,
    ) -> PreparedForecast:
        """Build the inputs of the forecast from one origin.

        Args:
            nwp_init_time: The day's 00Z run, which sets the forecast's origin.
            weather_init_time: The run the asset chose by `choose_weather_run`, or `None`.
            weather: The native ENS rows that the forecaster's `weather` property names, or `None`
                when that property is `None`.
            cleaned_power: The cleaned power in `power_window`, or `None` when that is `None`.

        Returns:
            The inputs' checks and metadata, the run the forecast uses, and the neural network's
            run.
        """
        ...
