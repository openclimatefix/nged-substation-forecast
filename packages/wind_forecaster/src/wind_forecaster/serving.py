"""The wind forecast as the live service runs it: what it reads, prepares, and runs.

`ServedWindFarms` wraps a `WindFarmBundle` and satisfies
`forecaster_common.served.ServedForecaster`. `prepare_forecast` builds the input columns, and the
closure it returns runs the neural network on every row. The package adds no check of its own: the
shared weather checks name the missing or incomplete run behind most masked rows, and the
`n_masked_rows` metadata counts every masked row. A row masked only because the weather summary is
not finite although every weather value the checks read is finite, such as a wind speed of 1e30 that
overflows `Float32`, reaches no check and shows only in `n_masked_rows`.
"""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Final

import patito as pt
import polars as pl
from forecaster_common.bundle import BundleRelease
from forecaster_common.served import PreparedForecast, ServedForecast, ServedSites, WeatherNeeds

from wind_forecaster.bundle import WindFarmBundle, load_bundle
from wind_forecaster.forecast import network_quantiles, quantiles_mw
from wind_forecaster.inputs import WEATHER_COLUMNS, InputMatrix, build_inputs

OLDEST_WEATHER_RUN_DAYS: Final[int] = 13
"""How many days before the day's run the `nwp` read reaches.

A row takes a run's weather up to 347.5 hours after the run, so a run 13 days old still supplies
every half-hour of the forecast's first day except the last, and a run 14 days old supplies no
half-hour of the forecast."""

DAY_RUN_MISSING_SENTENCE: Final[str] = (
    "Every half-hour past the last step of the run used or more than 347.5 hours after that run,"
    " and every half-hour when no run is usable, is a masked row. The wind neural network"
    " forecast each masked row from the bundle's fill values in place of the weather inputs, with"
    " a spread that is wider on average."
)
"""The sentence that ends the shared `day_run_missing` messages."""

DAY_RUN_INCOMPLETE_SENTENCE: Final[str] = (
    "The asset masked every half-hour of every farm that ends after the last native step before"
    " the run's first missing step. The wind neural network forecast each masked row from the"
    " bundle's fill values in place of the weather inputs, with a spread that is wider on average."
    " A fault at the 360-hour step alone masks no half-hour."
)
"""The sentence that ends the shared `day_run_incomplete` message."""


def weather_needs(bundle: WindFarmBundle) -> WeatherNeeds:
    """Return what the forecast reads from the `nwp` table, in the farms' H3 cells."""
    return WeatherNeeds(
        columns=WEATHER_COLUMNS,
        cells=frozenset(bundle.farms["h3_index"].to_list()),
        oldest_run_days=OLDEST_WEATHER_RUN_DAYS,
        day_run_missing_sentence=DAY_RUN_MISSING_SENTENCE,
        day_run_incomplete_sentence=DAY_RUN_INCOMPLETE_SENTENCE,
    )


@dataclass(frozen=True)
class ServedWindFarms:
    """A `WindFarmBundle` as `forecaster_common.served.ServedForecaster`."""

    bundle: WindFarmBundle

    @property
    def release(self) -> BundleRelease:
        """Which refit of which research code the bundle is."""
        return self.bundle.release

    @property
    def weather(self) -> WeatherNeeds:
        """What the forecast reads from the `nwp` table: the farms' cells."""
        return weather_needs(self.bundle)

    @property
    def sites(self) -> pt.DataFrame[ServedSites]:
        """The farms in the standard sites frame, in megawatts, capped at `quantile_cap`."""
        return ServedSites.validate(
            self.bundle.farms.select(
                "time_series_id",
                capacity_mw=pl.col("capacity_scale_mw"),
                unit=pl.lit("MW"),
                max_fraction_of_capacity=pl.lit(self.bundle.quantile_cap, dtype=pl.Float64),
            )
        )

    def power_window(self, nwp_init_time: datetime) -> None:
        """Return `None`: the neural network has no power input."""

    def prepare(
        self,
        *,
        nwp_init_time: datetime,
        weather_init_time: datetime | None,
        weather: pl.DataFrame | None,
        cleaned_power: pl.DataFrame | None,
    ) -> PreparedForecast:
        """Build the input columns of one forecast; see `prepare_forecast`."""
        return prepare_forecast(
            bundle=self.bundle,
            nwp_init_time=nwp_init_time,
            weather_init_time=weather_init_time,
            weather=weather,
        )


def load_served(path: Path) -> ServedWindFarms:
    """Read the bundle in a directory, and wrap it for the live service.

    Args:
        path: The bundle directory, holding `manifest.json`.

    Returns:
        The bundle `load_bundle` reads.

    Raises:
        ValueError: For the reasons `load_bundle` raises it.
    """
    return ServedWindFarms(load_bundle(path))


def prepare_forecast(
    *,
    bundle: WindFarmBundle,
    nwp_init_time: datetime,
    weather_init_time: datetime | None,
    weather: pl.DataFrame | None,
) -> PreparedForecast:
    """Build the input columns of one forecast from the run the asset chose.

    Args:
        bundle: The bundle.
        nwp_init_time: The day's 00Z run, which sets the forecast's origin.
        weather_init_time: The run the asset chose, or `None` when no run is usable.
        weather: The native ENS rows of the farms' cells, for the day's run and the 13 runs
            before it.

    Returns:
        The `PreparedForecast`, with no input checks and no metadata, because the asset has
        already run the shared weather checks. Its `weather_init_time` is the chosen run, or
        `None` when every row is masked, as when one member is missing at the run's 3-hour
        step: a forecast that takes no weather from the chosen run does not use it, and
        the null run on every row lets the rerun sensor see that the day's run was not used. Its
        `run` runs the neural network.

    Raises:
        ValueError: If `weather` is `None`, which is a bug of ours.
    """
    if weather is None:
        msg = "the wind forecast reads weather"
        raise ValueError(msg)
    matrix = build_inputs(
        native=weather,
        bundle=bundle,
        weather_init_time=weather_init_time,
        nwp_init_time=nwp_init_time,
    )
    return PreparedForecast(
        checks={},
        metadata={},
        weather_init_time=None if matrix.masked.all() else weather_init_time,
        run=lambda: run_forecast(bundle=bundle, matrix=matrix),
    )


def run_forecast(*, bundle: WindFarmBundle, matrix: InputMatrix) -> ServedForecast:
    """Run the neural network on every row, and return the quantiles in megawatts."""
    quantiles = network_quantiles(bundle=bundle, matrix=matrix)
    return ServedForecast(
        quantiles_mw=quantiles_mw(bundle=bundle, matrix=matrix, quantiles=quantiles.mean),
        checks={},
        metadata={"n_masked_rows": lambda: int(matrix.masked.sum())},
    )
