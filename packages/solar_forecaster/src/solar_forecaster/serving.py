"""The solar forecast as the live service runs it: what it reads, prepares, and runs.

`ServedSolarFarms` wraps a `SolarFarmBundle` and satisfies
`forecaster_common.served.ServedForecaster`. `prepare_forecast` builds the input columns, and the
closure it returns runs the two stages of the neural network and fills the half-hours that no
weather run covers from the climatology table.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Final

import patito as pt
import polars as pl
from forecaster_common.bundle import BundleRelease
from forecaster_common.delivery import FORECAST_INIT_HOUR_UTC
from forecaster_common.served import PreparedForecast, ServedForecast, ServedSites, WeatherNeeds

from solar_forecaster.bundle import SolarFarmBundle, load_bundle
from solar_forecaster.degradation import (
    climatology_rows_message,
    climatology_rows_within_the_trained_lead,
)
from solar_forecaster.forecast import assemble, calibrate, weather_to_power_quantiles
from solar_forecaster.inputs import WEATHER_COLUMNS, InputMatrix, build_inputs

OLDEST_WEATHER_RUN_DAYS: Final[int] = 13
"""How many days before the day's run the `nwp` read reaches.

Solar farm neural net v1 was trained on leads up to 347.5 hours, so a run 13 days old still covers
the first day of the forecast, and a run 14 days old covers no half-hour of it."""

DAY_RUN_MISSING_SENTENCE: Final[str] = (
    "Where weather is missing, the forecast used the climatology table."
)
"""The sentence that ends the shared `day_run_missing` messages."""

DAY_RUN_INCOMPLETE_SENTENCE: Final[str] = (
    "The forecast used what is present: the ensemble mean and spread are those of the members with"
    " a finite value, and where an input is still missing the forecast used the climatology table."
)
"""The sentence that ends the shared `day_run_incomplete` message."""


def weather_needs(bundle: SolarFarmBundle) -> WeatherNeeds:
    """Return what the forecast reads from the `nwp` table, in the farms' H3 cells."""
    return WeatherNeeds(
        columns=WEATHER_COLUMNS,
        cells=frozenset(bundle.farms["h3_index"].to_list()),
        oldest_run_days=OLDEST_WEATHER_RUN_DAYS,
        day_run_missing_sentence=DAY_RUN_MISSING_SENTENCE,
        day_run_incomplete_sentence=DAY_RUN_INCOMPLETE_SENTENCE,
    )


@dataclass(frozen=True)
class ServedSolarFarms:
    """A `SolarFarmBundle` as `forecaster_common.served.ServedForecaster`."""

    bundle: SolarFarmBundle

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
                capacity_mw=pl.col("power_scale_mw"),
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


def load_served(path: Path) -> ServedSolarFarms:
    """Read the bundle in a directory, and wrap it for the live service.

    Args:
        path: The bundle directory, holding `manifest.json`.

    Returns:
        The bundle `load_bundle` reads.

    Raises:
        ValueError: For the reasons `load_bundle` raises it.
    """
    return ServedSolarFarms(load_bundle(path))


def prepare_forecast(
    *,
    bundle: SolarFarmBundle,
    nwp_init_time: datetime,
    weather_init_time: datetime | None,
    weather: pl.DataFrame | None,
) -> PreparedForecast:
    """Build the input columns of one forecast from the run the asset chose.

    Args:
        bundle: The bundle.
        nwp_init_time: The day's 00Z run, which sets the forecast's origin.
        weather_init_time: The run the asset chose, or `None` for a forecast wholly from the
            climatology table.
        weather: The native ENS rows of the farms' cells, for the day's run and the 13 runs
            before it.

    Returns:
        The `PreparedForecast`, with no input checks and no metadata. Its `run` runs the neural
        network and returns the `climatology_rows` check, which reports the climatology rows the
        run's age does not explain.

    Raises:
        ValueError: If `weather` is `None`, which is a bug of ours.
    """
    if weather is None:
        msg = "the solar forecast reads weather"
        raise ValueError(msg)
    matrix = build_inputs(
        native=weather,
        bundle=bundle,
        weather_init_time=weather_init_time,
        power_fcst_init_time=nwp_init_time + timedelta(hours=FORECAST_INIT_HOUR_UTC),
    )
    return PreparedForecast(
        checks={},
        metadata={},
        weather_init_time=weather_init_time,
        run=lambda: run_forecast(
            bundle=bundle,
            matrix=matrix,
            nwp_init_time=nwp_init_time,
            weather_init_time=weather_init_time,
        ),
    )


def run_forecast(
    *,
    bundle: SolarFarmBundle,
    matrix: InputMatrix,
    nwp_init_time: datetime,
    weather_init_time: datetime | None,
) -> ServedForecast:
    """Run both stages and the assembly, and return the quantiles in megawatts."""
    weather_to_power = weather_to_power_quantiles(bundle=bundle, matrix=matrix)
    calibrated = calibrate(bundle=bundle, matrix=matrix, weather_to_power=weather_to_power.mean)
    assembled = assemble(bundle=bundle, matrix=matrix, quantiles=calibrated.mean)
    return ServedForecast(
        quantiles_mw=assembled.drop("from_climatology"),
        checks={
            "climatology_rows": lambda: climatology_rows_message(
                unexplained=climatology_rows_within_the_trained_lead(
                    matrix=matrix, assembled=assembled, bundle=bundle
                ),
                nwp_init_time=nwp_init_time,
                weather_init_time=weather_init_time,
            )
        },
        metadata={
            "n_climatology_rows": lambda: int(assembled["from_climatology"].sum()),
            "n_daylight_rows": lambda: int(matrix.rows["daylight"].sum()),
        },
    )
