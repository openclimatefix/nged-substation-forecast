"""The solar forecast as the live service runs it: what it reads, prepares, and runs.

`SolarFarmBundle` satisfies `forecaster_common.served.ServedForecaster` by calling the functions
here. `prepare_forecast` builds the input columns, and the closure it returns runs the two stages
of the neural network and fills the half-hours that no weather run covers from the climatology
table.
"""

from datetime import datetime, timedelta
from typing import Final

import polars as pl
from forecaster_common.delivery import FORECAST_INIT_HOUR_UTC
from forecaster_common.served import PreparedForecast, ServedForecast, WeatherNeeds

from solar_forecaster.bundle import SolarFarmBundle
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

FALLBACK: Final[str] = "the climatology table"


def weather_needs(bundle: SolarFarmBundle) -> WeatherNeeds:
    """Return what the forecast reads from the `nwp` table, in the farms' H3 cells."""
    return WeatherNeeds(
        columns=WEATHER_COLUMNS,
        cells=frozenset(bundle.farms["h3_index"].to_list()),
        oldest_run_days=OLDEST_WEATHER_RUN_DAYS,
        fallback=FALLBACK,
    )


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
        The neural network's run, which reports the climatology rows the run's age does not
        explain.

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
