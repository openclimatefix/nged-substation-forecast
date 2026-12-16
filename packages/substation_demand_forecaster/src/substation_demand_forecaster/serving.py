"""The Primary substation forecast as the live service runs it: what it reads, prepares, and runs.

`ServedPrimaries` wraps a `PrimarySubstationBundle` and satisfies
`forecaster_common.served.ServedForecaster`. `prepare_forecast` returns the degradation checks and
a closure that runs the neural network, and builds the 60 input columns when they are first read.
"""

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import cache
from pathlib import Path
from typing import Final

import numpy as np
import patito as pt
import polars as pl
from contracts.common import DELIVERY_QUANTILES
from contracts.power_schemas import POWER_FCST_QUANTILE_COLUMNS
from contracts.weather_schemas import ECMWF_ENS_LEAD_TIME_HOURS
from forecaster_common.bundle import BundleRelease
from forecaster_common.nwp_ens_processing import WIND_COMPONENTS_10M
from forecaster_common.served import (
    Checks,
    Metadata,
    PreparedForecast,
    ServedForecast,
    ServedSites,
    WeatherNeeds,
)

from substation_demand_forecaster.bundle import (
    PUBLICATION_DELAY,
    PrimarySubstationBundle,
    load_servable_bundle,
)
from substation_demand_forecaster.degradation import (
    DAY_LAG_MISSING,
    FALLBACK,
    WEEK_LAG_MISSING,
    describe_history_run_faults,
    expected_weather_uncovered_message,
    history_run_incomplete_message,
    history_runs_missing_message,
    missing_history_runs,
    n_uncovered_expected_weather_rows,
    primaries_without_readings,
    primaries_without_readings_message,
    weather_run_not_summarised_message,
)
from substation_demand_forecaster.ens_summary import SOURCE_COLUMNS, summarise_runs
from substation_demand_forecaster.features import (
    ExpectedRows,
    InputMatrix,
    build_expected_rows,
    build_input_matrix,
    native_origin,
)
from substation_demand_forecaster.neural_network import forecast

OLDEST_WEATHER_RUN_DAYS: Final[int] = (
    math.ceil(
        (timedelta(hours=ECMWF_ENS_LEAD_TIME_HOURS[-1]) - PUBLICATION_DELAY) / timedelta(days=1)
    )
    - 1
)
"""How many days before the day's run the `nwp` read reaches: 14.

A run is worth reading when its last lead falls after the day's 09:00 UTC native origin, because
only then can it fill an input row when the day's run is missing. A 00Z run reaches 360 hours, 351
hours after its own native origin, so the run 14 days back reaches 00:00 UTC on the day after the
partition's day, and the run 15 days back stops 9 hours before the day's native origin."""

POWER_HISTORY: Final[timedelta] = timedelta(days=9)
"""How far before the native origin the cleaned-power read reaches; the week lag reaches 8 days
back at most."""

WEATHER_COLUMNS: Final[tuple[str, ...]] = (*SOURCE_COLUMNS.values(), *WIND_COMPONENTS_10M)
"""Every `nwp` column the forecast reads."""

DAY_RUN_MISSING_SENTENCE: Final[str] = f"Where weather is missing, the forecast used {FALLBACK}."
"""The sentence that ends the shared `day_run_missing` messages."""

DAY_RUN_INCOMPLETE_SENTENCE: Final[str] = (
    "The forecast used what is present: the ensemble mean and spread are those of the members with"
    f" a finite value, and where an input is still missing the forecast used {FALLBACK}."
)
"""The sentence that ends the shared `day_run_incomplete` message."""


def weather_needs(bundle: PrimarySubstationBundle) -> WeatherNeeds:
    """Return what the forecast reads from the `nwp` table, in the Primaries' H3 cells."""
    return WeatherNeeds(
        columns=WEATHER_COLUMNS,
        cells=frozenset(bundle.primaries["h3_index"].to_list()),
        oldest_run_days=OLDEST_WEATHER_RUN_DAYS,
        day_run_missing_sentence=DAY_RUN_MISSING_SENTENCE,
        day_run_incomplete_sentence=DAY_RUN_INCOMPLETE_SENTENCE,
    )


def power_window(nwp_init_time: datetime) -> tuple[datetime, datetime]:
    """Return the window `(lo, hi]` of cleaned power the lags read, ending at the native origin."""
    origin = native_origin(nwp_init_time)
    return origin - POWER_HISTORY, origin


@dataclass(frozen=True)
class ServedPrimaries:
    """A `PrimarySubstationBundle` as `forecaster_common.served.ServedForecaster`."""

    bundle: PrimarySubstationBundle

    @property
    def release(self) -> BundleRelease:
        """Which refit of which research code the bundle is."""
        return self.bundle.release

    @property
    def weather(self) -> WeatherNeeds:
        """What the forecast reads from the `nwp` table: the Primaries' cells."""
        return weather_needs(self.bundle)

    @property
    def sites(self) -> pt.DataFrame[ServedSites]:
        """The Primaries in the standard sites frame, with no upper bound on the quantiles."""
        return ServedSites.validate(
            self.bundle.primaries.select(
                "time_series_id",
                "capacity_mw",
                "unit",
                max_fraction_of_capacity=pl.lit(None, dtype=pl.Float64),
            )
        )

    def power_window(self, nwp_init_time: datetime) -> tuple[datetime, datetime]:
        """Return the window `(lo, hi]` of cleaned power the lags read, up to the native origin."""
        return power_window(nwp_init_time)

    def prepare(
        self,
        *,
        nwp_init_time: datetime,
        weather_init_time: datetime | None,
        weather: pl.DataFrame | None,
        cleaned_power: pl.DataFrame | None,
    ) -> PreparedForecast:
        """Build the 60 input columns of one forecast; see `prepare_forecast`."""
        return prepare_forecast(
            bundle=self.bundle,
            needs=self.weather,
            nwp_init_time=nwp_init_time,
            weather_init_time=weather_init_time,
            weather=weather,
            cleaned_power=cleaned_power,
        )


def load_served(path: Path) -> ServedPrimaries:
    """Read the bundle in a directory, and wrap it for the live service.

    Args:
        path: The bundle directory, holding `manifest.json`.

    Returns:
        The bundle `load_servable_bundle` reads.

    Raises:
        ValueError: For the reasons `load_servable_bundle` raises it.
    """
    return ServedPrimaries(load_servable_bundle(path))


def prepare_forecast(
    *,
    bundle: PrimarySubstationBundle,
    needs: WeatherNeeds,
    nwp_init_time: datetime,
    weather_init_time: datetime | None,
    weather: pl.DataFrame | None,
    cleaned_power: pl.DataFrame | None,
) -> PreparedForecast:
    """Prepare one forecast: the checks on its inputs, and a run that builds the 60 input columns.

    The forecast uses the run the asset chose when the ENS summary holds that run. The summary
    keeps only the valid times after a run's native origin, so a run that passed the asset's test
    can contribute nothing to it. Then the forecast takes the freshest run in the summary, or
    the training mean for every weather column when the summary is empty, and reports the
    mismatch.

    Args:
        bundle: The bundle.
        needs: What the forecast reads from the `nwp` table, which `weather_needs` returns.
        nwp_init_time: The day's 00Z run.
        weather_init_time: The run the asset chose, or `None`.
        weather: The native ENS rows of the Primaries' cells, for the day's run and the 14 runs
            before it.
        cleaned_power: The Primaries' cleaned readings in `power_window`.

    Returns:
        The inputs' checks and metadata, the run the forecast uses, and the neural network's run.
        The 60 input columns are built when a check, a metadata value, or the run first reads them.

    Raises:
        ValueError: If `weather` or `cleaned_power` is `None`, which is a bug of ours.
    """
    if weather is None or cleaned_power is None:
        msg = "the Primary forecast reads weather and cleaned power"
        raise ValueError(msg)
    summary = summarise_runs(weather.lazy(), bundle.primaries).collect()
    summarised = set(summary["nwp_init_time"].unique().to_list())
    used = weather_init_time if weather_init_time in summarised else max(summarised, default=None)

    # The inputs are built on first use, after the history checks have run, so a history run
    # whose rows make the build raise has already been reported by name. `functools.cache` does
    # not keep an exception, so `inputs` keeps the build's outcome, and a build that raises runs
    # once and raises the same exception to every reader.
    @cache
    def inputs() -> tuple[InputMatrix, ExpectedRows] | Exception:
        try:
            return (
                build_input_matrix(
                    bundle=bundle,
                    summary=summary,
                    cleaned_power=cleaned_power,
                    nwp_init_time=nwp_init_time,
                    weather_init_time=used,
                ),
                build_expected_rows(bundle=bundle, summary=summary, nwp_init_time=nwp_init_time),
            )
        except Exception as error:  # noqa: BLE001 - re-raised by `matrix` and `expected_rows`
            return error

    def matrix() -> InputMatrix:
        built = inputs()
        if isinstance(built, Exception):
            raise built
        return built[0]

    def expected_rows() -> ExpectedRows:
        built = inputs()
        if isinstance(built, Exception):
            raise built
        return built[1]

    @cache
    def history_faults() -> dict[datetime, list[str]]:
        return describe_history_run_faults(
            native=weather, nwp_init_time=nwp_init_time, weather=needs
        )

    @cache
    def missing() -> list[datetime]:
        return missing_history_runs(native=weather, nwp_init_time=nwp_init_time)

    @cache
    def silent() -> list[int]:
        return primaries_without_readings(bundle=bundle, matrix=matrix())

    checks: Checks = {
        "weather_run_not_summarised": lambda: weather_run_not_summarised_message(
            chosen=weather_init_time, used=used, nwp_init_time=nwp_init_time
        ),
        "history_runs_missing": lambda: history_runs_missing_message(
            missing=missing(),
            nwp_init_time=nwp_init_time,
        ),
        "history_run_incomplete": lambda: history_run_incomplete_message(
            faults=history_faults(), nwp_init_time=nwp_init_time
        ),
        "primaries_without_readings": lambda: primaries_without_readings_message(
            silent=silent(), nwp_init_time=nwp_init_time
        ),
        "expected_weather_uncovered": lambda: expected_weather_uncovered_message(
            n_uncovered=n_uncovered_expected_weather_rows(expected_rows()),
            nwp_init_time=nwp_init_time,
        ),
    }
    metadata: Metadata = {
        "missing_history_runs": lambda: ", ".join(init.date().isoformat() for init in missing()),
        "incomplete_history_runs": lambda: ", ".join(
            init.date().isoformat() for init in history_faults()
        ),
        "n_uncovered_expected_weather_rows": lambda: n_uncovered_expected_weather_rows(
            expected_rows()
        ),
        "day_lag_missing_fraction": lambda: float(matrix().raw[:, DAY_LAG_MISSING].mean()),
        "week_lag_missing_fraction": lambda: float(matrix().raw[:, WEEK_LAG_MISSING].mean()),
        "n_primaries_without_readings": lambda: len(silent()),
    }
    return PreparedForecast(
        checks=checks,
        metadata=metadata,
        weather_init_time=used,
        run=lambda: run_forecast(bundle=bundle, matrix=matrix(), expected_rows=expected_rows()),
    )


def run_forecast(
    *, bundle: PrimarySubstationBundle, matrix: InputMatrix, expected_rows: ExpectedRows
) -> ServedForecast:
    """Run the neural network, and return the quantiles in megawatts or megavolt-amperes.

    Each fraction of capacity is multiplied by the Primary's `capacity_mw`.
    """
    quantiles = forecast(
        bundle=bundle,
        matrix=matrix.standardised,
        primary_index=matrix.keys["primary_index"].to_numpy(),
        expected_rows=expected_rows,
        levels=DELIVERY_QUANTILES,
    )
    capacity = bundle.primaries["capacity_mw"].to_numpy()[matrix.keys["primary_index"].to_numpy()]
    megawatts = quantiles.mean.astype(np.float64) * capacity[:, None]
    return ServedForecast(
        quantiles_mw=pl.DataFrame(
            {
                "time_series_id": matrix.keys["time_series_id"],
                "valid_time": matrix.keys["valid_time"],
                **dict(zip(POWER_FCST_QUANTILE_COLUMNS, megawatts.T, strict=True)),
            }
        ),
        checks={},
        metadata={},
    )
