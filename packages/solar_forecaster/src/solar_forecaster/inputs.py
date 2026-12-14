"""The input columns of one forecast of Solar farm neural net v1, per farm and half-hour.

The inputs come from one ECMWF ensemble (ENS) run. Each member is interpolated to half-hours on its
own, and the 10 m wind speed, the Faiman cell temperature, and the physics-lite power are derived
per member in float64 before the member mean and spread are taken: research found that averaging
the members first moves the wind speed by up to 4.2 m/s. The relative humidity is then derived from
the ensemble-mean temperature and dew point, as research derived it.

The `nwp` table already holds temperature in degrees C, wind in m/s, pressure in Pa, radiation in
W m-2, and precipitation in kg m-2 s-1, the units the model trained in, so no column is converted.
"""

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Final

import numpy as np
import patito as pt
import polars as pl
from contracts.weather_schemas import Nwp, NwpSite
from forecaster_common.nwp_ens_processing import summarise_members, upsample_members
from forecaster_common.sun_position import solar_position

from solar_forecaster.bundle import (
    FEATURE_COLUMNS,
    MAX_DAYLIGHT_APPARENT_ZENITH_DEG,
    SUMMARY_ORIGIN_OFFSET,
    SUN_POSITION_OFFSET,
    PhysicsConfig,
    SolarBundle,
)

SOURCE_COLUMNS: Final[dict[str, str]] = {
    "ghi": "downward_short_wave_radiation_flux_surface",
    "temp": "temperature_2m",
    "dew_point": "dew_point_temperature_2m",
    "precipitation": "precipitation_surface",
    "pressure_surface": "pressure_surface",
}
"""The `nwp` column behind each weather variable that the table serves directly."""

WIND_COMPONENTS: Final[tuple[str, str]] = ("wind_u_10m", "wind_v_10m")

WEATHER_COLUMNS: Final[tuple[str, ...]] = (*SOURCE_COLUMNS.values(), *WIND_COMPONENTS)
"""Every `nwp` column the forecast reads."""

SUMMARISED_VARIABLES: Final[tuple[str, ...]] = (
    "ghi",
    "temp",
    "wind",
    "pl",
    "cell",
    "precipitation",
    "pressure_surface",
    "dew_point",
)
"""The per-member variables whose member mean and standard deviation the summary takes."""

FORECAST_INIT_HOUR_UTC: Final[int] = 12
"""The forecast's origin, in hours after the day's 00Z run. The package cannot import the Dagster
application's copy, so `tests/test_solar_forecast_assets.py` asserts that the two are equal."""

FORECAST_HALF_HOURS: Final[int] = 671
"""The half-hours of one farm's forecast: 12:30 UTC on the day to 11:30 UTC 14 days later."""


@dataclass(frozen=True)
class InputMatrix:
    """The inputs of one forecast, one row per farm and half-hour."""

    rows: pl.DataFrame
    """`time_series_id` (Int32) and `valid_time` (Datetime, UTC), sorted by both; every
    `FEATURE_COLUMNS` column (Float64, null where no run covers the half-hour); `lead_hours`
    (Float64, the end label minus the weather run's initialisation, null with no run); `daylight`
    and `covered` (Boolean)."""
    weather_to_power_raw: np.ndarray
    """Float64 (rows, columns) of `weather_to_power`'s columns, in its `columns.json` order."""
    weather_to_power_standardised: np.ndarray
    """`weather_to_power_raw` standardised with `weather_to_power`'s standardisers."""

    @property
    def runs_the_model(self) -> np.ndarray:
        """Boolean (rows,): the daylight half-hours a weather run covers, where the model runs."""
        return (self.rows["daylight"] & self.rows["covered"]).to_numpy()


def faiman_cell_temperature(
    *, ghi: pl.Expr, temp: pl.Expr, wind: pl.Expr, physics: PhysicsConfig
) -> pl.Expr:
    """Return the Faiman cell temperature in degrees C: temp + ghi / (U0 + U1 × wind)."""
    return temp + ghi / (physics.faiman_u0 + physics.faiman_u1 * wind)


def physics_lite(*, ghi: pl.Expr, cell: pl.Expr, physics: PhysicsConfig) -> pl.Expr:
    """Return the physics-lite power as a fraction of the farm's scale, clipped to `physics.clip`.

    The power is ghi / 1000 × (1 + gamma × (cell − 25)), with gamma the temperature coefficient.
    """
    lower, upper = physics.clip
    temperature_factor = 1.0 + physics.temperature_coefficient_per_c * (
        cell - physics.reference_cell_temperature_c
    )
    return (ghi / physics.reference_irradiance_w_m2 * temperature_factor).clip(lower, upper)


def relative_humidity(*, temp: pl.Expr, dew_point: pl.Expr, physics: PhysicsConfig) -> pl.Expr:
    """Return the relative humidity in percent by the Magnus formula, clipped to 0 to 100."""
    a, b = physics.magnus_a, physics.magnus_b_c
    return (100.0 * ((a * dew_point / (b + dew_point)) - (a * temp / (b + temp))).exp()).clip(
        0.0, 100.0
    )


def forecast_valid_times(nwp_init_time: datetime) -> list[datetime]:
    """Return the `FORECAST_HALF_HOURS` end labels of the forecast from the day's 00Z run."""
    origin = nwp_init_time + timedelta(hours=FORECAST_INIT_HOUR_UTC)
    return [origin + timedelta(minutes=30 * step) for step in range(1, FORECAST_HALF_HOURS + 1)]


def _member_summary(
    *, native: pl.DataFrame, bundle: SolarBundle, weather_init_time: datetime
) -> pl.DataFrame:
    """Return the member mean and spread of one run, per farm and half-hour.

    Args:
        native: The native ENS rows, with every run read.
        bundle: The bundle's farms and physics constants.
        weather_init_time: The run to summarise.

    Returns:
        `time_series_id` (Int32), `valid_time` (Datetime, UTC), and `mean_<variable>` and
        `std_<variable>` (Float64) for each of the `SUMMARISED_VARIABLES`, for valid times whose
        lead is above 12 hours and at most `bundle.trained_lead_hours`.
    """
    run = native.filter(pl.col("init_time") == weather_init_time)
    sites = pt.DataFrame(bundle.farms.select(NwpSite.columns)).set_model(NwpSite)
    half_hourly = upsample_members(
        nwp=pt.LazyFrame.from_existing(run.lazy()).set_model(Nwp),
        sites=sites,
        source_columns=SOURCE_COLUMNS | {component: component for component in WIND_COMPONENTS},
    )
    physics = bundle.physics
    u, v = (pl.col(component) for component in WIND_COMPONENTS)
    derived = (
        half_hourly.cast(dict.fromkeys([*SOURCE_COLUMNS, *WIND_COMPONENTS], pl.Float64))
        .with_columns(wind=(u**2 + v**2).sqrt())
        .with_columns(
            cell=faiman_cell_temperature(
                ghi=pl.col("ghi"), temp=pl.col("temp"), wind=pl.col("wind"), physics=physics
            )
        )
        .with_columns(pl=physics_lite(ghi=pl.col("ghi"), cell=pl.col("cell"), physics=physics))
    )
    summary = summarise_members(
        derived,
        variables=SUMMARISED_VARIABLES,
        origin_offset=SUMMARY_ORIGIN_OFFSET,
        horizon=timedelta(hours=bundle.trained_lead_hours) - SUMMARY_ORIGIN_OFFSET,
    ).collect()
    statistics = [column for column in summary.columns if column.startswith(("mean_", "std_"))]
    return summary.drop("nwp_init_time").cast(dict.fromkeys(statistics, pl.Float64))


def _sun(*, farms: pl.DataFrame, valid_times: list[datetime]) -> pl.DataFrame:
    """Return each farm's sun elevation, azimuth, and daylight flag at each half-hour's midpoint."""
    microseconds = np.array(
        [int((time + SUN_POSITION_OFFSET).timestamp() * 1_000_000) for time in valid_times],
        dtype=np.int64,
    )
    frames = []
    for farm in farms.iter_rows(named=True):
        apparent_zenith, azimuth = solar_position(
            microseconds=microseconds,
            latitude=farm["latitude"],
            longitude=farm["longitude"],
            altitude_m=farm["altitude_m"],
            pressure_pa=farm["pressure_pa"],
        )
        frames.append(
            pl.DataFrame(
                {
                    "time_series_id": pl.Series([farm["time_series_id"]] * len(valid_times)),
                    "valid_time": valid_times,
                    "elevation_deg": 90.0 - apparent_zenith,
                    "azimuth_sin": np.sin(np.radians(azimuth)),
                    "azimuth_cos": np.cos(np.radians(azimuth)),
                    "daylight": apparent_zenith < MAX_DAYLIGHT_APPARENT_ZENITH_DEG,
                }
            ).cast({"time_series_id": pl.Int32, "valid_time": pl.Datetime("us", "UTC")})
        )
    return pl.concat(frames)


def build_inputs(
    *,
    native: pl.DataFrame,
    bundle: SolarBundle,
    weather_init_time: datetime | None,
    nwp_init_time: datetime,
) -> InputMatrix:
    """Return the inputs of the forecast from the day's 00Z run, using one run's weather.

    The rows are every farm times every half-hour of the forecast, whatever the weather: a stale
    run, a truncated run, or no run at all still gives all the rows, and a row no run covers is
    uncovered. A row is covered where its lead is at most `bundle.trained_lead_hours` and every
    column either stage reads from the weather is finite.

    Args:
        native: Rows of the `nwp` table with `h3_index`, `init_time`, `ensemble_member`,
            `valid_time`, and the `WEATHER_COLUMNS`; only the run at `weather_init_time` is read.
        bundle: The bundle's farms, constants, and standardisers.
        weather_init_time: The 00Z run the weather comes from, or `None` when no run is usable.
        nwp_init_time: The day's 00Z run, which sets the forecast's half-hours.

    Returns:
        The input matrix.
    """
    valid_times = forecast_valid_times(nwp_init_time)
    rows = _sun(farms=bundle.farms, valid_times=valid_times)
    statistics = [
        f"{statistic}_{name}" for statistic in ("mean", "std") for name in SUMMARISED_VARIABLES
    ]
    if weather_init_time is None:
        rows = rows.with_columns(
            *(pl.lit(None, dtype=pl.Float64).alias(column) for column in statistics),
            lead_hours=pl.lit(None, dtype=pl.Float64),
        )
    else:
        summary = _member_summary(native=native, bundle=bundle, weather_init_time=weather_init_time)
        rows = rows.join(
            summary, on=["time_series_id", "valid_time"], how="left", maintain_order="left"
        ).with_columns(
            lead_hours=(pl.col("valid_time") - weather_init_time).dt.total_microseconds() / 3.6e9
        )
    day_of_year = pl.col("valid_time").dt.ordinal_day() * (
        2.0 * math.pi / bundle.calibration.day_of_year_divisor
    )
    rows = rows.with_columns(
        ghi_mean=pl.col("mean_ghi"),
        temp_mean=pl.col("mean_temp"),
        wind_mean=pl.col("mean_wind"),
        relative_humidity=relative_humidity(
            temp=pl.col("mean_temp"), dew_point=pl.col("mean_dew_point"), physics=bundle.physics
        ),
        precipitation=pl.col("mean_precipitation"),
        pressure_surface=pl.col("mean_pressure_surface"),
        pl_mean=pl.col("mean_pl"),
        cell_mean=pl.col("mean_cell"),
        ghi_sd=pl.col("std_ghi"),
        temp_sd=pl.col("std_temp"),
        wind_sd=pl.col("std_wind"),
        pl_sd=pl.col("std_pl"),
        lead_scaled=pl.col("lead_hours") / bundle.calibration.lead_divisor_hours,
        doy_sin=day_of_year.sin(),
        doy_cos=day_of_year.cos(),
    )
    read = {*bundle.weather_to_power.columns, *bundle.calibrator.columns} & set(FEATURE_COLUMNS)
    covered = pl.all_horizontal(
        (pl.col("lead_hours") <= bundle.trained_lead_hours).fill_null(value=False),
        *(pl.col(column).is_finite().fill_null(value=False) for column in sorted(read)),
    )
    rows = rows.select(
        "time_series_id",
        "valid_time",
        *(pl.col(column).cast(pl.Float64) for column in FEATURE_COLUMNS),
        "lead_hours",
        "daylight",
        covered=covered,
    )
    stage = bundle.weather_to_power
    raw = rows.select(stage.columns).to_numpy().astype(np.float64)
    return InputMatrix(
        rows=rows,
        weather_to_power_raw=raw,
        weather_to_power_standardised=(raw - stage.mean) / stage.std,
    )
