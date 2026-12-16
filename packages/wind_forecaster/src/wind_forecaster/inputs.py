"""The input columns of one forecast of Wind farm neural net v2, per farm and half-hour.

The weather inputs come from one ECMWF ensemble (ENS) run. Each member's four wind components are
interpolated to half-hours on their own with a piecewise cubic Hermite interpolating polynomial
(PCHIP), and its 2 m temperature linearly. The wind speeds and the 100 m bearing are derived per
member before the member mean and spread are taken, because experiments in the research repository
found that averaging the members first moves the wind speed by up to 4.24 m/s.

Every farm and half-hour of the forecast is an input row of the neural network, masked or not. A row
whose weather the run in use does not supply in full is a masked row: its 10 weather inputs take the
bundle's `fill_values`, and its `masked` input is 1.0. The neural network was trained on masked
rows, so one neural network serves every half-hour, whatever the weather.

The `nwp` table already holds wind in m/s and temperature in degrees C, the units the neural network
was trained in, so no column is converted.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Final

import numpy as np
import patito as pt
import polars as pl
from contracts.weather_schemas import (
    ECMWF_ENS_ENSEMBLE_MEMBERS,
    ECMWF_ENS_LEAD_TIME_HOURS,
    Nwp,
    NwpSite,
)
from forecaster_common.delivery import FORECAST_INIT_HOUR_UTC
from forecaster_common.nwp_ens_processing import (
    WIND_COMPONENT_COLUMNS,
    summarise_members,
    upsample_members,
)
from weather_utils.wind import wind_feature_expressions

from wind_forecaster.bundle import (
    LAST_LEAD,
    MASKED_COLUMN,
    RUN_TO_STAMP,
    WEATHER_INPUT_COLUMNS,
    WindFarmBundle,
)

WEATHER_COLUMNS: Final[tuple[str, ...]] = (*WIND_COMPONENT_COLUMNS, "temperature_2m")
"""Every `nwp` column the forecast reads."""

SUMMARISED_VARIABLES: Final[tuple[str, ...]] = ("speed10", "speed100", "dir_sin", "dir_cos", "temp")
"""The per-member variables whose member mean and standard deviation give the weather inputs."""

LAST_STEP_OF_THE_CUT: Final[timedelta] = timedelta(hours=354)
"""The latest native step at which a missing value cuts the run.

PCHIP's values up to 348 hours depend on no step after 354 hours, so a fault at the 360-hour step
alone changes no row the forecast serves, and masks none."""

FORECAST_HALF_HOURS: Final[int] = 671
"""The half-hours of one farm's forecast: 12:30 UTC on the day to 11:30 UTC 14 days later."""

_ORIGIN_OFFSET: Final[timedelta] = timedelta(hours=FORECAST_INIT_HOUR_UTC)
"""The first forecast half-hour of the day's run ends 12.5 hours after that run, so the summary
starts after 12 hours."""


@dataclass(frozen=True)
class InputMatrix:
    """The inputs of one forecast, one row per farm and half-hour."""

    rows: pl.DataFrame
    """`time_series_id` (Int32) and `valid_time` (Datetime, UTC), sorted by both; every column of
    the bundle's `columns` (Float64, never null), among them `masked`; and `network_lead_hours`
    (Float64, the neural network's lead h, measured from the run's 09:00 UTC stamp, that the three
    lead inputs are built from)."""

    @property
    def masked(self) -> np.ndarray:
        """Boolean (rows,): the rows whose weather inputs take the bundle's `fill_values`."""
        return (self.rows[MASKED_COLUMN] == 1.0).to_numpy()


def forecast_valid_times(power_fcst_init_time: datetime) -> list[datetime]:
    """Return the `FORECAST_HALF_HOURS` end labels of the forecast after its origin."""
    return [
        power_fcst_init_time + timedelta(minutes=30 * step)
        for step in range(1, FORECAST_HALF_HOURS + 1)
    ]


def first_missing_step(
    *, run: pl.DataFrame, init_time: datetime, cells: Sequence[int]
) -> timedelta | None:
    """Return the earliest native step at which the run is not whole in every farm's cell.

    A step is whole when each of the 51 members has a row with a value of each of the
    `WEATHER_COLUMNS` in each cell. Only the steps up to `LAST_STEP_OF_THE_CUT` are judged. A
    member or a cell absent altogether makes the first step the first missing step.

    Args:
        run: The native rows of one run, with every non-finite value already null.
        init_time: The run's initialisation.
        cells: The farms' H3 cells.

    Returns:
        The step's lead from `init_time`, or `None` when every step judged is whole.
    """
    pairs_per_step = len(set(cells)) * len(ECMWF_ENS_ENSEMBLE_MEMBERS)
    whole_steps = set(
        run.filter(
            pl.col("h3_index").is_in(list(cells)),
            pl.col("ensemble_member").is_in(list(ECMWF_ENS_ENSEMBLE_MEMBERS)),
            *(pl.col(column).is_not_null() for column in WEATHER_COLUMNS),
        )
        .group_by("valid_time")
        .agg(n=pl.struct("h3_index", "ensemble_member").n_unique())
        .filter(pl.col("n") == pairs_per_step)["valid_time"]
        .to_list()
    )
    for hours in ECMWF_ENS_LEAD_TIME_HOURS:
        step = timedelta(hours=hours)
        if step > LAST_STEP_OF_THE_CUT:
            return None
        if init_time + step not in whole_steps:
            return step
    return None


def member_summary(*, run: pl.DataFrame, farms: pl.DataFrame) -> pl.DataFrame:
    """Return the member mean and spread of one run's weather inputs, per farm and half-hour.

    Args:
        run: The native rows of one run, cut at its first missing step and not empty.
        farms: `WindFarmBundle.farms`; each farm takes the weather of its H3 cell.

    Returns:
        `time_series_id` (Int32), `valid_time` (Datetime, UTC), and the `WEATHER_INPUT_COLUMNS`
        (Float32), for valid times more than 12 hours and at most `LAST_LEAD` after the run's
        initialisation.
    """
    half_hourly = upsample_members(
        nwp=pt.LazyFrame.from_existing(run.lazy()).set_model(Nwp),
        sites=pt.DataFrame(farms.select(NwpSite.columns)).set_model(NwpSite),
        source_columns={column: column for column in WEATHER_COLUMNS},
        pchip_wind_components=True,
    )
    speed_10m, _ = wind_feature_expressions("10m")
    speed_100m, bearing_100m = wind_feature_expressions("100m")
    derived = half_hourly.with_columns(
        speed10=speed_10m,
        speed100=speed_100m,
        dir_sin=bearing_100m.radians().sin(),
        dir_cos=bearing_100m.radians().cos(),
        temp=pl.col("temperature_2m"),
    )
    summary = summarise_members(
        derived,
        variables=SUMMARISED_VARIABLES,
        origin_offset=_ORIGIN_OFFSET,
        horizon=LAST_LEAD - _ORIGIN_OFFSET,
    ).collect()
    return summary.select(
        "time_series_id",
        "valid_time",
        **{
            f"{variable}_{suffix}": pl.col(f"{statistic}_{variable}")
            for variable in SUMMARISED_VARIABLES
            for statistic, suffix in (("mean", "mean"), ("std", "sd"))
        },
    )


def _empty_summary() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "time_series_id": pl.Int32,
            "valid_time": pl.Datetime("us", "UTC"),
            **dict.fromkeys(WEATHER_INPUT_COLUMNS, pl.Float32),
        }
    )


def _run_summary(
    *, native: pl.DataFrame, bundle: WindFarmBundle, weather_init_time: datetime
) -> tuple[pl.DataFrame, datetime | None]:
    """Return one run's summary, cut at its first missing step, and the run's last step kept.

    Args:
        native: The native ENS rows of every run the asset read; only the run at
            `weather_init_time` is summarised.
        bundle: The bundle's farms.
        weather_init_time: The run to summarise.

    Returns:
        The summary, as `member_summary` returns it but empty where the cut keeps no row, and the
        valid time of the last native step kept, or `None` where the cut keeps no row.
    """
    # A NaN knot survives PCHIP's null filter and turns the intervals beside it into NaN, so every
    # non-finite value is made null, and the cut then treats that null value as missing.
    run = native.filter(pl.col("init_time") == weather_init_time).with_columns(
        pl.when(pl.col(column).is_finite()).then(pl.col(column)).alias(column)
        for column in WEATHER_COLUMNS
    )
    cut = first_missing_step(
        run=run, init_time=weather_init_time, cells=bundle.farms["h3_index"].to_list()
    )
    if cut is not None:
        run = run.filter(pl.col("valid_time") < weather_init_time + cut)
    if run.is_empty():
        return _empty_summary(), None
    return member_summary(run=run, farms=bundle.farms), run.select(
        pl.col("valid_time").max()
    ).item()


def build_inputs(
    *,
    native: pl.DataFrame,
    bundle: WindFarmBundle,
    weather_init_time: datetime | None,
    nwp_init_time: datetime,
) -> InputMatrix:
    """Return the inputs of the forecast from one origin, using one run's weather.

    The rows are every farm times every half-hour of the forecast, whatever the weather: a stale
    run, a truncated run, or no run at all still gives all the rows. The cut drops every native row
    of every cell from the run's first missing step onwards, so a gap inside a run masks every farm
    from that step on. A row is masked where no run is usable, where its end label falls after the
    last native step the cut keeps, where its lead from the run used exceeds `LAST_LEAD`, or where
    any of its weather inputs is null or non-finite after the join.

    The neural network's lead is the end label minus the run's 09:00 UTC stamp. A row more than
    `LAST_LEAD` after the run used, and every row when no run is usable, measures its lead from the
    day's run instead, so every lead the forecast serves lies within research's trained range.

    Args:
        native: Rows of the `nwp` table with `h3_index`, `init_time`, `ensemble_member`,
            `valid_time`, and the `WEATHER_COLUMNS`; only the run at `weather_init_time` is read.
        bundle: The bundle's farms, columns, and `fill_values`.
        weather_init_time: The 00Z run the weather comes from, or `None` when no run is usable.
        nwp_init_time: The day's 00Z run, which sets the forecast's origin.

    Returns:
        The input matrix.
    """
    valid_times = forecast_valid_times(nwp_init_time + _ORIGIN_OFFSET)
    grid = bundle.farms.select("time_series_id").join(
        pl.DataFrame({"valid_time": valid_times}, schema={"valid_time": pl.Datetime("us", "UTC")}),
        how="cross",
    )
    if weather_init_time is None:
        summary, last_step = _empty_summary(), None
    else:
        summary, last_step = _run_summary(
            native=native, bundle=bundle, weather_init_time=weather_init_time
        )
    rows = grid.join(
        summary, on=["time_series_id", "valid_time"], how="left", maintain_order="left"
    ).sort("time_series_id", "valid_time")
    valid_time = pl.col("valid_time")
    beyond_the_run = (
        pl.lit(value=True)
        if weather_init_time is None
        else valid_time - weather_init_time > LAST_LEAD
    )
    past_the_last_step = pl.lit(value=True) if last_step is None else valid_time > last_step
    weather_missing = pl.any_horizontal(
        ~pl.col(column).is_finite().fill_null(value=False) for column in WEATHER_INPUT_COLUMNS
    )
    masked = beyond_the_run | past_the_last_step | weather_missing
    lead_origin = (
        pl.when(beyond_the_run).then(pl.lit(nwp_init_time)).otherwise(pl.lit(weather_init_time))
    )
    network_lead_hours = (valid_time - lead_origin - RUN_TO_STAMP).dt.total_microseconds() / 3.6e9
    rows = rows.with_columns(**{MASKED_COLUMN: masked}, network_lead_hours=network_lead_hours)
    angle = pl.col("network_lead_hours") * (2.0 * np.pi / 24.0)
    rows = rows.with_columns(
        *(
            pl.when(pl.col(MASKED_COLUMN))
            .then(pl.lit(fill, dtype=pl.Float64))
            .otherwise(pl.col(column).cast(pl.Float64))
            .alias(column)
            for column, fill in zip(WEATHER_INPUT_COLUMNS, bundle.fill_values, strict=True)
        ),
        *(
            (pl.col("time_series_id") == time_series_id).cast(pl.Float64).alias(column)
            for time_series_id, column in bundle.farms.select(
                "time_series_id", "input_column"
            ).iter_rows()
        ),
        lead_sin_24h=angle.sin(),
        lead_cos_24h=angle.cos(),
        lead_hours_over_100=pl.col("network_lead_hours") / 100.0,
    ).with_columns(pl.col(MASKED_COLUMN).cast(pl.Float64))
    return InputMatrix(
        rows=rows.select(
            "time_series_id",
            "valid_time",
            *(pl.col(column).cast(pl.Float64) for column in bundle.columns),
            "network_lead_hours",
        )
    )
