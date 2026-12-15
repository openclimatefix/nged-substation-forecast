"""The 60-column input matrix and its standardisation."""

from datetime import datetime

import numpy as np
import polars as pl

from substation_demand_forecaster.bundle import PrimarySubstationBundle
from substation_demand_forecaster.ens_summary import SUMMARY_COLUMNS
from substation_demand_forecaster.features._common import (
    _TRAILING_WEATHER_START,
    INPUT_STEPS,
    N_LAG_FREE,
    PRIMARY_SUBSTATION_NN_V1_COLUMNS,
    SUMMARY_STEPS,
    InputMatrix,
)
from substation_demand_forecaster.features._expected_rows import _weather_columns
from substation_demand_forecaster.features._lags import (
    _power_on_half_hour_window,
    lag_columns,
    lag_indices,
)
from substation_demand_forecaster.features._sun_and_calendar import (
    calendar_columns,
    knot_position,
    lead_columns,
    sun_columns,
)
from substation_demand_forecaster.features._time import (
    _origin_index,
    _series_of_microseconds,
    _stamp_microseconds,
    _stamps_microseconds,
)
from substation_demand_forecaster.features._trailing_weather import (
    _run_trailing_weather,
    _values_on_half_hour_window,
    _weather_run,
)


def _check_columns(bundle: PrimarySubstationBundle) -> None:
    if bundle.column_names != PRIMARY_SUBSTATION_NN_V1_COLUMNS:
        msg = "the bundle's column order differs from the Primary substation neural net v1 recipe's"
        raise ValueError(msg)


def raw_input_matrix(
    *,
    bundle: PrimarySubstationBundle,
    summary: pl.DataFrame,
    cleaned_power: pl.DataFrame,
    nwp_init_time: datetime,
    weather_init_time: datetime | None,
) -> tuple[pl.DataFrame, np.ndarray]:
    """Return the keys and the raw (unstandardised) 60 input columns of one forecast.

    The 14 weather columns come from the weather run's summary rows, placed by valid time, so an
    older weather run's values land on the right input rows.

    Args:
        bundle: The bundle.
        summary: `summarise_runs`' output for the day's run and the runs of the 14 days before it.
            It must hold no run initialised after `nwp_init_time`.
        cleaned_power: `time_series_id`, `time`, and `power` of the Primaries' cleaned readings
            over the lag window, the 7 days ending 1 day before the native origin.
        nwp_init_time: The day's 00Z run, which keys the native origin, the half-hour
            indices, and the lead, calendar, sun, and lag columns.
        weather_init_time: The ENS run whose forecast fills the weather and trailing-weather
            columns: the day's run, an older run, or `None` for the training mean.

    Returns:
        The keys and the raw columns, as `InputMatrix.keys` and `InputMatrix.raw` describe them.
    """
    _check_columns(bundle)
    origin_index = _origin_index(nwp_init_time)
    origin_microseconds = _stamp_microseconds(origin_index)
    n_primaries = bundle.primaries.height
    run = _weather_run(summary=summary, weather_init_time=weather_init_time)
    summary_values = _values_on_half_hour_window(
        frame=run, columns=SUMMARY_COLUMNS, bundle=bundle, first=origin_index + 1,
        length=SUMMARY_STEPS,
    )[:, :, :INPUT_STEPS]  # fmt: skip
    target = origin_index + 1 + np.arange(INPUT_STEPS)
    valid_microseconds = _stamps_microseconds(target)
    lead_hours = (valid_microseconds - origin_microseconds) / 3.6e9
    calendar = calendar_columns(valid_microseconds=valid_microseconds, calendar=bundle.calendar)
    lead = lead_columns(lead_hours=lead_hours, lead_scale_hours=bundle.neural_net.lead_scale_hours)
    knots = knot_position(
        valid_microseconds=valid_microseconds, first_knot_month=bundle.neural_net.first_knot_month
    )
    origin = np.full(INPUT_STEPS, origin_index)
    day, week = lag_indices(target_index=target, origin_index=origin, lags=bundle.lags)
    lag_window = bundle.lags.week_steps
    lag_first = origin_index - bundle.lags.cap_steps - lag_window + 1
    power = _power_on_half_hour_window(
        cleaned_power=cleaned_power, bundle=bundle, first=lag_first, length=lag_window
    )
    trailing_weather = _run_trailing_weather(
        summary=summary,
        weather_init_time=weather_init_time,
        origin_index=origin_index,
        bundle=bundle,
    )
    raw = np.zeros(
        (n_primaries, INPUT_STEPS, len(PRIMARY_SUBSTATION_NN_V1_COLUMNS)), dtype=np.float32
    )
    for primary in bundle.primaries.iter_rows(named=True):
        p = primary["primary_index"]
        sun = sun_columns(
            valid_microseconds=valid_microseconds,
            latitude=primary["latitude"],
            longitude=primary["longitude"],
        )
        lag_block = []
        for which, index in enumerate((day, week)):
            fraction = power[p, index - lag_first]
            encoded = lag_columns(
                power=fraction, lag_index=index, target_index=target, which=which, bundle=bundle
            )
            lag_block.append(np.stack([fraction, encoded[:, 1], encoded[:, 2]], axis=1))
        raw[p] = np.concatenate(
            [
                _weather_columns(summary_values[:, p].T),
                sun,
                calendar,
                lead,
                *lag_block,
                np.stack([day, week], axis=1),
                knots[:, None],
                trailing_weather[p, :INPUT_STEPS],
            ],
            axis=1,
        )
    keys = pl.DataFrame(
        {
            "primary_index": np.repeat(np.arange(n_primaries, dtype=np.int64), INPUT_STEPS),
            "time_series_id": np.repeat(bundle.primaries["time_series_id"].to_numpy(), INPUT_STEPS),
            "valid_time": _series_of_microseconds(np.tile(valid_microseconds, n_primaries)),
            "lead_hours": np.tile(lead_hours, n_primaries),
            "target_half_hour_index": np.tile(target, n_primaries),
        }
    )
    return keys, raw.reshape(n_primaries * INPUT_STEPS, len(PRIMARY_SUBSTATION_NN_V1_COLUMNS))


def standardise_input_matrix(
    *, raw: np.ndarray, target_index: np.ndarray, bundle: PrimarySubstationBundle
) -> np.ndarray:
    """Return the standardised matrix the neural network reads from the raw columns.

    The 37 lag-free columns use float32 arithmetic, a clip at the bundle's input clip, and NaN as
    0. Each lag value is standardised in float64 and clipped, and a missing lag gets the missing
    encoding. The half-hour indices and the knot position pass through. The trailing-weather columns
    use float32 arithmetic, no clip, and a non-finite result as 0.

    Args:
        raw: `InputMatrix.raw`.
        target_index: The half-hour index of each row's valid time.
        bundle: The bundle's standardisers.

    Returns:
        Float32 (rows, 60).
    """
    standardisers = bundle.standardisers
    clip = bundle.neural_net.input_clip_sd
    x = np.zeros(raw.shape, dtype=np.float32)
    z37 = np.clip(
        (raw[:, :N_LAG_FREE] - standardisers.x37_mean) / standardisers.x37_std, -clip, clip
    )
    x[:, :N_LAG_FREE] = np.nan_to_num(z37, nan=0.0)
    slices = bundle.neural_net.column_slices
    for which, name in enumerate(("day_lag", "week_lag")):
        start, stop = slices[name]
        index_column = bundle.neural_net.lag_half_hour_index_columns[which]
        lag_index = raw[:, index_column].astype(np.int64)
        x[:, start:stop] = lag_columns(
            power=raw[:, start], lag_index=lag_index, target_index=target_index, which=which,
            bundle=bundle,
        )  # fmt: skip
        x[:, index_column] = raw[:, index_column]
    knot = bundle.neural_net.knot_position_column
    x[:, knot] = raw[:, knot]
    trailing_weather = (
        raw[:, _TRAILING_WEATHER_START:] - standardisers.trailing_weather_mean
    ) / standardisers.trailing_weather_std
    x[:, _TRAILING_WEATHER_START:] = np.where(np.isfinite(trailing_weather), trailing_weather, 0.0)
    return x


def build_input_matrix(
    *,
    bundle: PrimarySubstationBundle,
    summary: pl.DataFrame,
    cleaned_power: pl.DataFrame,
    nwp_init_time: datetime,
    weather_init_time: datetime | None,
) -> InputMatrix:
    """Return the 60 input columns of one forecast, raw and standardised.

    Args:
        bundle: The bundle.
        summary: `summarise_runs`' output for the day's run and the runs of the 14 days before it.
        cleaned_power: `time_series_id`, `time`, and `power` of the Primaries' cleaned readings
            over the lag window.
        nwp_init_time: The day's 00Z run.
        weather_init_time: The ENS run whose forecast fills the weather and trailing-weather
            columns: the day's run, an older run, or `None` for the training mean.

    Returns:
        The keys, the raw columns, and the standardised columns.

    Raises:
        ValueError: If the bundle's column order differs from the Primary substation neural net v1
            recipe's, or if `weather_init_time` is not `None` and is not a run in `summary`.
    """
    keys, raw = raw_input_matrix(
        bundle=bundle,
        summary=summary,
        cleaned_power=cleaned_power,
        nwp_init_time=nwp_init_time,
        weather_init_time=weather_init_time,
    )
    standardised = standardise_input_matrix(
        raw=raw, target_index=keys["target_half_hour_index"].to_numpy(), bundle=bundle
    )
    return InputMatrix(keys=keys, raw=raw, standardised=standardised)
