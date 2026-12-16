"""NWP processing and power/NWP join helpers.

This module handles three jobs. The first is temporal upsampling from the numerical weather
prediction (NWP) model's native step width onto the half-hourly grid the power observations sit
on. The second is processing the NWP into a form the feature pipeline can consume. The third is
the two NWP join modes: bulk training, and single-run inference.

Also the home of ``NWP_PUBLICATION_DELAY_HOURS``, the one constant that ties the two modes
together. Bulk mode derives each row's ``power_fcst_init_time`` from the delay. Single-run mode
derives ``nwp_init_time`` from the delay when the caller names no run. The constant is
re-exported from ``ml_core.features``, and its value is argued for on the constant itself.
"""

from datetime import datetime, timedelta
from typing import Final

import polars as pl
from contracts.common import UTC_DATETIME_DTYPE
from contracts.weather_schemas import Nwp

from ml_core.features._radiation import _pchip_edge_slope, _resample_radiation

NWP_PUBLICATION_DELAY_HOURS: Final[int] = 9
"""Hours after an NWP run's ``init_time`` before we treat that run as usable.

The delay stands in for when a run reaches *our* disk, not when Dynamical publish that run.
Dynamical publish each 00Z run between 08:05 and 08:20 UTC, and ``ecmwf_ens_schedule`` downloads it
at 10:30 UTC. A 00Z run is therefore ours from roughly 10:30, which is 10.5 hours after that run's
``init_time``, or about 14:40 UTC at worst once the download's retries are counted. The constant is
9 hours. For any delay above 6 hours and up to 12 hours, each of the four 6-hourly slots
(00/06/12/18 UTC) selects the same run that it selects at the 9-hour default, which is the run that
a healthy ingest has landed by that slot. Changing the constant changes the training features.

The feature pipeline uses the delay to derive ``power_fcst_init_time`` from ``nwp_init_time`` in
bulk mode, and to derive ``nwp_init_time`` when a single-run caller omits ``nwp_init_time``.
Without the delay, a forecast reconstructed for a past init time would join NWP runs that only
landed afterwards — lookahead bias rather than mere inaccuracy. ``select_analysis_proxy`` needs no
delay: in single-run mode ``_engineer_features`` caps the proxy at the NWP run that call already
selected.

Two bounds constrain the value, given one 00Z run a day and forecast slots at 00/06/12/18 UTC. The
06:00 slot must *not* see that morning's run, which has not landed yet, so the value must exceed 6
hours. The 12:00 slot *must* see that morning's run, so the value must not exceed 12 hours. Both
bounds move if ``ecmwf_ens_schedule``'s start time changes.
"""


def _join_nwp_bulk_mode(
    power_lf: pl.LazyFrame,
    processed_nwp: pl.LazyFrame | None,
    nwp_publication_delay_hours: int,
) -> pl.LazyFrame:
    """NWP-centric join for bulk training / multi-run backtesting.

    Produces one row per (time_series_id, nwp_init_time, valid_time, ensemble_member) with
    power_fcst_init_time derived per-row as nwp_init_time + nwp_publication_delay_hours. Each NWP
    run's first nwp_publication_delay_hours of valid times therefore precede the derived
    power_fcst_init_time. Those hindcast rows are kept here so that window features (e.g. weather
    rolling means) see the same predecessor rows as single-run mode. ``_engineer_features`` drops
    the hindcast rows after feature computation.

    ``power_lf`` carries no metadata: ``_engineer_features`` joins the metadata onto the result,
    because a valid_time with no power observation would otherwise lose its metadata here.
    """
    if processed_nwp is None:
        result = power_lf.with_columns(
            power_fcst_init_time=pl.col("valid_time"),
            nwp_init_time=pl.lit(None, dtype=UTC_DATETIME_DTYPE),
        )
    else:
        nwp_with_init = processed_nwp.with_columns(
            power_fcst_init_time=pl.col("nwp_init_time")
            + pl.duration(hours=nwp_publication_delay_hours)
        )
        result = nwp_with_init.join(power_lf, on=["time_series_id", "valid_time"], how="left")
    return result


def _resolve_nwp_init_time(
    nwp_init_time: datetime | None,
    power_fcst_init_time: datetime,
    nwp_publication_delay_hours: int,
) -> datetime:
    """The single-run NWP run identity: the caller's own value, or the derived fallback.

    Two callers share this function. ``_join_nwp_single_run`` does the join itself, and
    ``tabular_feature_engineer._check_or_warn_on_missing_control_member`` names the run in a
    degradation warning. Sharing keeps the two callers from drifting on what "the selected run"
    means.
    """
    return (
        nwp_init_time
        if nwp_init_time is not None
        else power_fcst_init_time - timedelta(hours=nwp_publication_delay_hours)
    )


def _join_nwp_single_run(
    power_lf: pl.LazyFrame,
    processed_nwp: pl.LazyFrame | None,
    power_fcst_init_time: datetime,
    nwp_init_time: datetime | None,
    nwp_publication_delay_hours: int,
) -> pl.LazyFrame:
    """Power-centric join for single-run production inference or backfilling.

    Stamps a constant power_fcst_init_time across all rows and joins exclusively the one NWP run
    identified by nwp_init_time. If nwp_init_time is None, it is derived as
    power_fcst_init_time - nwp_publication_delay_hours.

    ``power_lf`` carries no metadata — see ``_join_nwp_bulk_mode``.
    """
    nwp_init_time_val = _resolve_nwp_init_time(
        nwp_init_time=nwp_init_time,
        power_fcst_init_time=power_fcst_init_time,
        nwp_publication_delay_hours=nwp_publication_delay_hours,
    )
    power_with_init = power_lf.with_columns(
        power_fcst_init_time=pl.lit(power_fcst_init_time),
        nwp_init_time=pl.lit(nwp_init_time_val),
    )
    if processed_nwp is None:
        result = power_with_init
    else:
        result = power_with_init.join(
            processed_nwp, on=["time_series_id", "valid_time", "nwp_init_time"], how="left"
        )
    return result


_RESAMPLE_KEY_COLUMNS: Final[frozenset[str]] = frozenset(
    {"nwp_init_time", "ensemble_member", "time_series_id", "nwp_model_id"}
)
"""The columns that identify one independent run, ensemble member, and series for resampling."""

WIND_COMPONENT_COLUMNS: Final[tuple[str, ...]] = (
    "wind_u_10m",
    "wind_v_10m",
    "wind_u_100m",
    "wind_v_100m",
)
"""The eastward and northward wind components that `pchip_wind_components` interpolates."""


def _upsample_nwp_to_half_hourly(
    nwp_lf: pl.LazyFrame,
    *,
    solar_coordinates: pl.LazyFrame | None = None,
    strict_radiation_schedule: bool = True,
    pchip_wind_components: bool = False,
) -> pl.LazyFrame:
    """Resample weather to half-hours within each independent run/member/series.

    Radiation is a mean over the native interval ending at its timestamp, so its dedicated
    path conserves each short-wave window's energy. Long-wave uses piecewise cubic Hermite
    interpolating polynomial (PCHIP) interpolation through native means placed at interval
    midpoints, evaluated at half-hour midpoints.
    Source-missing radiation windows stay null. Other numeric fields use point interpolation and
    categories use forward fill; both can fill interior source nulls. With
    `pchip_wind_components`, the four wind components are interpolated with PCHIP instead, as
    `_pchip_point_values` describes.
    Radiation policy and explanatory plots:
    <https://openclimatefix.github.io/nged-substation-forecast/architecture/nwp-variable-conventions/#radiation-resampling>.

    Args:
        nwp_lf: Original native NWP with init_time renamed to nwp_init_time.
        solar_coordinates: Site latitude/longitude by time_series_id, required for short-wave.
        strict_radiation_schedule: Raise on unsupported radiation source/lead times. Serving passes
            False to log the fault and retain null radiation over unsupported windows.
        pchip_wind_components: Interpolate the columns of `WIND_COMPONENT_COLUMNS` with PCHIP
            through each group's non-null native values, rather than linearly. Every other
            column is unaffected.

    Returns:
        A lazy half-hourly frame with the original columns and numeric dtypes.
    """
    schema_names = nwp_lf.collect_schema().names()
    all_weather_vars = Nwp.all_weather_var_names()
    unrecognised = [
        col
        for col in schema_names
        if col != "valid_time" and col not in all_weather_vars and col not in _RESAMPLE_KEY_COLUMNS
    ]
    if unrecognised:
        # A column that is neither a weather variable nor a key must not silently become a group
        # key: a weather variable added to `Nwp` later would otherwise collapse the half-hourly
        # grid without raising, in any code that has not yet listed the new variable.
        msg = (
            f"Unrecognised NWP columns, neither weather variables nor resample keys: {unrecognised}"
        )
        raise ValueError(msg)
    group_cols = [col for col in schema_names if col in _RESAMPLE_KEY_COLUMNS]
    continuous_cols_excluding_radiation = [
        col
        for col in schema_names
        if col in Nwp.continuous_var_names() and col not in Nwp.radiation_var_names
    ]
    categorical_cols = [col for col in schema_names if col in Nwp.categorical_var_names]

    # Build 30-min time grid per group: aggregate min/max valid_time per group,
    # expand each row into a list of half-hourly datetimes, then explode to rows.
    time_grid = (
        nwp_lf.group_by(group_cols)
        .agg(
            pl.col("valid_time").min().alias("_start"),
            pl.col("valid_time").max().alias("_end"),
        )
        .with_columns(
            pl.datetime_ranges(
                start=pl.col("_start"),
                end=pl.col("_end"),
                interval="30m",
            ).alias("valid_time")
        )
        .drop("_start", "_end")
        # empty_as_null=False matches the Polars 2.0 default and silences the deprecation warning.
        # The two settings, empty_as_null=True and empty_as_null=False, differ only when the range
        # comes out empty: True yields a null, False yields an empty list. The setting has no effect
        # on output today. _start/_end are the min/max valid_time of a non-empty group, so start <=
        # end and datetime_ranges returns at least the single-point list [_start]. The empty-list
        # branch the two settings disagree on is therefore unreachable. valid_time is a non-nullable
        # datetime, so _start/_end are never null either. Even a null range would explode to a
        # single null row identically under both settings.
        .explode("valid_time", empty_as_null=False)
    )

    # Left-join original NWP onto the grid; new 30-min rows come in as nulls.
    upsampled = time_grid.join(nwp_lf, on=[*group_cols, "valid_time"], how="left")

    # Fill nulls within each group, never crossing group boundaries.
    # order_by="valid_time" ensures correct temporal ordering within each group window.
    if continuous_cols_excluding_radiation:
        upsampled = upsampled.with_columns(
            pl.col(col).interpolate().over(group_cols, order_by="valid_time")
            for col in continuous_cols_excluding_radiation
        )
    if categorical_cols:
        upsampled = upsampled.with_columns(
            pl.col(col).forward_fill().over(group_cols, order_by="valid_time")
            for col in categorical_cols
        )

    radiation_cols = sorted(Nwp.radiation_var_names.intersection(schema_names))
    if radiation_cols:
        radiation = _resample_radiation(
            native=nwp_lf,
            group_cols=group_cols,
            solar_coordinates=solar_coordinates,
            strict_schedule=strict_radiation_schedule,
        )
        upsampled = (
            upsampled.drop(radiation_cols)
            .join(radiation, on=[*group_cols, "valid_time"], how="left")
            .select(schema_names)
        )
    wind_cols = [col for col in WIND_COMPONENT_COLUMNS if col in schema_names]
    if pchip_wind_components and wind_cols:
        grid = time_grid.select(*group_cols, "valid_time")
        for col in wind_cols:
            pchip = _pchip_point_values(native=nwp_lf, grid=grid, group_cols=group_cols, column=col)
            upsampled = (
                upsampled.drop(col)
                .join(pchip, on=[*group_cols, "valid_time"], how="left", maintain_order="left")
                .select(schema_names)
            )
    return upsampled


def _pchip_point_values(
    *, native: pl.LazyFrame, grid: pl.LazyFrame, group_cols: list[str], column: str
) -> pl.LazyFrame:
    """Return the PCHIP interpolant of one point-valued column at every half-hour of the grid.

    The interpolant is the piecewise cubic Hermite interpolating polynomial (PCHIP) of Fritsch and
    Carlson, with the slopes SciPy's `PchipInterpolator` uses, fitted per group through the
    group's non-null, non-NaN native values. Interior slopes are the weighted harmonic mean of the
    two neighbouring secants, or zero where those secants differ in sign or either is zero, which
    keeps the curve from overshooting the data. The two end slopes come from `_pchip_edge_slope`,
    which applies SciPy's one-sided rule. Native step widths may be uneven, such as ECMWF ENS's
    3-hourly steps to 144 hours and 6-hourly steps after.

    Production must never raise on an incomplete run, so every pattern of missing values has an
    answer. A null or NaN native value is skipped, and the curve passes through the remaining
    values across the gap. Two values give a straight line between them. A single value is
    returned only at its own timestamp. A grid timestamp before a group's first value or after
    its last is null, never extrapolated.

    Args:
        native: One row per `group_cols` and `valid_time`, holding `column` as a nullable float.
            Each `valid_time` must lie on `grid`, as the native stamps do on the half-hour grid
            spanning them; any interval ending at an off-grid stamp comes out null.
        grid: Exactly `group_cols` and `valid_time`, one row per half-hour of each group.
        group_cols: The columns identifying one independent run, member, and series.
        column: The name of the column to interpolate.

    Returns:
        Exactly `group_cols`, `valid_time`, and `column` in its source dtype, one row per row of
        `grid`, in no particular order.
    """
    dtype = native.collect_schema()[column]
    hours = (
        pl.col("valid_time").diff().over(group_cols, order_by="valid_time")
    ).dt.total_microseconds() / 3.6e9
    value = pl.col("_value")
    knots = (
        native.select(*group_cols, "valid_time", _value=pl.col(column).cast(pl.Float64))
        .filter(value.is_not_null() & value.is_not_nan())
        .with_columns(
            _earlier_width=hours,
            _earlier_secant=value.diff().over(group_cols, order_by="valid_time") / hours,
        )
        .with_columns(
            _later_width=pl.col("_earlier_width").shift(-1).over(group_cols, order_by="valid_time"),
            _later_secant=pl.col("_earlier_secant")
            .shift(-1)
            .over(group_cols, order_by="valid_time"),
        )
    )
    left_h, right_h = pl.col("_earlier_width"), pl.col("_later_width")
    left_d, right_d = pl.col("_earlier_secant"), pl.col("_later_secant")
    left_weight, right_weight = 2 * right_h + left_h, right_h + 2 * left_h
    derivative = (
        pl.when(left_h.is_not_null() & right_h.is_not_null())
        .then(
            pl.when(left_d * right_d > 0)
            .then((left_weight + right_weight) / (left_weight / left_d + right_weight / right_d))
            .otherwise(0.0)
        )
        .when(right_h.is_not_null())
        .then(
            _pchip_edge_slope(
                width=right_h,
                next_width=right_h.shift(-1).over(group_cols, order_by="valid_time"),
                slope=right_d,
                next_slope=right_d.shift(-1).over(group_cols, order_by="valid_time"),
            )
        )
        .when(left_h.is_not_null())
        .then(
            _pchip_edge_slope(
                width=left_h,
                next_width=left_h.shift(1).over(group_cols, order_by="valid_time"),
                slope=left_d,
                next_slope=left_d.shift(1).over(group_cols, order_by="valid_time"),
            )
        )
        # A lone value has no slope, and is only ever read at its own timestamp.
        .otherwise(0.0)
    )
    knots = (
        knots.with_columns(_derivative=derivative)
        .with_columns(
            _later_value=value.shift(-1).over(group_cols, order_by="valid_time"),
            _later_derivative=pl.col("_derivative")
            .shift(-1)
            .over(group_cols, order_by="valid_time"),
        )
        .select(
            *group_cols,
            "_value",
            "_derivative",
            "_later_width",
            "_later_value",
            "_later_derivative",
            _knot_time=pl.col("valid_time"),
        )
    )
    # Each grid row takes the last native value at or before it, which with that value's
    # successor brackets the interval the row falls in.
    located = (
        grid.join(
            knots.select(*group_cols, "_knot_time", valid_time=pl.col("_knot_time")),
            on=[*group_cols, "valid_time"],
            how="left",
        )
        .with_columns(pl.col("_knot_time").forward_fill().over(group_cols, order_by="valid_time"))
        .join(knots, on=[*group_cols, "_knot_time"], how="left")
    )
    width = pl.col("_later_width")
    offset = (pl.col("valid_time") - pl.col("_knot_time")).dt.total_microseconds() / 3.6e9
    t = offset / width
    hermite = (
        (2 * t**3 - 3 * t**2 + 1) * value
        + (t**3 - 2 * t**2 + t) * width * pl.col("_derivative")
        + (-2 * t**3 + 3 * t**2) * pl.col("_later_value")
        + (t**3 - t**2) * width * pl.col("_later_derivative")
    )
    # A null offset (before the first value) or a null width (after the last) leaves the row null.
    interpolated = pl.when(offset == 0).then(value).when(offset < width).then(hermite)
    return located.select(*group_cols, "valid_time", **{column: interpolated.cast(dtype)})
