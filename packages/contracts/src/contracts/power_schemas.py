"""Contracts for NGED's power telemetry and for the forecasts we make from it.

The half-hourly ``PowerTimeSeries`` observations as they arrive from NGED, the
``TimeSeriesMetadata`` table describing each series, the ``PowerForecast`` schema every model
emits, and the ``EffectiveCapacity`` estimate the metrics pipeline divides the mean absolute
error by, to express that error as a fraction of the series' capacity.
"""

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, ClassVar, Final, NamedTuple, Self

import patito as pt
import polars as pl

from .common import (
    DELIVERY_QUANTILES,
    MAX_PLAUSIBLE_DATETIME,
    MIN_PLAUSIBLE_DATETIME,
    UTC_DATETIME_DTYPE,
    _get_time_series_id_dtype,
    check_datetime_bounds,
    quantile_label,
    split_by_datetime_plausibility,
)


class DropImplausibleRowsResult(NamedTuple):
    """Result of ``PowerTimeSeries.drop_implausible_rows``."""

    survivors: pl.DataFrame
    n_dropped: int


POWER_TIMESTAMPS_CORRECTED_BEFORE: Final[datetime] = datetime(2026, 3, 26, 8, 30, tzinfo=UTC)
"""NGED's power timestamps are half an hour late before this instant, and correct from this instant
onwards.

A reading whose timestamp `T` falls before this instant is the mean over `(T - 60 min, T - 30 min]`,
not the `(T - 30 min, T]` the `time` field states. This instant is NGED's own account of where the
fault stops, not a changepoint fitted from the readings. NGED's archive still carries the late
timestamps: the earlier readings have not been republished. Three independent measurements are
consistent with NGED's account — two against the sun's own position on a clear day, the third
against satellite irradiance:
<https://openclimatefix.github.io/nged-ml-research/studies/beam-diffuse-split/#the-power-timestamps-before-26-march-2026-are-half-an-hour-late>.

The repair applies to every `time_series_id`. NGED report that they convert every series in the
trial area through one code path, so no series can have escaped the fault. That report is what the
fleet-wide scope rests on: the published measurements cover the six metered solar farms only,
because each measurement needs a series whose output follows the sun. A substation load profile has
no equivalent.
"""


POWER_SIGN_CORRECTED_BEFORE: Final[Mapping[int, datetime]] = {
    28: datetime(2026, 11, 25, 8, 30, tzinfo=UTC),
}
"""Per `time_series_id`, the sign-change time before which NGED's power values have the wrong sign.

A series' sign-change time is the `endTime` of the first reading NGED stored with the correct sign.
The ingest negates every reading of the series stamped before its sign-change time.

Series 28 is a grid supply point (Bicker Fen 132kV). NGED confirmed that the series has the correct
sign from 08:30 UTC on 25 November 2026, the reading whose `endTime` in NGED's JSON is
`2026-11-25 08:30:00 UTC`, and that every earlier value has the wrong sign. The sign-change time
comes from NGED's report, and the stored values agree with it: they change sign between the readings
with `endTime` 08:00 and 08:30 that day. NGED produced the readings before the sign-change time with
one query and the readings from the sign-change time onwards with a new query, which fixed the sign.
NGED's archive still carries the wrong sign: the earlier readings have not been republished. Should
NGED republish them with the correct sign, the entry for series 28 has to be removed before the next
rebuild, or our ingest will negate readings NGED has already corrected.

The Dagster check ``power_sign_repair_matches_expected_readings`` warns when series 28's stored
readings around its sign-change time differ from a hard-coded copy of the correctly signed readings.
The check covers series 28 only, so a new entry needs its own expected readings in that check.
"""


class PowerTimeSeries(pt.Model):
    """Half-hourly power observations (MW or MVA), one row per (time_series_id, time)."""

    time_series_id: int = _get_time_series_id_dtype()

    time: datetime = pt.Field(
        dtype=UTC_DATETIME_DTYPE,
        description=(
            "End time of the 30-minute observation period (all NGED data is already half-hourly)."
            " A value before `POWER_TIMESTAMPS_CORRECTED_BEFORE` is NGED's own timestamp moved 30"
            " minutes earlier by `correct_late_timestamps`. NGED's feed stamped every reading half"
            " an hour late until that instant, and has stamped every reading correctly since."
            f" Must fall between {MIN_PLAUSIBLE_DATETIME:%Y-%m-%d} and"
            f" {MAX_PLAUSIBLE_DATETIME:%Y-%m-%d} (enforced by `validate`, not by the field, because"
            " Patito ignores `ge`/`le` on datetime fields — see `check_datetime_bounds`)."
        ),
    )

    power: float = pt.Field(
        dtype=pl.Float32,
        ge=-1000,
        le=1000,
        description=(
            "Average power (MW or MVA) over the preceding 30-minute period. Unit defined in "
            "TimeSeriesMetadata."
            " This is what the meter recorded, so an hour in which the network operator capped"
            " a generator's export reads as the capped value rather than as the power that was"
            " available. The `PowerForecast` quantile columns are defined the other way round."
            " Sign convention depends on `substation_type` in `TimeSeriesMetadata`, and describes"
            " a direction, so it applies only where `units` is `MW`. A series metered in `MVA`"
            " reports the magnitude of the flow and cannot see direction, so reverse power flow"
            " appears as a rise rather than as a change of sign. A negative value is then a fault"
            " between the meter and us rather than an export. Where `POWER_SIGN_CORRECTED_BEFORE`"
            " lists a series, each value of that series stamped before the listed instant is NGED's"
            " value negated by `correct_wrong_signs`. See the Sign convention section in"
            " this package's README.md, also published at"
            " https://openclimatefix.github.io/nged-substation-forecast/roadmap/forecast-building-blocks/#sign-convention."
        ),
    )

    @classmethod
    def validate(  # ty: ignore[incompatible-method-override]
        cls,
        dataframe: pl.DataFrame,
        columns: Sequence[str] | None = None,
        allow_missing_columns: bool = False,
        allow_superfluous_columns: bool = False,
        drop_superfluous_columns: bool = False,
    ) -> pt.DataFrame[Self]:
        """Validate the given dataframe, ensuring time is plausible, at :00 or :30, and unique."""
        validated_df = super().validate(
            dataframe=dataframe,
            columns=columns,
            allow_missing_columns=allow_missing_columns,
            allow_superfluous_columns=allow_superfluous_columns,
            drop_superfluous_columns=drop_superfluous_columns,
        )

        # Validate time falls in the plausible range (Patito ignores `ge`/`le` on datetime fields)
        check_datetime_bounds(validated_df, "time")

        # Validate time is at :00 or :30
        minutes = validated_df["time"].dt.minute()
        if not minutes.is_in([0, 30]).all():
            raise ValueError("time must be at the top or bottom of the hour (minute 00 or 30).")

        # Validate uniqueness of (time_series_id, time)
        if validated_df.select(["time_series_id", "time"]).is_duplicated().any():
            raise ValueError("Duplicate entries found for (time_series_id, time).")

        # Validate the time_series_id column is sorted
        if not validated_df["time_series_id"].is_sorted():
            raise ValueError("time_series_id is not sorted!")

        # Validate the time column is sorted (within each time_series_id group)
        if (
            not validated_df.group_by("time_series_id")
            .agg(pl.col("time").diff().min() > 0)["time"]
            .all()
        ):
            raise ValueError("the `time` column is not sorted!")

        return validated_df

    @classmethod
    def correct_late_timestamps(cls, dataframe: pl.DataFrame) -> pl.DataFrame:
        """Move every `time` before ``POWER_TIMESTAMPS_CORRECTED_BEFORE`` back by 30 minutes.

        NGED stamped this feed half an hour late until ``POWER_TIMESTAMPS_CORRECTED_BEFORE``, and
        have stamped the feed correctly since. The constant's docstring holds the evidence and the
        scope. Repairing at ingestion is what lets the `time` field mean the same half-hour for
        every row, so no consumer has to know which side of that instant a row was stamped on.

        Call ``correct_late_timestamps`` BEFORE ``drop_implausible_rows``, and only at a boundary
        that receives NGED's raw JSON. ``drop_implausible_rows`` has to judge the timestamp that
        will actually be stored. In the reverse order, a reading whose repaired timestamp falls
        outside the plausible range survives the drop and then raises out of ``validate``. One
        malformed external reading would then fail the whole ingest run.

        The repair cannot collide with an existing row or disturb the sort order. The repair shifts
        a contiguous prefix of each series by a constant. Every shifted timestamp lands more than
        30 minutes before the first unshifted timestamp. A repaired series has no reading at
        ``POWER_TIMESTAMPS_CORRECTED_BEFORE - 30 min``, because NGED never published that
        half-hour.

        Args:
            dataframe: A frame with a `time` column already cast to ``UTC_DATETIME_DTYPE``; need
                not yet be validated.

        Returns:
            `dataframe` with `time` corrected, and every other column untouched.
        """
        return dataframe.with_columns(
            time=pl.when(pl.col("time") < POWER_TIMESTAMPS_CORRECTED_BEFORE)
            .then(pl.col("time").dt.offset_by("-30m"))
            .otherwise(pl.col("time"))
        )

    @classmethod
    def correct_wrong_signs(cls, dataframe: pl.DataFrame) -> pl.DataFrame:
        """Negate `power` for readings stamped before their series' `POWER_SIGN_CORRECTED_BEFORE`.

        Repairing at ingestion is what lets `power` carry the same sign convention for every row of
        a series, so no consumer has to know which side of the instant a row was stamped on. Call
        this after ``correct_late_timestamps``, so that the comparison uses the stored `time`. The
        two repairs do not interact in practice, because the sign instant falls eight months after
        the timestamp fault ended.

        Args:
            dataframe: A frame with `time_series_id`, `time` (cast to ``UTC_DATETIME_DTYPE``) and
                `power` columns; need not yet be validated.

        Returns:
            `dataframe` with `power` negated for the readings that need it, and every other column
            untouched.
        """
        # `wrong_sign` is a Polars expression that evaluates to a boolean mask, one value per row:
        # true where the row belongs to a series in `POWER_SIGN_CORRECTED_BEFORE` and its `time` is
        # before that series' instant. The loop ORs one condition per listed series onto a mask that
        # starts all false, so a series not in the mapping is never negated.
        wrong_sign = pl.lit(False)
        for time_series_id, corrected_before in POWER_SIGN_CORRECTED_BEFORE.items():
            wrong_sign = wrong_sign | (
                (pl.col("time_series_id") == time_series_id) & (pl.col("time") < corrected_before)
            )
        # Negate `power` where the mask is true. Every other column, and every other row, is kept.
        return dataframe.with_columns(
            power=pl.when(wrong_sign).then(-pl.col("power")).otherwise(pl.col("power"))
        )

    @classmethod
    def drop_implausible_rows(cls, dataframe: pl.DataFrame) -> DropImplausibleRowsResult:
        """Drop rows with a malformed ``time``, returning ``(survivors, n_dropped)``.

        A row is dropped when its ``time`` lies outside the plausible datetime range, is null, or
        does not fall on the top or bottom of the hour (minute 00 or 30). The schema declares
        ``time`` non-nullable, so a null this early is already malformed. All three conditions
        indicate a malformed upstream reading — not a bug in our own pipeline — so under [inherent
        stability](https://openclimatefix.github.io/nged-substation-forecast/design-philosophy/inherent-stability/)
        an ingestion boundary should degrade the batch rather than abort it entirely.

        Dropping rows exists alongside ``validate``, which stays strict. ``validate`` raises on
        two of the three conditions above: a ``time`` outside the plausible range, and a ``time``
        that is not on the top or bottom of the hour. The third condition, a null ``time``, is
        rejected earlier still, by the non-nullable field. ``validate`` is also used as a hard
        assertion in tests and R&D code, where a raise-on-violation contract must not silently
        change.

        Call this method BEFORE ``validate``, and only at a boundary that receives data from
        outside our system (e.g. NGED's raw JSON feed). The uniqueness and sortedness checks in
        ``validate`` are NOT relaxed here, and should keep raising. A duplicate row or an unsorted
        column indicates a bug in OUR pipeline rather than malformed external data.

        Args:
            dataframe: An already-cast frame with a ``time`` column; need not yet be validated.

        Returns:
            ``(survivors, n_dropped)``. ``survivors`` keeps ``dataframe``'s row order.
        """
        survivors, _ = split_by_datetime_plausibility(dataframe, "time")
        # `dt.minute()` is null for a null `time` and `.filter()` drops a row on a null predicate,
        # so this also drops the null `time`s the non-nullable schema forbids.
        survivors = survivors.filter(pl.col("time").dt.minute().is_in([0, 30]))
        # The dropped-row count is computed as a difference in `height` (a frame's row count),
        # rather than by summing the rejected partitions. Whatever a filter does with a null
        # predicate, a height difference counts every row that left exactly once.
        return DropImplausibleRowsResult(survivors, dataframe.height - survivors.height)

    # Define columns_to_sort_by as a ClassVar so Patito/Pydantic knows it is not a data field
    columns_to_sort_by: ClassVar[tuple[str, str]] = ("time_series_id", "time")


DROP_REASONS: Final[tuple[str, ...]] = ("substation_zero", "initial_analogue_noise")
"""The vocabulary of `CleanedPowerTimeSeries.drop_reason`: one name per cleaning rule.

A rule's author adds the rule's reason here, in the same change that adds the rule to
`nged_data.cleaning.flag_nged_power`. `drop_reason` is a `String` column constrained to this
tuple, not a `pl.Enum`: an Enum column written through `write_deltalake` makes every later read
raise a `SchemaError`, and the readers filter on this column.
"""


class CleanedPowerTimeSeries(PowerTimeSeries):
    """`PowerTimeSeries` plus the reason a row was flagged by cleaning, one row per input row.

    The cleaned table holds every raw row exactly once. A null `drop_reason` marks a row that
    passed every cleaning rule, and readers use only those rows. Subclassing keeps
    `PowerTimeSeries.validate`'s datetime-bound, sort-order, and key-uniqueness checks.
    """

    drop_reason: str | None = pt.Field(
        dtype=pl.String,
        constraints=pl.col("drop_reason").is_null() | pl.col("drop_reason").is_in(DROP_REASONS),
        description=(
            "Null for a row that passed every cleaning rule. Otherwise the name of the rule that"
            " flagged the row, one of `DROP_REASONS`."
        ),
    )


LIST_OF_TIME_SERIES_TYPES: Final[tuple[str, ...]] = (
    "BESS",
    "Biofuel",
    "CHP",
    "Data Centre",
    "Disaggregated Demand",
    "Energy from Waste",
    "EV Charging",
    "Geothermal",
    "Hydro",
    "Hydrogen Electrolysis",
    "Industrial Demand",
    "Mixed (Demand)",
    "Mixed (Generation)",
    "Other (Demand)",
    "Other (Generation)",
    "Other (Storage)",
    "Peaking Plant",
    "PV",
    "Rail",
    "Raw Flow",
    "Synchronous Condenser",
    "Wind",
)
"""All time-series type values used in NGED data.

Types present in the V1 trial area: BESS, Biofuel, Disaggregated Demand, Other (Generation), PV,
Raw Flow, Wind.

Notes:

- BESS: Battery energy storage system.
- Disaggregated Demand: In the trial area, exclusively associated with "Primary" substations. All
  "Primary" substations in the trial area have their `Type` in NGED's JSON set to "Disaggregated
  Demand". Indicates that NGED have already removed metered generation connected to that primary.
- PV: Photovoltaic (solar).
- Raw Flow: Used for bulk supply point (BSP) and grid supply point (GSP) substations.
"""


class TimeSeriesMetadata(pt.Model):
    """One row per time series — a substation or a customer meter.

    Carries the series' name, location, H3 index, and substation type.

    The location of a series is the area the series supplies where NGED has it, and otherwise the
    substation's point. For a Primary substation the area is its supply area, and for a
    generator it is the extent of the generation site. `area_wkt` holds that geometry, and
    `latitude` and `longitude` hold its centre. NGED computes the centre with SQL Server's
    `Location.EnvelopeCenter()`, which is the centre of the geometry's bounding box. For a polygon
    the centre is only an approximation, and is not the polygon's centroid. For a single point the
    centre is the point itself.

    In NGED's JSON files in the old format, uploaded before 2026-12-01 18:23 UTC, a polygon's centre
    is `Area.CenterLat` and `Area.CenterLon`. A single point has no `Area` centre, and the point is
    in the top-level `Latitude` and `Longitude`. `nged_data.read_nged_json` explains why the bucket
    holds both formats.
    """

    time_series_id: int = _get_time_series_id_dtype(unique=True)

    time_series_name: str = pt.Field(
        dtype=pl.String,
        description="Human-readable name for the substation or asset.",
        examples=[
            "ALFORD 33 11kV S STN",
            "BAMBERS FARM WIND GENERATION MABLETHORPE 33kV S ST",
            "Leverton Solar Park",
        ],
    )

    time_series_type: str = pt.Field(
        dtype=pl.Enum(LIST_OF_TIME_SERIES_TYPES),
        description=(
            "Asset category (e.g. ‘PV’, ‘Wind’, ‘Disaggregated Demand’). See "
            "LIST_OF_TIME_SERIES_TYPES."
        ),
    )

    units: str = pt.Field(
        dtype=pl.Enum(["MW", "MVA"]),
        description=(
            "Power unit for this time series: ‘MW’ (active power) or ‘MVA’ (apparent power)."
        ),
    )

    licence_area: str = pt.Field(
        dtype=pl.Enum(["EMids"]),
        description="NGED licence area (for the trial area, this is always ‘EMids’).",
    )

    substation_number: int = pt.Field(
        dtype=pl.Int32,
        gt=0,
        lt=1_000_000,
        description=(
            "Each customer meter in the NGED trial area has its own "
            "substation_number (not one per physical substation)."
        ),
    )

    SUBSTATION_TYPES: ClassVar[tuple[str, ...]] = ("Primary", "BSP", "GSP")
    """The `substation_type` values that mean "a substation", as opposed to a generator or a
    battery at an `HV Customer` or `EHV Customer` connection."""

    substation_type: str = pt.Field(
        dtype=pl.Enum(["BSP", "EHV Customer", "GSP", "HV Customer", "Primary"]),
        description=(
            "Substation voltage level / role: BSP, EHV Customer, GSP, HV Customer, or Primary."
            " BSP = bulk supply point. GSP = grid supply point. HV = high voltage."
            " EHV = extra high voltage."
        ),
    )

    latitude: float = pt.Field(
        dtype=pl.Float32,
        ge=49,
        le=61,  # UK latitude range
        description=(
            "Latitude in decimal degrees of the centre of the bounding box of the series' location."
            " This centre is NGED's `Location.CenterLat`. See the class docstring."
        ),
    )

    longitude: float = pt.Field(
        dtype=pl.Float32,
        ge=-9,
        le=2,  # UK longitude range
        description=(
            "Longitude in decimal degrees of the centre of the bounding box of the series'"
            " location. This centre is NGED's `Location.CenterLon`. See the class docstring."
        ),
    )

    information: str | None = pt.Field(
        dtype=pl.String,
        allow_missing=True,
        description=(
            "Free-text note from NGED about a known meter fault or a customer's status. Null for"
            " most series."
        ),
    )

    area_wkt: str | None = pt.Field(
        dtype=pl.String,
        allow_missing=True,
        # Maps to the nested Location.WKT field in NGED's source JSON.
        description=(
            "Well-known text (WKT) geometry of the series' location: a POINT, a POLYGON, or a"
            " MULTIPOLYGON. See the class docstring. Null for a single point in a file that NGED"
            " uploaded before 2026-12-01 18:23 UTC, because those files carry no WKT for a point."
        ),
    )

    h3_res_5: int = pt.Field(
        dtype=pl.UInt64,
        description="H3 discrete spatial index at resolution 5.",
    )


POWER_FCST_QUANTILE_COLUMNS: Final[tuple[str, ...]] = tuple(
    f"power_fcst_{quantile_label(quantile)}" for quantile in DELIVERY_QUANTILES
)
"""The 13 quantile columns of ``PowerForecast``, lowest level first: ``power_fcst_p1`` …
``power_fcst_p99``, one per level of ``contracts.common.DELIVERY_QUANTILES``."""

_POWER_FCST_DESCRIPTION: Final[str] = (
    " The power forecast is in units of MW (active power) or MVA (apparent power)."
    " The unit is defined in the `TimeSeriesMetadata` for this `time_series_id`."
    " This forecasts the power *available*: what the series would have exported or drawn"
    " had no active-network-management (ANM) instruction been in force. A generator on a"
    " flexible connection can be told to turn down when the local electricity network"
    " fills, and that instruction is a network decision rather than a weather outcome, so"
    " it falls outside what this column describes. Holding a delivered forecast down to a"
    " cap the operator has set is the consumer's own step, and the same assumption is what"
    " the `power_forecast` delivery block means by a normal running arrangement — see"
    " https://openclimatefix.github.io/nged-substation-forecast/roadmap/forecast-building-blocks/#the-idea."
    " `PowerTimeSeries.power` is the opposite convention: a metered value that already"
    " carries any curtailment the operator instructed."
    " Sign convention depends on `substation_type` in `TimeSeriesMetadata`, and describes"
    " a direction, so it applies only where `units` is `MW` — see the Sign convention"
    " section in this package's README.md, also published at"
    " https://openclimatefix.github.io/nged-substation-forecast/roadmap/forecast-building-blocks/#sign-convention."
    " Rows read back from the internal `power_forecasts` Delta table carry reduced"
    " precision: values are rounded to a 13-bit significand at write time"
    " (max relative error 2^-13 ≈ 1.2e-4, far below forecast error) to aid compression;"
    " see `delta_store.power_forecasts`."
)
"""The description every ``PowerForecast`` quantile column shares after its own first sentence."""


def _power_fcst_quantile_field(quantile: float) -> Any:
    """Return the ``pt.Field`` for the ``PowerForecast`` quantile column at ``quantile``.

    Each column must be finite, and must be at least the column at the next lower level. Patito
    has no model-level constraint, so the ordering check lives on each field. The finite check is
    explicit because a NaN passes the ordering check: ``b >= a`` accepts (NaN, NaN) and (1, NaN).
    """
    position = DELIVERY_QUANTILES.index(quantile)
    column = POWER_FCST_QUANTILE_COLUMNS[position]
    constraints = [pl.col(column).is_finite()]
    if position > 0:
        constraints.append(pl.col(column) >= pl.col(POWER_FCST_QUANTILE_COLUMNS[position - 1]))
    return pt.Field(
        dtype=pl.Float32,
        constraints=constraints,
        description=(
            f"The {quantile:g} quantile of the power forecast: the forecaster's estimate of the"
            f" power that the actual value falls at or below with probability {quantile:g}."
            + _POWER_FCST_DESCRIPTION
        ),
    )


FoldId = str
"""Fold identifier for ``PowerForecast.fold_id``.

A CV fold's id is a short label defined in ``conf/cv/default.yaml`` (e.g.
``"mid_2025_to_mid_2026"``); fold identity is config-driven, never hard-coded here. ``"live"`` is
the reserved sentinel for a production forecast that belongs to no CV fold.
"""


class PowerForecast(pt.Model):
    """Forecast data schema for a quantile forecast of power.

    One row per time series, per forecast run, per target time — the three columns of
    ``PRIMARY_KEY``, declared below in that order. Each row carries the forecast at the 13 quantile
    levels of ``contracts.common.DELIVERY_QUANTILES``, the levels agreed with NGED, in the columns
    ``power_fcst_p1`` … ``power_fcst_p99`` (``POWER_FCST_QUANTILE_COLUMNS``). The quantiles never
    decrease from the lowest level to the highest, and each is finite. A deterministic forecast
    carries the same value in all 13 columns.

    Internal vs delivered schema (Milestone 1 report Table 1, p.28): three columns are
    INTERNAL-ONLY — ``experiment_name``, ``fold_id``, and ``ml_flow_experiment_id``. They exist
    on this schema and on the internal ``power_forecasts`` Delta table, to support
    cross-validation and the leaderboard. They are NOT part of the ``power_forecast`` table
    delivered to NGED.

    PLANNED: We intend to change the quantile columns to normalised values in the range [-1, +1],
    which NGED multiplies by a capacity to recover MW/MVA. That change follows the
    delivery-contract design agreed with NGED in the Milestone 1 report. The switch is planned for
    v0.5. The switch will use the static P99 `effective_capacity` estimate that already exists —
    the same scalar the `metrics` pipeline already divides by for normalised mean absolute error
    (NMAE). The switch therefore no longer waits for a time-varying capacity estimate.
    """

    valid_time: datetime = pt.Field(
        dtype=UTC_DATETIME_DTYPE,
        constraints=pl.col("valid_time") > pl.col("power_fcst_init_time"),
        description=(
            "The target time this forecast is valid for. Constrained to be strictly after"
            " power_fcst_init_time: a row targeting a valid time at or before its own"
            " initialisation is an undeliverable hindcast row — at power_fcst_init_time that"
            " valid time is already observed. The live service only forecasts strictly future"
            " valid times and bulk-mode feature engineering drops hindcast rows at source, so"
            " a constraint violation here indicates a pipeline regression."
        ),
    )

    time_series_id: int = _get_time_series_id_dtype()

    ml_flow_experiment_id: int | None = pt.Field(
        dtype=pl.Int32,
        allow_missing=True,
        description=(
            "MLflow experiment ID; links to the MLflow experiment that produced this forecast."
        ),
    )

    nwp_init_time: datetime | None = pt.Field(
        dtype=UTC_DATETIME_DTYPE,
        allow_missing=True,
        description=(
            "The datetime that the underlying weather forecast was initialised. "
            "Null for models that do not use NWP (e.g. persistence baselines), "
            "or for a forecast made with no usable NWP run."
        ),
    )

    power_fcst_model_name: str = pt.Field(
        dtype=pl.String,  # String, not Categorical — see experiment_name below.
        description=(
            "Identifier for our ML-based power forecasting model. Model-family identity set by the "
            "BaseForecaster subclass (MODEL_NAME)."
        ),
    )

    # String (not Categorical): experiment_name/fold_id are the Delta partition columns, and
    # delta-rs stores dictionary-encoded columns as String anyway. String keeps those two columns
    # cast-free and lets predicate pushdown work. See the "Delta Lake dictionary-encoded columns"
    # section of the `polars-patito-gotchas` skill.
    experiment_name: str = pt.Field(
        dtype=pl.String,
        description=(
            "Per-run key identifying the CV run, or the study submission, that produced this"
            " forecast."
            " Distinct from `power_fcst_model_name`, which is the model-family identity"
            " (`MODEL_NAME`); do not overload that with CV run identity."
            " Forecasts are partitioned in Delta by (experiment_name, fold_id)."
            " INTERNAL-ONLY: projected out of the `power_forecast` table delivered to NGED."
        ),
    )

    power_fcst_model_version: int = pt.Field(
        dtype=pl.Int16,
        description=(
            "Production model release number. 0 for a CV run that is not a numbered release."
        ),
    )

    power_fcst_init_time: datetime = pt.Field(
        dtype=UTC_DATETIME_DTYPE,
        description=(
            "The datetime that the power forecast was initialised. This might be called `t0` in "
            "some other OCF projects."
        ),
    )

    power_fcst_p1: float = _power_fcst_quantile_field(0.01)
    power_fcst_p2: float = _power_fcst_quantile_field(0.02)
    power_fcst_p5: float = _power_fcst_quantile_field(0.05)
    power_fcst_p10: float = _power_fcst_quantile_field(0.10)
    power_fcst_p20: float = _power_fcst_quantile_field(0.20)
    power_fcst_p35: float = _power_fcst_quantile_field(0.35)
    power_fcst_p50: float = _power_fcst_quantile_field(0.50)
    power_fcst_p65: float = _power_fcst_quantile_field(0.65)
    power_fcst_p80: float = _power_fcst_quantile_field(0.80)
    power_fcst_p90: float = _power_fcst_quantile_field(0.90)
    power_fcst_p95: float = _power_fcst_quantile_field(0.95)
    power_fcst_p98: float = _power_fcst_quantile_field(0.98)
    power_fcst_p99: float = _power_fcst_quantile_field(0.99)

    fold_id: FoldId = pt.Field(
        dtype=pl.String,  # String, not Categorical — see experiment_name above.
        description=(
            "Identifies the source of this forecast row.  "
            "For cross-validation runs, the value is the fold's label from conf/cv/default.yaml "
            "(e.g. 'mid_2025_to_mid_2026').  "
            "'live' means a production forecast with no associated CV fold.  "
            "All forecasts — CV and live — live in the same Delta table; "
            "filter on this column to select the population you need."
        ),
    )

    PRIMARY_KEY: ClassVar[tuple[str, ...]] = (
        "time_series_id",
        "power_fcst_init_time",
        "valid_time",
    )
    """At most one forecast per series, per init time, per target time."""

    @classmethod
    def validate(  # ty: ignore[incompatible-method-override]
        cls,
        dataframe: pl.DataFrame,
        columns: Sequence[str] | None = None,
        allow_missing_columns: bool = False,
        allow_superfluous_columns: bool = False,
        drop_superfluous_columns: bool = False,
    ) -> pt.DataFrame[Self]:
        """Validate the given dataframe, ensuring the primary key is unique.

        A duplicated primary key means either a join fanned out on the way here or the same rows
        were written twice, and both corrupt the metrics computed from them. A fan-out among the
        point values that a forecaster reduces to quantiles never reaches this check, because the
        reduction collapses it, so ``ml_core.quantiles.to_stored_quantiles`` raises on it instead.
        It is our own bug rather than the outside world misbehaving, so this raises rather than
        degrading — see
        <https://openclimatefix.github.io/nged-substation-forecast/design-philosophy/inherent-stability/>.
        """
        validated_df = super().validate(
            dataframe=dataframe,
            columns=columns,
            allow_missing_columns=allow_missing_columns,
            allow_superfluous_columns=allow_superfluous_columns,
            drop_superfluous_columns=drop_superfluous_columns,
        )

        # `n_unique`, not `is_duplicated().any()`: the two expressions are equivalent here (every
        # primary-key column is non-nullable) but `is_duplicated` materialises a per-row mask,
        # costing ~5x the peak memory on a predict-sized frame.
        pk_cols = list(cls.PRIMARY_KEY)
        if validated_df.select(pk_cols).n_unique() != validated_df.height:
            raise ValueError(
                f"Duplicate entries found for primary key columns: {pk_cols}. "
                "Either an upstream join fanned out or these rows were written twice."
            )

        return validated_df


class EffectiveCapacity(pt.Model):
    """Effective capacity of each time series, at one or more half-hourly timesteps.

    Effective capacity is an estimate of the power a site actually reaches, derived from its own
    observed history. Effective capacity is not a nameplate, firm, or connection-agreement rating.

    Delivered to NGED as ``effective_capacity`` Delta table (Table 4 in the Milestone 1 report).
    This table is backward-looking only — it does not cover the forecast period.

    **v0.1 implementation:** one row per ``time_series_id``, ``time`` set to the end of the
    available observation history, ``effective_capacity_mw`` = P99 of ``abs(power)`` over the
    full observed history. The v0.1 estimate is a static scalar per series.

    **Planned upgrade (v0.7):** replace the P99 scalar with a time-varying capacity estimate,
    giving one row per ``(time_series_id, time)`` half-hourly timestep. The candidate estimation
    methods are described at
    <https://openclimatefix.github.io/nged-substation-forecast/techniques/convex-optimisation/>
    and
    <https://openclimatefix.github.io/nged-substation-forecast/techniques/differentiable-physics/>.
    This schema is unchanged. The ``effective_capacity`` asset body changes, and the ``metrics``
    pipeline swaps its ``time_series_id``-only normalised-mean-absolute-error-denominator join
    for a temporal as-of join, which matches each forecast row to the most recent capacity row at
    or before its timestamp. Do **not** pre-densify the v0.1 scalar into one row per half-hour —
    densifying a constant adds no information, and the as-of join handles sparse capacity rows
    naturally.
    """

    time_series_id: int = _get_time_series_id_dtype()

    time: datetime = pt.Field(
        dtype=UTC_DATETIME_DTYPE,
        description=(
            "The half-hourly timestep this capacity estimate applies to. "
            "In v0.1, this is the end of the available observation history for that series."
        ),
    )

    effective_capacity_mw: float = pt.Field(
        dtype=pl.Float32,
        gt=0,
        description=(
            "OCF's estimate of the effective capacity of this asset at this timestep. "
            "Despite the column name, the value carries the series' own unit from "
            "`TimeSeriesMetadata.units`, so a series metered in MVA has its effective capacity "
            "in MVA. "
            "For generators: absorbs any persistent loss of capability, such as photovoltaic "
            "(PV) panel degradation or a partial inverter trip. The estimate ignores Active "
            "Network Management (ANM) curtailment — a wind farm ANM-capped at 5 MW with 10 MW "
            "physical capability has effective_capacity_mw = 10. "
            "For substations: the 99th percentile of observed absolute power flow, under normal "
            "running arrangement only. In v0.1 that percentile is taken over the full observed "
            "history, giving one static scalar per series. 'Switched' power (Table 5) should be "
            "added or subtracted when a switching event is in effect."
        ),
    )
