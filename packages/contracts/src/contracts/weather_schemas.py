"""Contracts for numerical weather prediction (NWP) data.

The `Nwp` frame as stored and read, plus the run-completeness and data-quality reports that
assess an ingested run of the European Centre for Medium-Range Weather Forecasts' ensemble
forecast (ECMWF ENS).

Three words recur throughout this module and are defined nowhere else. A *run* is one execution
of the weather model, and every row of one run shares an `init_time`. A *slice* is one
(`ensemble_member`, `valid_time`) combination within a run, holding one value per H3 cell.

*De-accumulation* is the third word. ECMWF publishes precipitation and radiation as running
totals accumulated since the start of the run, and Dynamical.org, who we download ECMWF ENS from,
de-accumulates those fields into rates before we receive them. `Nwp.deaccumulated_var_names`
names the three fields de-accumulation applies to, and records that all three are legitimately
null at lead-0.

The rest of the vocabulary is defined where it is declared: the ensemble and its size on
`ECMWF_ENS_ENSEMBLE_MEMBERS`, the forecast steps and lead-0 on `ECMWF_ENS_LEAD_TIME_HOURS`, and
`init_time` and `valid_time` on the `Nwp` fields of those names.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum, auto
from pathlib import Path
from typing import ClassVar, Final, Literal, Self

import patito as pt
import polars as pl

from contracts.settings import get_settings
from contracts.typing_utils import typeddict_to_dict
from contracts.uri import ObjectStoreOptions

from .common import UTC_DATETIME_DTYPE, _get_time_series_id_dtype, check_datetime_bounds

WeatherFeature = Literal[
    "temperature_2m",
    "dew_point_temperature_2m",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_speed_100m",
    "wind_direction_100m",
    "pressure_surface",
    "pressure_reduced_to_mean_sea_level",
    "geopotential_height_500hpa",
    "downward_long_wave_radiation_flux_surface",
    "downward_short_wave_radiation_flux_surface",
    "precipitation_surface",
    "categorical_precipitation_type_surface",
    "total_cloud_cover_atmosphere",
]


class NwpModelId(StrEnum):
    """The NWP models we ingest, used as the `nwp_model_id` column's vocabulary."""

    ECMWF_ENS_0_25_degree = auto()


@dataclass(frozen=True)
class NwpEmptyWindow:
    """The `init_time` range in which the upstream archive holds no values for one variable.

    Dynamical.org, who we download ECMWF ENS from, fills the variable with NaN for every run
    initialised in the half-open range `[first_empty_init_time, first_populated_init_time)`.
    `Nwp.validate` requires the variable to be all null inside the range, and never wholly null in
    a run outside it.
    """

    first_empty_init_time: datetime
    """The earliest `init_time` whose run is NaN-filled upstream."""

    first_populated_init_time: datetime
    """The earliest `init_time` after the range whose run is populated upstream again."""

    never_null_once_populated: bool
    """Whether `Nwp.validate` rejects a null in any run from `first_populated_init_time` onwards,
    where `False` rejects only a run that is wholly null."""

    @property
    def last_empty_day(self) -> str:
        """The last NaN-filled day, as `YYYY-MM-DD`, for error messages and documentation."""
        return (self.first_populated_init_time - timedelta(days=1)).date().isoformat()


NWP_VARIABLE_EMPTY_WINDOWS: Final[dict[str, NwpEmptyWindow]] = {
    "categorical_precipitation_type_surface": NwpEmptyWindow(
        first_empty_init_time=datetime(2024, 4, 1, tzinfo=UTC),
        first_populated_init_time=datetime(2024, 11, 13, tzinfo=UTC),
        never_null_once_populated=True,
    ),
    "total_cloud_cover_atmosphere": NwpEmptyWindow(
        first_empty_init_time=datetime(2024, 4, 1, tzinfo=UTC),
        first_populated_init_time=datetime(2025, 11, 21, tzinfo=UTC),
        never_null_once_populated=False,
    ),
}
"""The `init_time` range in which each variable is NaN-filled upstream, keyed by `Nwp` field name.

Dynamical.org's catalogue page states both ranges: the dataset "is filled with NaNs" for
`categorical_precipitation_type_surface` from 2024-04-01 through 2024-11-12, and for
`total_cloud_cover_atmosphere` from 2024-04-01 through 2025-11-20. Runs before 2024-04-01 come from
ECMWF's MARS archive and carry both variables. Runs from 2024-04-01 come from ECMWF's open data,
which lacked each variable until the end of its range. The code reads the dates only from this
dictionary. `Nwp.validate`, the `dynamical_data` upstream-null checks, and the test fixtures all
read them from here. """


def variables_known_empty_at(init_time: datetime) -> frozenset[str]:
    """The `Nwp` variables whose run initialised at `init_time` is NaN-filled upstream.

    Args:
        init_time: The run's initialisation time, timezone aware.

    Returns:
        The names of the variables in `NWP_VARIABLE_EMPTY_WINDOWS` whose range contains
        `init_time`.
    """
    return frozenset(
        variable
        for variable, window in NWP_VARIABLE_EMPTY_WINDOWS.items()
        if window.first_empty_init_time <= init_time < window.first_populated_init_time
    )


ECMWF_ENS_ENSEMBLE_MEMBERS: Final[frozenset[int]] = frozenset(range(51))
"""The ensemble members every run of the ECMWF Integrated Forecasting System (IFS) ensemble carries:
the control member plus 50 perturbed members, indexed 0-50 by Dynamical.org (matching
`Nwp.ensemble_member`, which is 0-based).

The count is a fixed property of the ECMWF IFS ENS configuration, corroborated by our own data: the
2026-07-14 incident described in
<https://openclimatefix.github.io/nged-substation-forecast/architecture/ecmwf-ens-known-issues/>
lost a forecast step for "50 of 51 ensemble members". The per-partition row arithmetic in
<https://openclimatefix.github.io/nged-substation-forecast/architecture/performance/> is
1671 H3 cells x 51 ensemble members x 85 native steps.
"""

ECMWF_ENS_LEAD_TIME_HOURS: Final[tuple[int, ...]] = tuple(range(0, 145, 3)) + tuple(
    range(150, 361, 6)
)
"""The 85 native forecast steps of the ECMWF IFS ENS 15-day 0.25-degree dataset, in hours after
`init_time`: 3-hourly out to 144 h (49 steps, lead-0 inclusive), then 6-hourly out to 360 h
(36 steps) — i.e. `init_time` to `init_time + 15 days` inclusive.

Lead-0 is included: it is a real step, distinguished only by the de-accumulated variables being
legitimately null there (see `Nwp.deaccumulated_var_names`).
"""

ECMWF_ENS_H3_RESOLUTION: Final[int] = 5
"""The H3 spatial resolution the `ecmwf_ens` ingest pipeline grids ECMWF ENS data to, and the
resolution `power_time_series_and_metadata` computes for every time series so the two line up on
one grid. Every NWP model shares this one resolution today; per-model resolution (so a future NWP
source can use a different resolution) is tracked in
<https://github.com/openclimatefix/nged-substation-forecast/issues/114>.
"""


class NwpVariableWhollyMissing(ValueError):
    """A de-accumulated NWP variable is null in *every* slice beyond lead-0 of a run.

    The field is wholesale absent rather than locally corrupt, so `Nwp.validate` rejects it. An
    all-null weather column would otherwise train and serve as a silently-degraded input for the
    full 15-day horizon. Falling back on the previous run is the better of the two.

    A distinct exception type rather than a bare `ValueError` because the `ecmwf_ens` asset
    retries it. An upstream publication still in progress can present this way: a variable's
    chunks read as fill-value null until the worker writing them commits. Waiting is therefore a
    better first response than failing the partition.

    This exception covers only the de-accumulated variables: an incomplete publication reaches this
    check only when the variables still unwritten are the de-accumulated ones. The nine
    instantaneous variables are non-nullable, so base Patito validation rejects a frame in which one
    of those variables is null. A slice of an instantaneous variable still empty at every grid point
    never reaches base validation, because
    `dynamical_data.ecmwf_ens.download.raise_if_instantaneous_slices_empty` finds the slice on the
    raw grid first and the `ecmwf_ens` asset retries the run. An all-null
    `categorical_precipitation_type_surface` or `total_cloud_cover_atmosphere` passes base
    validation, because both columns are nullable. `_check_variables_with_empty_windows` rejects
    the wholly-null column instead, except for an `init_time` inside the variable's entry in
    `NWP_VARIABLE_EMPTY_WINDOWS`, where upstream legitimately holds no values. See
    <https://openclimatefix.github.io/nged-substation-forecast/architecture/ecmwf-ens-known-issues/>.
    """


class Nwp(pt.Model):
    """Weather data schema for NWP forecasts.

    Gridded ECMWF ENS ensemble weather, one row per (nwp_model_id, init_time, valid_time,
    ensemble_member, h3_index).

    Stored on disk as plain Float32, rounded to a significand-bit budget by
    `delta_store.nwp.write_nwp`. Rounding the significand throws away the low-order bits of each
    value's mantissa, so what survives is a fixed number of significant figures rather than a
    fixed number of decimal places. See the `delta_store.nwp` module docstring for the physical
    format, and
    <https://openclimatefix.github.io/nged-substation-forecast/architecture/performance/> for the
    measured table size and row counts.

    `validate` is the fatal ingest gate. Two further checks are non-fatal. `assess_nwp_quality`
    reports the tolerated nulls in the de-accumulated variables, which are the known upstream
    ECMWF ENS corruption. `assess_nwp_run_completeness` reports a run that is missing whole
    members, steps, or cells. Neither fails the run, because each is the upstream provider
    misbehaving rather than a contract violation. Which patterns are fatal versus tolerated, and
    why, is documented at
    <https://openclimatefix.github.io/nged-substation-forecast/architecture/ecmwf-ens-known-issues/>.
    """

    # This column is `dtype=pl.String`, not `Enum`, because Delta cannot store an `Enum`. Under
    # `Enum`, an out-of-vocabulary value was physically inexpressible. A plain `str` column
    # enforces nothing at construction time: it can hold any string, with no error. The
    # `constraints=` check below is now the *only* defence, and it fires at `Nwp.validate()`, not
    # at construction: a frame built and never validated can carry an unrecognised `nwp_model_id`
    # all the way through. Every current caller validates, so the hole is latent rather than live
    # today.
    nwp_model_id: str = pt.Field(
        dtype=pl.String,
        constraints=pl.col("nwp_model_id").is_in([model.name for model in NwpModelId]),
        description="Which NWP model produced this row (e.g. 'ECMWF_ENS_0_25_degree').",
    )

    init_time: datetime = pt.Field(
        dtype=UTC_DATETIME_DTYPE,
        description="When the NWP model run was initialised.",
    )

    valid_time: datetime = pt.Field(
        dtype=UTC_DATETIME_DTYPE,
        description=(
            "The time for which this NWP value is valid. Most variables (temperature, wind, "
            "pressure, geopotential) are instantaneous — they describe conditions at this moment. "
            "Precipitation and radiation (downward_long_wave_radiation_flux_surface, "
            "downward_short_wave_radiation_flux_surface, precipitation_surface) are period-ending "
            "rates: each value represents the average rate over the period that ends at valid_time "
            "(i.e. the preceding forecast step interval). Dynamical.org de-accumulates these from "
            "ECMWF's raw cumulative fields before we receive them. Resampling must honour that "
            "distinction — the step interval is 3 h out to lead 144 h and 6 h beyond it, so "
            "treating a period-ending value as instantaneous shifts it by up to 3 h. Conventions "
            "for every variable, and how much error the shift introduces: "
            "<https://openclimatefix.github.io/nged-substation-forecast/architecture/nwp-variable-conventions/>"
        ),
    )

    ensemble_member: int = pt.Field(
        dtype=pl.Int8,
        description="Ensemble member index (0-based).",
    )

    # `Int64`, not `UInt64`, because Delta has no unsigned integer types: the column is stored as
    # `int64` whatever we declare. Declaring `UInt64` only added a cast in `scan_delta`, and that
    # cast stopped Polars pushing `h3_index` filters into the Parquet scan.
    #
    # Signed is safe for the whole H3 index space, not just the values we happen to store. An H3
    # index is a 64-bit integer that packs an index mode, a resolution, and a cell address into
    # fixed ranges of bits. H3 reserves bit 63 of that 64-bit index as always zero. Bit 63 is not
    # a value bit in any index mode (cell, directed edge, vertex) at any resolution. Every H3
    # index is therefore below 2**63, which is exactly the range a signed `Int64` covers. A cell
    # index sets mode bits 59-62 to 1 and so tops out around 2**60, well inside that. Sampling
    # every resolution 0-15 agrees: the largest index seen is ~6.5e17 against `Int64`'s ~9.2e18
    # ceiling, and bit 63 is never set.
    #
    # The guarantee does not depend on the resolution. So this column cannot overflow if
    # `ECMWF_ENS_H3_RESOLUTION` is raised or lowered, nor if a future NWP model is given its own
    # resolution (issue 114). Resolution lives in bits 52-55 and leaves bit 63 alone.
    h3_index: int = pt.Field(
        dtype=pl.Int64,
        description=(
            "H3 cell index, at `ECMWF_ENS_H3_RESOLUTION` (every NWP model shares it today)."
        ),
    )

    temperature_2m: float = pt.Field(
        dtype=pl.Float32,
        description="Air temperature at 2 m above ground. Unit: degrees C.",
        ge=-100,
        le=100,
    )

    dew_point_temperature_2m: float = pt.Field(
        dtype=pl.Float32,
        description="Dew-point temperature at 2 m. Unit: degrees C.",
        ge=-100,
        le=100,
    )

    # The ±200 m/s component bounds are corrupt-feed guards, not meteorological limits.
    # Independent bounds permit a vector magnitude above 200 m/s; there is no magnitude constraint.
    # The highest non-tornadic surface wind gust ever recorded is 113.2 m/s. That gust was
    # measured on Barrow Island during Tropical Cyclone Olivia on 10 April 1996. The World
    # Meteorological Organisation (WMO) ratified the record in its World Weather and Climate
    # Extremes Archive: <https://wmo.int/asu-map?map=Wind_028>. That record is a 3-second gust at a
    # single anemometer.
    # u is eastward and v is northward, and their signs must survive storage and interpolation.
    wind_u_10m: float = pt.Field(
        dtype=pl.Float32,
        description=(
            "Area-weighted eastward wind at 10 m. Unit: metres per second."
            " Signed components are interpolated before deriving speed and bearing. See"
            " <https://openclimatefix.github.io/nged-substation-forecast/architecture/nwp-variable-conventions/>"
        ),
        ge=-200,
        le=200,
    )

    wind_v_10m: float = pt.Field(
        dtype=pl.Float32,
        description=(
            "Area-weighted northward wind at 10 m. Unit: metres per second."
            " Signed components are interpolated before deriving speed and bearing. See"
            " <https://openclimatefix.github.io/nged-substation-forecast/architecture/nwp-variable-conventions/>"
        ),
        ge=-200,
        le=200,
    )

    wind_u_100m: float = pt.Field(
        dtype=pl.Float32,
        description=(
            "Area-weighted eastward wind at 100 m. Unit: metres per second."
            " Signed components are interpolated before deriving speed and bearing. See"
            " <https://openclimatefix.github.io/nged-substation-forecast/architecture/nwp-variable-conventions/>"
        ),
        ge=-200,
        le=200,
    )

    wind_v_100m: float = pt.Field(
        dtype=pl.Float32,
        description=(
            "Area-weighted northward wind at 100 m. Unit: metres per second."
            " Signed components are interpolated before deriving speed and bearing. See"
            " <https://openclimatefix.github.io/nged-substation-forecast/architecture/nwp-variable-conventions/>"
        ),
        ge=-200,
        le=200,
    )

    pressure_surface: float = pt.Field(
        dtype=pl.Float32,
        description="Surface pressure. Unit: Pa.",
        ge=0,
        le=200_000,  # Max in 2 years of ECMWF ENS = 105_760 Pa
    )

    pressure_reduced_to_mean_sea_level: float = pt.Field(
        dtype=pl.Float32,
        description="Mean sea-level pressure. Unit: Pa.",
        ge=0,
        le=200_000,  # Max in 2 years of ECMWF ENS = 105_727 Pa
    )

    geopotential_height_500hpa: float = pt.Field(
        dtype=pl.Float32,
        description="Geopotential height of the 500 hPa pressure surface. Unit: m.",
        ge=0,
        le=10_000,  # Max in 2 years of ECMWF ENS = 6_030 m
    )

    # Precipitation and radiation variables are null for the first forecast step (lead time 0) in
    # ECMWF ENS. These variables accumulate over forecast steps in ECMWF's raw forecasts. We get
    # ECMWF ENS from Dynamical.org, and Dynamical.org de-accumulates these values before we
    # receive them. So the values stored in these three columns are true _rates_.
    downward_long_wave_radiation_flux_surface: float | None = pt.Field(
        dtype=pl.Float32,
        description=(
            "Downward long-wave radiation flux at surface. Note that this variable is all-null for "
            "lead time 0. Unit: W m-2."
        ),
        ge=0,
        le=1500,  # Max in 2 years of ECMWF ENS = 445 W m-2
    )

    downward_short_wave_radiation_flux_surface: float | None = pt.Field(
        dtype=pl.Float32,
        description=(
            "Downward short-wave (solar) radiation flux at surface. Note that this variable is"
            " all-null for lead time 0. Unit: W m-2."
        ),
        ge=0,
        le=1500,  # Max in 2 years of ECMWF ENS = 892 W m-2
    )

    precipitation_surface: float | None = pt.Field(
        dtype=pl.Float32,
        description=(
            "Total precipitation rate at surface, de-accumulated by Dynamical. Note that this "
            "variable is all-null for lead time 0. Unit: kg m-2 s-1."
        ),
        ge=0,
        le=0.01,  # Max in 2 years of ECMWF ENS = 0.006 kg m-2 s-1
    )

    categorical_precipitation_type_surface: int | None = pt.Field(
        dtype=pl.Int16,
        ge=0,
        le=255,
        description=(
            "This field is populated for init_times before 2024-04-01 (from ECMWF's MARS archive),"
            " always null for init_times from 2024-04-01 to 2024-11-12 inclusive, and populated"
            " from the 2024-11-13 00Z run onwards. The window of nulls is the one the upstream"
            " catalogue documents, and `NWP_VARIABLE_EMPTY_WINDOWS` records it."
            " ECMWF's NaNs are converted to nulls at the ingest boundary, so the check tests for"
            " null rather than for NaN, and an Int16 column could not carry a NaN in any case."
            " Derived from ECMWF's `ptype` field. See https://codes.ecmwf.int/grib/param-db/260015"
            " 0=No precipitation; 1=Rain; 2=Thunderstorm; 3=Freezing rain; 4=Mixed/ice;"
            " 5=Snow; 6=Wet snow; 7=Mixture of rain and snow; 8=Ice pellets; 9=Graupel;"
            " 10=Hail; 11=Drizzle; 12=Freezing drizzle; 13=Hail (less than 5 mm);"
            " 14=Hail (greater than or equal to 5 mm);"
            " 15-191=Reserved; 192-254=Reserved for local use; 255=Missing"
        ),
    )

    total_cloud_cover_atmosphere: float | None = pt.Field(
        dtype=pl.Float32,
        description=(
            "Total cloud cover over the whole atmospheric column, as the fraction of the sky"
            " covered by cloud, from 0 for clear sky to 100 for overcast. Instantaneous. Unit:"
            " percent. This field is populated for init_times before 2024-04-01, always null for"
            " init_times from 2024-04-01 to 2025-11-20 inclusive, and populated from the 2025-11-21"
            " 00Z run onwards. Dynamical.org fills the field with NaN from 2024-04-01 to"
            " 2025-11-20, and `NWP_VARIABLE_EMPTY_WINDOWS` records that window."
        ),
        ge=0,
        le=100,
    )

    # ClassVars: excluded from Patito/Pydantic model fields so they're not treated as data columns.
    categorical_var_names: ClassVar[frozenset[str]] = frozenset(
        {"categorical_precipitation_type_surface"}
    )

    radiation_var_names: ClassVar[frozenset[str]] = frozenset(
        {
            "downward_short_wave_radiation_flux_surface",
            "downward_long_wave_radiation_flux_surface",
        }
    )
    """Radiation flux fields, also included in `continuous_var_names` for rounding and plotting."""

    deaccumulated_var_names: ClassVar[frozenset[str]] = frozenset(
        {
            "precipitation_surface",
            "downward_short_wave_radiation_flux_surface",
            "downward_long_wave_radiation_flux_surface",
        }
    )
    """The variables Dynamical.org de-accumulates from ECMWF's cumulative source fields to rates.

    All three are legitimately null at lead-0, and they share a de-accumulation step whose known
    upstream corruption leaves further nulls beyond it. Those are tolerated at ingest and reported
    by `assess_nwp_quality`; only a variable null in *every* slice beyond lead-0 is fatal.
    Which corruption patterns arrive, what the H3 aggregation absorbs before they reach a validated
    frame, and why the survivors are tolerated:
    <https://openclimatefix.github.io/nged-substation-forecast/architecture/ecmwf-ens-known-issues/#nulls-in-the-de-accumulated-variables-tolerated>.
    """

    columns_absent_from_older_partitions: ClassVar[frozenset[str]] = frozenset(
        {"total_cloud_cover_atmosphere"}
    )
    """Nullable columns that partitions written before the column existed do not carry.

    The stored `nwp` Delta table keeps those partitions as they were. `delta_store.nwp.write_nwp`
    accepts a table that lacks any of these columns and adds the column on the first write that
    carries it, and `Nwp.scan_delta` reads the column as null where the table lacks it.
    """

    # Columns that aren't NWP variables:
    _non_var_column_names: ClassVar[frozenset[str]] = frozenset(
        {"nwp_model_id", "init_time", "valid_time", "ensemble_member", "h3_index"}
    )

    @classmethod
    def all_weather_var_names(cls) -> frozenset[str]:
        """All meteorological variable field names (continuous + categorical)."""
        return frozenset(cls.model_fields) - cls._non_var_column_names

    @classmethod
    def continuous_var_names(cls) -> frozenset[str]:
        """Numeric meteorological field names, including period-ending radiation and rates."""
        return cls.all_weather_var_names() - cls.categorical_var_names

    @classmethod
    def validate(
        cls,
        dataframe: pl.DataFrame,
        columns: Sequence[str] | None = None,
        allow_missing_columns: bool = False,
        allow_superfluous_columns: bool = False,
        drop_superfluous_columns: bool = False,
    ) -> pt.DataFrame[Self]:  # ty:ignore[incompatible-method-override]
        """Validate the frame.

        Bounds `init_time`/`valid_time` to the plausible datetime range. Rejects a de-accumulated
        variable that is wholly missing, tolerating every smaller null pattern. Enforces
        uniqueness. Enforces the empty-window rule for `categorical_precipitation_type_surface`
        and `total_cloud_cover_atmosphere`, which `NWP_VARIABLE_EMPTY_WINDOWS` describes.
        """
        validated_df = super().validate(
            dataframe=dataframe,
            columns=columns,
            allow_missing_columns=allow_missing_columns,
            allow_superfluous_columns=allow_superfluous_columns,
            drop_superfluous_columns=drop_superfluous_columns,
        )

        # Patito ignores `ge`/`le` on datetime fields, so the range check lives here.
        check_datetime_bounds(validated_df, "init_time", "valid_time")
        cls._check_no_wholly_missing_deaccumulated_variable(validated_df)
        cls._check_unique(validated_df)
        cls._check_variables_with_empty_windows(validated_df)
        return validated_df

    @classmethod
    def _check_no_wholly_missing_deaccumulated_variable(cls, dataframe: pt.DataFrame[Self]) -> None:
        """Reject a de-accumulated variable that carries no weather at all.

        That is, one that is null in *every* (ensemble_member, valid_time) slice beyond lead-0 of
        a run.

        Every smaller null pattern is *tolerated* and reported by `assess_nwp_quality` instead,
        so the check is a cliff rather than a slope: a run one slice short of empty lands with a
        warning. There is no tunable fraction — the test is that *nothing* survives.

        Why an absent column is worth discarding a run over:
        <https://openclimatefix.github.io/nged-substation-forecast/architecture/ecmwf-ens-known-issues/#a-wholly-missing-variable-and-instantaneous-nulls-fatal>.
        Why every smaller pattern is not — the slice arithmetic, and the interpolation argument that
        makes a tolerated slice survivable:
        <https://openclimatefix.github.io/nged-substation-forecast/architecture/ecmwf-ens-known-issues/#nulls-in-the-de-accumulated-variables-tolerated>.

        Two assumptions a caller must not make:

        - The judgement is made per `init_time`. A run whose column is empty is therefore caught
          even inside a frame holding other, healthy runs. The same per-`init_time` judgement has
          an unwanted consequence: this check does raise when a frame is filtered down to nothing
          *but* a wholly-null slice, which is indistinguishable from an empty column. That is
          true even though that same slice was deliberately landed — written into the stored
          table — when the whole run was validated. That raise is latent rather than live today.
          The production caller, `dynamical_data.ecmwf_ens.convert_to_polars`, validates one
          whole run. Reads go through `scan_delta`/`set_model`, which do not validate.
        - Raising is not the end of the partition. `NwpVariableWhollyMissing` is a distinct type
          because the `ecmwf_ens` asset retries it rather than failing outright.
        """
        slices_per_run = (
            dataframe.filter(pl.col("valid_time") > pl.col("init_time"))
            .group_by("init_time")
            .agg(n_slices=pl.struct("ensemble_member", "valid_time").n_unique())
        )
        wholly_missing = (
            _deaccumulated_null_breakdown(dataframe)
            .filter(pl.col("n_null") == pl.col("n_total"))
            .group_by("variable", "init_time")
            .agg(n_whole_null_slices=pl.len())
            # Per `init_time`: comparing a variable's wholly-null slice count against the frame's
            # *total* would let a wholly-missing run hide behind a healthy one in the same frame.
            .join(slices_per_run, on="init_time", how="inner")
            .filter(pl.col("n_whole_null_slices") == pl.col("n_slices"))
        )
        if wholly_missing.height:
            offenders = sorted(
                (row["variable"], str(row["init_time"]), row["n_slices"])
                for row in wholly_missing.iter_rows(named=True)
            )
            raise NwpVariableWhollyMissing(
                "De-accumulated NWP variable(s) null in every (ensemble_member, valid_time) slice "
                "beyond lead-0 of their run — the field is wholesale absent, not the "
                f"locally-corrupt scatter we tolerate. Offending (variable, init_time, n_slices): "
                f"{offenders}"
            )

    @classmethod
    def _check_unique(cls, dataframe: pt.DataFrame[Self]) -> None:
        if (
            dataframe.select(
                ["nwp_model_id", "init_time", "valid_time", "ensemble_member", "h3_index"]
            )
            .is_duplicated()
            .any()
        ):
            raise ValueError(
                "Duplicate entries found for "
                "(nwp_model_id, init_time, valid_time, ensemble_member, h3_index)."
            )

    @classmethod
    def _check_variables_with_empty_windows(cls, dataframe: pt.DataFrame[Self]) -> None:
        """Check each variable in `NWP_VARIABLE_EMPTY_WINDOWS` against its window.

        Inside the window, upstream holds no values, so the variable must be all null. Outside
        the window, a run in which the variable is wholly null is rejected, because the upstream
        archive holds values there. A variable whose window sets `never_null_once_populated`
        also rejects any null from the end of its window onwards.

        Direct inspection of the source data confirmed the dates for
        `categorical_precipitation_type_surface` (ECMWF's `ptype`). The 2024-11-13 00Z run is
        the first run after 2024-04-01 with `ptype` populated, 0% null across all lead times, and
        the 2024-11-12 run is 100% null. The runs before 2024-04-01 come from ECMWF's MARS archive,
        which carries `ptype`.

        Only a wholly-null run is rejected before the window, rather than any null, because the
        MARS-era values have not been inspected cell by cell.
        """
        for variable, window in NWP_VARIABLE_EMPTY_WINDOWS.items():
            in_window = (pl.col("init_time") >= window.first_empty_init_time) & (
                pl.col("init_time") < window.first_populated_init_time
            )
            if not dataframe.filter(in_window)[variable].is_null().all():
                raise ValueError(
                    f"{variable} must be all null for init_time from "
                    f"{window.first_empty_init_time.date()} to {window.last_empty_day}"
                )

            wholly_null_runs = (
                dataframe.filter(~in_window)
                .group_by("init_time")
                .agg(is_wholly_null=pl.col(variable).is_null().all())
                .filter("is_wholly_null")
                .get_column("init_time")
                .sort()
                .to_list()
            )
            if wholly_null_runs:
                raise ValueError(
                    f"{variable} must not be wholly null for init_time outside "
                    f"{window.first_empty_init_time.date()} to {window.last_empty_day}. "
                    f"Wholly null runs: {[str(init_time) for init_time in wholly_null_runs]}"
                )

            if window.never_null_once_populated:
                after = dataframe.filter(pl.col("init_time") >= window.first_populated_init_time)
                if after[variable].is_null().any():
                    raise ValueError(
                        f"{variable} must not be null for init_time after {window.last_empty_day}"
                    )

    @classmethod
    def scan_delta(
        cls,
        path: str | Path | None = None,
        storage_options: ObjectStoreOptions | None = None,
    ) -> pt.LazyFrame[Self]:
        """Lazily scan the NWP Delta table, typed and cast to this contract's dtypes.

        The table stores physical-unit `Float32` directly (see `delta_store.nwp.write_nwp`),
        so no rescale step is needed.

        Args:
            path: Path or URI of the ``nwp`` Delta table; defaults to
                ``get_settings().nwp_data_path`` (resolved lazily so importing this module needs
                no ``.env``).
            storage_options: delta-rs object-store options (credentials/endpoint) for a remote
                ``path``; defaults to ``get_settings().storage_options`` (empty for a local
                ``path``).

        Returns:
            A lazy frame over the ``nwp`` Delta table, set to the ``Nwp`` model and cast to its
            declared dtypes — one row per (NWP model, init time, ensemble member, valid time,
            H3 cell), with the weather variables already in physical units. A column in
            `Nwp.columns_absent_from_older_partitions` that the table does not have yet is null in
            every row.
        """
        settings = get_settings()
        if path is None:
            path = settings.nwp_data_path
        if storage_options is None:
            storage_options = settings.storage_options
        scan = pl.scan_delta(path, storage_options=typeddict_to_dict(storage_options))
        stored_columns = scan.collect_schema().names()
        # Where a column is in the table's schema but missing from an older partition's files,
        # delta-rs and Polars already read it as null. Only a table with no partition that carries
        # the column lacks it from the schema altogether.
        scan = scan.with_columns(
            pl.lit(None, dtype=cls.dtypes[column]).alias(column)
            for column in sorted(cls.columns_absent_from_older_partitions - set(stored_columns))
        )
        return pt.LazyFrame.from_existing(scan).set_model(cls).cast()


class NwpSite(pt.Model):
    """One row per site whose weather a forecaster reads from the `nwp` table.

    The caller chooses each site's H3 cell, so the cell need not be the one containing the site: a
    Primary substation takes the cell that contains it, while a solar farm may take the cell whose
    centre is nearest it. The site's own location, as NGED records it, is in `TimeSeriesMetadata`,
    whose Float32 latitude and longitude a caller casts to Float64 for this contract.
    """

    time_series_id: int = _get_time_series_id_dtype(unique=True)

    h3_index: int = pt.Field(
        dtype=pl.Int64,
        description=(
            "The H3 cell whose `Nwp` rows give the site its weather, at"
            " `ECMWF_ENS_H3_RESOLUTION`, with `Nwp.h3_index`'s dtype so the two join directly."
        ),
    )

    latitude: float = pt.Field(
        dtype=pl.Float64,
        ge=-90,
        le=90,
        description="Latitude of the site in decimal degrees, for the sun's position.",
    )

    longitude: float = pt.Field(
        dtype=pl.Float64,
        ge=-180,
        le=180,
        description="Longitude of the site in decimal degrees, for the sun's position.",
    )


def _deaccumulated_null_breakdown(dataframe: pl.DataFrame) -> pl.DataFrame:
    """Null- and total-cell counts per (variable, init_time, ensemble_member, valid_time).

    Covers every slice beyond lead-0.

    Returns only slices that have at least one null. Both the fatal wholly-missing-variable check
    and the non-fatal `assess_nwp_quality` share this function. The two checks therefore agree on
    what a "null" is, and the fatal case is exactly the extreme of what the warning reports.
    ``init_time`` is in the group key, so the counts stay correct even on a multi-run frame. Each
    grid cell is one row, so ``n_total`` is the slice's cell count. In practice this function
    operates on a single NWP run. At V1 scale — the H3 grid covering the V1 trial area — one run
    holds 1671 H3 cells x 51 ensemble members x 85 native steps, about 7.24M rows, far below
    Polars' 2**32 row-count ceiling, so the counts are exact.
    """
    deaccumulated = sorted(Nwp.deaccumulated_var_names)
    beyond_lead0 = dataframe.filter(pl.col("valid_time") > pl.col("init_time"))
    return (
        beyond_lead0.unpivot(
            on=deaccumulated,
            index=["init_time", "ensemble_member", "valid_time"],
            variable_name="variable",
            value_name="value",
        )
        .group_by("variable", "init_time", "ensemble_member", "valid_time")
        .agg(n_null=pl.col("value").is_null().sum(), n_total=pl.len())
        .filter(pl.col("n_null") > 0)
    )


@dataclass(frozen=True)
class NwpQualityReport:
    """Non-fatal data-quality summary for one NWP run.

    Carries the *tolerated* nulls that the de-accumulated variables still hold after the H3
    spatial aggregation, beyond lead-0. ECMWF publishes on its own latitude/longitude grid, and
    several of those grid points fall inside each H3 cell, so a cell goes null only when every
    grid point contributing to it is null. Those tolerated nulls are usually whole
    (ensemble_member, valid_time) slices that arrived empty, plus the cells where upstream
    scatter — isolated missing grid points strewn across the raw grid — happened to take out
    every contributing grid point. The empty slices and the scattered cells are counted
    separately, because each warrants a different response. Neither fails the run. Only a
    variable that is null in *every* slice is fatal, and `Nwp.validate` rejects that variable
    before this report runs.

    Read this report as "how much did we lose", not as "how corrupt was the feed". The
    aggregation absorbs most per-pixel upstream corruption before it reaches a cell, so this
    report is a poor proxy for the upstream null rate.
    `dynamical_data.ecmwf_ens.upstream_nulls.UpstreamNullRate` measures the upstream null rate on
    the raw grid, where that rate lives. The ``ecmwf_ens`` asset publishes this report and the
    upstream null rate on one check, but the two are not comparable as rates.
    """

    affected: pl.DataFrame
    """One row per affected (variable, init_time, ensemble_member, valid_time) slice, with
    ``n_null`` and ``n_total`` cell counts. Empty when the run is clean."""

    @property
    def n_null_cells(self) -> int:
        """Total null cells across all affected slices."""
        return int(self.affected["n_null"].sum()) if self.affected.height else 0

    @property
    def n_affected_slices(self) -> int:
        """Number of (variable, member, valid_time) slices carrying at least one null."""
        return self.affected.height

    @property
    def n_whole_null_slices(self) -> int:
        """Affected slices that arrived *entirely* null.

        The field is missing altogether for that one (variable, member, valid_time) slice.

        Worth watching separately from the scattered case below: a rising count is the shape a
        partial upstream publication takes. The count is exact, because a wholly-null slice
        reaches the cells intact however the grid points are aggregated.
        """
        if not self.affected.height:
            return 0
        return int((self.affected["n_null"] == self.affected["n_total"]).sum())

    @property
    def n_scattered_slices(self) -> int:
        """Affected slices carrying only *some* null cells.

        Expect this count to be small. Scattered upstream corruption is mostly absorbed by the H3
        aggregation, so a slice reaches this count only where the scatter took out every grid
        point of some cell. The count is *not* a measure of the upstream per-pixel null rate.
        """
        return self.n_affected_slices - self.n_whole_null_slices

    @property
    def is_healthy(self) -> bool:
        """True when the run has no unexpected nulls."""
        return self.affected.height == 0

    @property
    def affected_variables(self) -> tuple[str, ...]:
        """The de-accumulated variables carrying unexpected nulls, sorted."""
        if not self.affected.height:
            return ()
        return tuple(sorted(self.affected["variable"].unique().to_list()))


def assess_nwp_quality(dataframe: pt.DataFrame[Nwp]) -> NwpQualityReport:
    """Summarise the tolerated-but-noteworthy nulls in a *validated* NWP run.

    Reports the nulls in the de-accumulated variables (precipitation/radiation) beyond lead-0
    that `Nwp.validate` deliberately tolerates: whole (ensemble_member, valid_time) slices that
    arrived empty, and the cells where the upstream per-pixel corruption survived the H3
    aggregation by taking out every grid point of a cell. Pure and Dagster-free (unit-testable in
    isolation); the ``ecmwf_ens`` asset wraps the result into a WARN ``AssetCheckResult``. See
    <https://openclimatefix.github.io/nged-substation-forecast/architecture/ecmwf-ens-known-issues/>.
    """
    return NwpQualityReport(affected=_deaccumulated_null_breakdown(dataframe))


@dataclass(frozen=True)
class NwpRunCompletenessReport:
    """Run-level shape summary for one ingested NWP run.

    Answers a single question: does the run carry every (member, step, cell) combination we
    expect?

    Deliberately a *report* rather than an exception. A short run is the upstream provider
    misbehaving, not a contract violation. The [never-raise-on-absent-input
    rule](https://openclimatefix.github.io/nged-substation-forecast/design-philosophy/inherent-stability/#the-rules)
    says we land what arrived and warn, rather than throwing away an otherwise-good run. The
    `ecmwf_ens` asset wraps this into a WARN, non-blocking `AssetCheckResult`, which warns an
    operator without stopping the pipeline. The asset also publishes the counts as materialisation
    metadata, the numbers Dagster records against each run of an asset.
    """

    init_times: tuple[datetime, ...]
    """Distinct `init_time` values in the frame. A whole run has exactly one."""

    n_rows: int
    """Rows in the frame."""

    expected_n_rows: int
    """`len(expected_ensemble_members) * len(expected_lead_time_hours) * expected_n_h3_cells` —
    the size of the complete grid."""

    n_ensemble_members: int
    """Distinct `ensemble_member` values observed."""

    n_valid_times: int
    """Distinct `valid_time` values observed."""

    n_h3_cells: int
    """Distinct `h3_index` values observed."""

    expected_n_h3_cells: int
    """Distinct `h3_index` values the H3 grid weights say this run should cover.

    The H3 grid weights are the `contracts.geo_schemas.H3GridWeights` table; every distinct
    `h3_index` in that table is a cell the run must cover."""

    valid_time_min: datetime | None
    """Earliest `valid_time`, or `None` for an empty frame."""

    valid_time_max: datetime | None
    """Latest `valid_time`, or `None` for an empty frame."""

    missing_ensemble_members: tuple[int, ...]
    """Expected members with no rows at all, sorted."""

    unexpected_ensemble_members: tuple[int, ...]
    """Observed members outside the expected set, sorted — the upstream ensemble changed shape."""

    missing_lead_time_hours: tuple[int, ...]
    """Expected forecast steps (hours after `init_time`) with no rows at all, sorted."""

    unexpected_valid_times: tuple[datetime, ...]
    """Observed `valid_time`s that are not on any expected forecast step, sorted."""

    @property
    def is_complete(self) -> bool:
        """True when the run carries the shape we expect.

        That is, when the frame is one run whose member set, forecast-step set, H3 cell *count*,
        and row count all match the expectation.

        Cells are compared by count, not by set: the report never receives the expected
        `h3_index` values, only how many there should be. Substituting one cell for another would
        therefore pass. The substitution is not a live gap, because the asset derives the
        expected count from the very H3 grid weights that
        `dynamical_data.ecmwf_ens.convert_to_polars`, the step that turns the downloaded weather
        into `Nwp` rows, joins against — see
        <https://openclimatefix.github.io/nged-substation-forecast/architecture/ecmwf-ens-known-issues/>.
        """
        return (
            len(self.init_times) == 1
            and not self.missing_ensemble_members
            and not self.unexpected_ensemble_members
            and not self.missing_lead_time_hours
            and not self.unexpected_valid_times
            and self.n_h3_cells == self.expected_n_h3_cells
            and self.n_rows == self.expected_n_rows
        )

    @property
    def h3_cell_shortfall(self) -> int:
        """Expected H3 cells minus observed.

        The difference is *net*, so it is negative if the run carries extra cells and zero if one
        cell was swapped for another.
        """
        return self.expected_n_h3_cells - self.n_h3_cells

    def describe(self) -> str:
        """One human-readable sentence naming every gap, for the asset check's description."""
        gaps = list(self._describe_gaps())
        if not gaps:
            return (
                f"Complete run: {self.n_ensemble_members} ensemble members x "
                f"{self.n_valid_times} forecast steps x {self.n_h3_cells} H3 cells "
                f"= {self.n_rows} rows."
            )
        return "Incomplete NWP run — " + "; ".join(gaps) + "."

    def _describe_gaps(self) -> Iterator[str]:
        """Yield one clause per detected gap, in decreasing order of diagnostic value."""
        if len(self.init_times) != 1:
            yield f"expected exactly one init_time, found {len(self.init_times)}"
        if self.missing_ensemble_members:
            yield f"missing ensemble member(s) {_abbreviate(self.missing_ensemble_members)}"
        if self.unexpected_ensemble_members:
            yield f"unexpected ensemble member(s) {_abbreviate(self.unexpected_ensemble_members)}"
        if self.missing_lead_time_hours:
            yield f"missing lead time(s) in hours {_abbreviate(self.missing_lead_time_hours)}"
        if self.unexpected_valid_times:
            yield f"unexpected valid_time(s) {_abbreviate(self.unexpected_valid_times)}"
        if self.n_h3_cells != self.expected_n_h3_cells:
            yield f"{self.n_h3_cells} H3 cells, expected {self.expected_n_h3_cells}"
        if self.n_rows != self.expected_n_rows:
            yield f"{self.n_rows} rows, expected {self.expected_n_rows}"


_MAX_GAP_ITEMS_IN_DESCRIPTION: Final[int] = 10
"""Cap on how many missing members/steps `NwpRunCompletenessReport.describe` spells out.

A wholesale upstream outage can miss every one of the 51 expected ensemble members, or all 85
expected forecast steps. A run published on the wrong time grid can carry an unexpected `valid_time`
for every step that run did publish. The exact counts stay in the report's fields and the Dagster
metadata, so the sentence only needs enough to start debugging.
"""


def _abbreviate(items: Sequence[object]) -> str:
    """Render a gap list, truncating past `_MAX_GAP_ITEMS_IN_DESCRIPTION` with a `+N more` tail."""
    shown = ", ".join(str(item) for item in items[:_MAX_GAP_ITEMS_IN_DESCRIPTION])
    overflow = len(items) - _MAX_GAP_ITEMS_IN_DESCRIPTION
    return f"[{shown}, +{overflow} more]" if overflow > 0 else f"[{shown}]"


def assess_nwp_run_completeness(
    dataframe: pt.DataFrame[Nwp],
    expected_n_h3_cells: int,
    expected_ensemble_members: frozenset[int] = ECMWF_ENS_ENSEMBLE_MEMBERS,
    expected_lead_time_hours: tuple[int, ...] = ECMWF_ENS_LEAD_TIME_HOURS,
) -> NwpRunCompletenessReport:
    """Summarise whether one ingested NWP run covers its full (member x step x cell) grid.

    The `ecmwf_ens` asset calls this function. `Nwp.validate` deliberately does **not**, because
    validation runs on arbitrary frames: filtered test fixtures, pruned scans, and single-member
    training reads. Completeness is a property of one whole ingested run, so it would be false on
    every one of those frames. Pure and Dagster-free, so it is unit-testable in isolation.

    Never raises on a validated `Nwp` frame — not on an empty one, not on a multi-`init_time` one,
    not on one whose `valid_time`s are off-grid — so it cannot turn the warning path into a failure
    path (rule 7 of [Inherent
    Stability](https://openclimatefix.github.io/nged-substation-forecast/design-philosophy/inherent-stability/#the-rules)).
    The "validated" qualifier matters. `Nwp.validate` guarantees the key columns are present and
    non-null, which is exactly what this function relies on. The production caller, the `ecmwf_ens`
    asset, only ever passes a frame that `dynamical_data.ecmwf_ens.convert_to_polars` has already
    validated.

    Row counting is safe here despite Polars' 32-bit row index. This function runs on a single
    in-memory run: at V1 scale, 1671 cells x 51 members x 85 steps ~ 7.24M rows. That row count is
    nearly three orders of magnitude below the 2**32 ceiling, which the whole ~16.2B-row NWP Delta
    table would hit.

    Args:
        dataframe: One whole ingested NWP run, already through `Nwp.validate`.
        expected_n_h3_cells: Distinct H3 cells the run should cover — pass
            `h3_grid["h3_index"].n_unique()` so the expectation tracks the H3 grid weights rather
            than a hard-coded number.
        expected_ensemble_members: Members the run should carry. Defaults to the ECMWF ENS
            ensemble, the only `NwpModelId` we ingest today.
        expected_lead_time_hours: Forecast steps, in hours after `init_time`, the run should carry.
            Defaults to the ECMWF ENS native step structure.

    Returns:
        A `NwpRunCompletenessReport`. The report gives the observed row count against the
        expected complete-grid row count, the observed versus expected ensemble members, and the
        observed versus expected H3 cell count. The report also gives the earliest and latest
        `valid_time`, both `None` for an empty frame. Finally, `missing_lead_time_hours` lists the
        expected lead times that are missing and `unexpected_valid_times` lists the observed
        `valid_time`s that are unexpected. Both lists are empty when the frame does not hold
        exactly one `init_time`.
    """
    init_times = tuple(sorted(dataframe["init_time"].unique().to_list()))
    observed_members = set(dataframe["ensemble_member"].unique().to_list())
    observed_valid_times = set(dataframe["valid_time"].unique().to_list())
    missing_lead_times, unexpected_valid_times = _lead_time_gaps(
        init_times, observed_valid_times, expected_lead_time_hours
    )
    return NwpRunCompletenessReport(
        init_times=init_times,
        n_rows=dataframe.height,
        expected_n_rows=(
            len(expected_ensemble_members) * len(expected_lead_time_hours) * expected_n_h3_cells
        ),
        n_ensemble_members=len(observed_members),
        n_valid_times=len(observed_valid_times),
        n_h3_cells=dataframe["h3_index"].n_unique(),
        expected_n_h3_cells=expected_n_h3_cells,
        valid_time_min=min(observed_valid_times, default=None),
        valid_time_max=max(observed_valid_times, default=None),
        missing_ensemble_members=tuple(sorted(expected_ensemble_members - observed_members)),
        unexpected_ensemble_members=tuple(sorted(observed_members - expected_ensemble_members)),
        missing_lead_time_hours=missing_lead_times,
        unexpected_valid_times=unexpected_valid_times,
    )


def _lead_time_gaps(
    init_times: tuple[datetime, ...],
    observed_valid_times: set[datetime],
    expected_lead_time_hours: tuple[int, ...],
) -> tuple[tuple[int, ...], tuple[datetime, ...]]:
    """Compare observed `valid_time`s against the expected forecast steps of a single run.

    Returns `(missing_lead_time_hours, unexpected_valid_times)`. Both lists are empty when the
    frame does not hold exactly one `init_time`, because a frame with no single `init_time` gives
    no origin to measure lead times from. `NwpRunCompletenessReport.is_complete` reports that
    case through `init_times` instead.

    Compares whole `datetime`s rather than integer lead times, so a `valid_time` that is off-grid
    by minutes is reported rather than silently rounded onto a step.
    """
    if len(init_times) != 1:
        return (), ()
    init_time = init_times[0]
    expected_valid_times = {
        init_time + timedelta(hours=hours): hours for hours in expected_lead_time_hours
    }
    missing = tuple(
        sorted(
            hours
            for valid_time, hours in expected_valid_times.items()
            if valid_time not in observed_valid_times
        )
    )
    unexpected = tuple(sorted(observed_valid_times - set(expected_valid_times)))
    return missing, unexpected
