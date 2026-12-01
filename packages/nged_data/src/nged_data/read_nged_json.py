"""Extracts metadata and time series from NGED JSON data.

The parser expects two properties of each JSON file. Metadata fields sit at the top level. A `data`
field holds an array of time series data points.
"""

import logging
import re
from collections.abc import Mapping
from typing import Final, NamedTuple

import patito as pt
import polars as pl
import polars_h3
from contracts.power_schemas import PowerTimeSeries, TimeSeriesMetadata
from contracts.weather_schemas import ECMWF_ENS_H3_RESOLUTION

log = logging.getLogger(__name__)

# TODO: When we move to using multiple NWPs (at different resolutions), we should use a high
# H3 resolution for TimeSeriesMetadata, say res 9, and then use `polars_h3.cell_to_parent` to
# dynamically convert `TimeSeriesMetadata.h3_res_9` to each NWP model's own resolution before
# joining. See https://github.com/openclimatefix/nged-substation-forecast/issues/114
#
# For now, to keep things simple, we're just fixing the H3 resolution to `ECMWF_ENS_H3_RESOLUTION`
# for both the ECMWF NWP and the NGED locations.


class NoReadingsInFile(Exception):
    """Raised by `_extract_power_time_series` when a file's `data` field holds no readings.

    NGED's meter reported nothing for the period the file covers.
    """


class ExtractedPowerTimeSeries(NamedTuple):
    """Result of parsing ``PowerTimeSeries`` rows out of one NGED JSON file.

    ``n_dropped`` counts rows dropped by ``PowerTimeSeries.drop_implausible_rows`` for a
    malformed ``time`` — see that method's docstring for why ingestion degrades rather than
    raising.
    """

    dataframe: pt.DataFrame[PowerTimeSeries]
    n_dropped: int


NGED_JSON_KEY_TO_METADATA_COLUMN: Final[Mapping[str, str]] = {
    "id": "time_series_id",
    "name": "time_series_name",
    "type": "time_series_type",
    "notes": "information",
    "location_wkt": "area_wkt",
    "location_center_lat": "latitude",
    "location_center_lon": "longitude",
}
"""Where NGED's JSON keys differ from the `TimeSeriesMetadata` column of the same meaning.

Each key is the snake_case form of a top-level key in NGED's JSON, or, for a field of the nested
`Location` object, of `Location_` followed by the field's name. Every key not listed here, such as
`units` or `substation_number`, already names its `TimeSeriesMetadata` column.
"""


def _extract_time_series_metadata(df: pl.DataFrame) -> pt.DataFrame[TimeSeriesMetadata]:
    """Extract TimeSeriesMetadata from NGED's JSON data converted to DataFrame.

    The parser assumes every column other than `data` is metadata. NGED's `Location` object holds
    the series' geometry as well-known text (a point or a polygon) and the centre of that geometry.
    The centre becomes both `latitude`/`longitude` and `area_center_lat`/`area_center_lon`, because
    NGED's JSON holds one centre and no separate latitude and longitude. NGED's `Archived` flag has
    no `TimeSeriesMetadata` column, so the contract's `drop()` discards it, along with the other
    `Location` fields that have no column. A key that `NGED_JSON_KEY_TO_METADATA_COLUMN` lists but
    the file lacks is skipped, so a file without `Notes` leaves `information` null and a file
    without a `Location` centre fails `validate`.
    """
    metadata_df = df.drop("data")

    metadata_df = metadata_df.unnest("Location", separator="_")
    metadata_df = metadata_df.rename({col: _camel_to_snake(col) for col in metadata_df.columns})
    metadata_df = metadata_df.rename(NGED_JSON_KEY_TO_METADATA_COLUMN, strict=False)
    # The cast gives a centre that is null in every row the Float64 dtype `polars_h3` requires, so
    # the fault reaches `validate` as a null `latitude` instead of a `polars_h3` error.
    metadata_df = metadata_df.with_columns(
        latitude=pl.col("latitude").cast(pl.Float64), longitude=pl.col("longitude").cast(pl.Float64)
    ).with_columns(area_center_lat=pl.col("latitude"), area_center_lon=pl.col("longitude"))

    # Compute H3 index
    metadata_df = metadata_df.with_columns(
        polars_h3.latlng_to_cell(
            pl.col("latitude"), pl.col("longitude"), ECMWF_ENS_H3_RESOLUTION
        ).alias(f"h3_res_{ECMWF_ENS_H3_RESOLUTION}")
    )

    metadata_df = metadata_df.sort("time_series_id")

    return pt.DataFrame(metadata_df).set_model(TimeSeriesMetadata).drop().cast().validate()


def _extract_power_time_series(df: pl.DataFrame, time_series_id: int) -> ExtractedPowerTimeSeries:
    """Extract PowerTimeSeries from NGED's JSON data converted to DataFrame.

    If NGED's meter reported no values, the `data` field in the JSON is an empty array `[]`, which
    `pl.read_json` infers as `List(Null)`, or `null`, which it infers as `Null`. In both cases this
    function raises `NoReadingsInFile`. The check reads the dtype, because the error Polars raises
    differs between the two cases: `unnest` raises for `[]` and `explode` for `null`. A `data` field
    of any other dtype that is not a list of structs is malformed, and raises from Polars.

    Args:
        df: One NGED JSON file, read by `pl.read_json`.
        time_series_id: The series the file belongs to, stamped on every row.

    Returns:
        The file's readings, with the count of rows dropped as implausible.

    Raises:
        NoReadingsInFile: if the `data` field is null or an empty array.
    """
    if df.schema["data"] in (pl.Null, pl.List(pl.Null)):
        raise NoReadingsInFile
    # Extract time series data: explode the 'data' column and unnest the struct. 'explode' expands
    # the list of structs into individual rows. 'unnest' expands the struct fields into individual
    # columns.
    #
    # empty_as_null=False matches the Polars 2.0 default and silences the deprecation warning.
    time_series_df = df.select("data").explode("data", empty_as_null=False).unnest("data")

    time_series_df = time_series_df.rename({"endTime": "time", "value": "power"})

    # Parse ISO 8601 datetime strings directly to UTC. Polars natively infers ISO 8601 formats
    # (including 'T' separators and 'Z' timezones) when no explicit format string is provided.
    time_series_df = time_series_df.with_columns(
        time=pl.col("time").str.to_datetime(time_zone="UTC")
    )

    # Must run before `drop_implausible_rows` — see `correct_late_timestamps`.
    time_series_df = PowerTimeSeries.correct_late_timestamps(time_series_df)

    time_series_df = time_series_df.with_columns(time_series_id=pl.lit(time_series_id))
    time_series_df = pt.DataFrame(time_series_df).set_model(PowerTimeSeries).drop().cast()
    time_series_df = time_series_df.sort(by=PowerTimeSeries.columns_to_sort_by)

    time_series_df, n_dropped = PowerTimeSeries.drop_implausible_rows(time_series_df)
    if n_dropped > 0:
        log.warning(
            f"Dropped {n_dropped} row(s) with a malformed `time` for {time_series_id=}: outside"
            " the plausible datetime range or not aligned to :00/:30."
        )

    return ExtractedPowerTimeSeries(
        dataframe=PowerTimeSeries.validate(time_series_df), n_dropped=n_dropped
    )


def _camel_to_snake(camel_str: str) -> str:
    """Converts a CamelCase string to snake_case."""
    s1 = re.sub("([^_])([A-Z][a-z]+)", r"\1_\2", camel_str)
    s2 = re.sub("([a-z0-9])([A-Z])", r"\1_\2", s1)
    return s2.lower()
