"""Extracts metadata and time series from NGED JSON data.

The parser expects two properties of each JSON file. Metadata fields sit at the top level. A `data`
field holds an array of time series data points.

**The parser reads two JSON formats, because NGED's bucket holds both.** NGED changed the SQL query
behind their pipeline. The change renamed four top-level JSON keys (`OLD_KEY_TO_NEW_KEY`), renamed
`Area` to `Location`, and replaced the separate `Latitude` and `Longitude` with the centre of
`Location`. NGED did not rewrite the roughly 32,000 files uploaded before the change, so they keep
the old keys. The old files were last modified between 2026-04-27 and 2026-11-25 12:01 UTC. NGED
uploaded no files from then until 2026-12-01 18:23 UTC, and every file uploaded since uses the new
keys. A full download of the bucket reads both formats. `_to_new_format` converts an old-format
file to the new keys, and everything after it reads the new keys only.

**A series' coordinates are the same in both formats.** On 2026-12-02 we parsed every file in the
bucket (33,165 files, 33 series). Each series has one `latitude`, `longitude` and `h3_res_5` value
across all its files, so the coordinates and the H3 cell cannot change when a series' newest file
changes format. For every series, the newest old-format file and the newest new-format file give
the same `TimeSeriesMetadata`, apart from `area_wkt` for the 17 series that are a single point. The
old format has no WKT for a point, so a point series' `area_wkt` is null in an old-format file and
a `POINT` in a new-format file. No code reads `area_wkt` today.

NGED has said that it hopes to build a new pipeline, writing to a separate bucket. When the ingest
reads from that bucket instead, the old-format conversion can be deleted. Deleting it is tracked in
<https://github.com/openclimatefix/nged-substation-forecast/issues/1729>.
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


OLD_KEY_TO_NEW_KEY: Final[Mapping[str, str]] = {
    "TimeSeriesID": "ID",
    "TimeSeriesName": "Name",
    "TimeSeriesType": "Type",
    "Information": "Notes",
}
"""The top-level keys that NGED renamed on 2026-12-01, from the old name to the new name."""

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

Each key is the snake_case form of either a top-level key in NGED's JSON or `Location_` followed by
the name of a field of the nested `Location` object. Every key not listed here, such as
`units` or `substation_number`, already names its `TimeSeriesMetadata` column.
"""


def _to_new_format(df: pl.DataFrame) -> pl.DataFrame:
    """Convert a file in NGED's old JSON format to the new format; return a new-format file as is.

    A file is in the old format if it has a `TimeSeriesID` key. The conversion renames the four keys
    in `OLD_KEY_TO_NEW_KEY`, and renames `Area` to `Location`. The conversion then fills
    `Location.CenterLat` and `Location.CenterLon` from the top-level `Latitude` and `Longitude`
    wherever `Area` has no centre, and drops `Latitude` and `Longitude`.

    NGED's new `Location` centre is SQL Server's `EnvelopeCenter()` of the geometry. The old
    `Area.CenterLat` and `Area.CenterLon` hold the same value, so a polygon gets the same
    coordinates from either format. A series that is a single point has no `Area` centre in the old
    format, and its `Latitude` and `Longitude` are the point itself. In the new format, the centre
    of a point is the point itself. The old format has no `WKT` for a point, so `area_wkt` is null
    for it.

    Args:
        df: One NGED JSON file, read by `pl.read_json`.

    Returns:
        The same file with the new format's keys.
    """
    if "TimeSeriesID" not in df.columns:
        return df
    area = pl.col("Area")
    return (
        df.with_columns(
            Location=pl.struct(
                WKT=area.struct.field("WKT"),
                SRID=area.struct.field("SRID"),
                GeometryType=area.struct.field("GeometryType"),
                CenterLat=pl.coalesce(area.struct.field("CenterLat"), pl.col("Latitude")),
                CenterLon=pl.coalesce(area.struct.field("CenterLon"), pl.col("Longitude")),
            )
        )
        .drop("Area", "Latitude", "Longitude")
        .rename(OLD_KEY_TO_NEW_KEY)
    )


def _extract_time_series_metadata(df: pl.DataFrame) -> pt.DataFrame[TimeSeriesMetadata]:
    """Extract TimeSeriesMetadata from NGED's JSON data converted to DataFrame.

    The parser assumes every column other than `data` is metadata. A file in the old format is
    first converted by `_to_new_format`. NGED's `Location` object holds the series' geometry as
    well-known text (a point or a polygon) and the centre of that geometry. The centre becomes
    `latitude` and `longitude`, because NGED's JSON holds one centre and no separate latitude and
    longitude.

    NGED's `Archived` flag has no `TimeSeriesMetadata` column. NGED uses the flag internally to
    decide whether to upload a series, and the flag is always false in uploaded files. The
    contract's `drop()` discards it, along with the other `Location` fields that have no column.

    A key that `NGED_JSON_KEY_TO_METADATA_COLUMN` lists but the file lacks is skipped. A file
    without `Notes` therefore has no `information` column, which the contract allows. A file whose
    `Location` centre is null fails `validate`, and a file with no `Location` raises a Polars
    `ColumnNotFoundError`.
    """
    metadata_df = _to_new_format(df).drop("data")

    metadata_df = metadata_df.unnest("Location", separator="_")
    metadata_df = metadata_df.rename({col: _camel_to_snake(col) for col in metadata_df.columns})
    metadata_df = metadata_df.rename(NGED_JSON_KEY_TO_METADATA_COLUMN, strict=False)
    # A centre that is null in every row is read from JSON with dtype Null. Casting it to Float64,
    # the dtype `polars_h3` requires, lets the fault reach `validate` as a null `latitude` instead
    # of a `polars_h3` error.
    metadata_df = metadata_df.cast({"latitude": pl.Float64, "longitude": pl.Float64})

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
    # Runs after the cast, so that a non-numeric `power` (NGED's `value`) fails the cast rather than
    # the negation.
    time_series_df = PowerTimeSeries.correct_wrong_signs(time_series_df)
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
