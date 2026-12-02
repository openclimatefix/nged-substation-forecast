from datetime import UTC, datetime
from pathlib import Path

import patito as pt
import polars as pl
import pytest
from contracts.common import MIN_PLAUSIBLE_DATETIME
from contracts.power_schemas import PowerTimeSeries, TimeSeriesMetadata
from nged_data.read_nged_json import (
    _camel_to_snake,
    _extract_power_time_series,
    _extract_time_series_metadata,
)

_DATA_DIR = Path(__file__).parent / "data"


@pytest.mark.parametrize(
    (
        "filename",
        "expected_time_series_id",
        "expected_name",
        "expected_units",
        "expected_h3",
        "expected_centre_lat",
        "expected_centre_lon",
    ),
    [
        (
            "TimeSeries_10.json",
            10,
            "SPILSBY 33 11kV S STN",
            "MW",
            599423199024775167,
            53.16901628579017,
            0.1034432744480572,
        ),
        (
            "TimeSeries_11.json",
            11,
            "INGOLDMELLS 33 11kV S STN",
            "MVA",
            599422966022799359,
            53.17889721242274,
            0.3222337410952147,
        ),
    ],
)
def test_nged_json_to_metadata_df_and_time_series_df(
    filename: str,
    expected_time_series_id: int,
    expected_name: str,
    expected_units: str,
    expected_h3: int,
    expected_centre_lat: float,
    expected_centre_lon: float,
):
    file_path = Path(__file__).parent / "data" / filename

    with file_path.open("rb") as f:
        json_bytes = f.read()

    df = pl.read_json(json_bytes)
    metadata_df = _extract_time_series_metadata(df)
    time_series_id = metadata_df["time_series_id"].item()
    extracted = _extract_power_time_series(df, time_series_id)
    time_series_df = extracted.dataframe

    TimeSeriesMetadata.validate(metadata_df)
    PowerTimeSeries.validate(time_series_df)
    assert extracted.n_dropped == 0

    assert not metadata_df.is_empty()
    assert not time_series_df.is_empty()
    assert metadata_df["time_series_id"].item() == expected_time_series_id
    assert metadata_df["time_series_name"].item() == expected_name
    assert metadata_df["units"].item() == expected_units
    assert metadata_df["time_series_type"].item() == "Disaggregated Demand"
    assert metadata_df["licence_area"].item() == "EMids"
    assert metadata_df["substation_type"].item() == "Primary"
    assert "POLYGON" in metadata_df["area_wkt"].item()
    assert metadata_df["h3_res_5"].item() == expected_h3
    # The field is pl.Float32, so the cast value differs from the raw JSON float above this
    # precision; compare against the raw value with pytest.approx rather than the cast one.
    assert metadata_df["latitude"].item() == pytest.approx(expected_centre_lat)
    assert metadata_df["longitude"].item() == pytest.approx(expected_centre_lon)


def test_a_point_location_gives_the_latitude_and_longitude():
    """A `Location` that is a point carries the series' coordinates in its centre, and `Type`
    reaches the `time_series_type` column."""
    metadata_df = _extract_time_series_metadata(
        pl.read_json((Path(__file__).parent / "data" / "TimeSeries_33_no_data.json").read_bytes())
    )

    assert metadata_df["time_series_id"].item() == 33
    assert metadata_df["time_series_type"].item() == "Other (Generation)"
    assert metadata_df["information"].item() is None
    assert metadata_df["area_wkt"].item() == "POINT (-0.01 52.9)"
    assert metadata_df["latitude"].item() == pytest.approx(52.9)
    assert metadata_df["longitude"].item() == pytest.approx(-0.01)


@pytest.mark.parametrize(
    ("old_format_file", "new_format_file", "columns_that_differ"),
    [
        # A polygon series gives the same metadata from either format.
        ("TimeSeries_10_old_format.json", "TimeSeries_10.json", []),
        # A single point has no WKT in the old format, but its coordinates are the same.
        ("TimeSeries_33_no_data_old_format.json", "TimeSeries_33_no_data.json", ["area_wkt"]),
    ],
)
def test_an_old_format_file_gives_the_same_metadata_as_the_new_format(
    old_format_file: str, new_format_file: str, columns_that_differ: list[str]
):
    """The old and new formats give the same `TimeSeriesMetadata`, including the coordinates.

    Each pair of sample files holds the same series, in the old and the new format. A polygon's
    coordinates come from `Area.CenterLat` and `Area.CenterLon` in the old format, and a single
    point's from the top-level `Latitude` and `Longitude`.
    """
    old = _extract_time_series_metadata(pl.read_json((_DATA_DIR / old_format_file).read_bytes()))
    new = _extract_time_series_metadata(pl.read_json((_DATA_DIR / new_format_file).read_bytes()))

    TimeSeriesMetadata.validate(old)
    assert set(old.columns) == set(new.columns)
    assert [c for c in old.columns if old[c].to_list() != new[c].to_list()] == columns_that_differ


def test_an_old_format_point_takes_its_coordinates_from_latitude_and_longitude():
    """In the old format a single point has a null `Area` centre, so `Latitude` and `Longitude`
    supply the coordinates, and the series has no WKT."""
    old = _extract_time_series_metadata(
        pl.read_json((_DATA_DIR / "TimeSeries_33_no_data_old_format.json").read_bytes())
    )

    assert old["latitude"].item() == pytest.approx(52.9)
    assert old["longitude"].item() == pytest.approx(-0.01)
    assert old["area_wkt"].item() is None


def test_an_old_format_file_still_gives_power_readings():
    """The readings sit under `data` in both formats, so `_to_new_format` leaves them alone."""
    df = pl.read_json((_DATA_DIR / "TimeSeries_10_old_format.json").read_bytes())

    extracted = _extract_power_time_series(df, time_series_id=10)

    assert extracted.dataframe.height == 48
    assert extracted.n_dropped == 0


def test_a_file_without_a_location_is_rejected():
    """A file with no `Location` and no old-format `TimeSeriesID` fails with a missing column."""
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        _extract_time_series_metadata(pl.read_json(b'{"Name": "x", "data": []}'))


@pytest.mark.parametrize(
    ("camel_str", "expected_snake_str"),
    [
        ("Location_WKT", "location_wkt"),
        ("Location_CenterLat", "location_center_lat"),
        ("Location_CenterLon", "location_center_lon"),
        ("Location_GeometryType", "location_geometry_type"),
        ("SubstationType", "substation_type"),
        ("SubstationNumber", "substation_number"),
        ("foo__bar", "foo__bar"),
    ],
)
def test_camel_to_snake_does_not_duplicate_an_existing_separator(
    camel_str: str, expected_snake_str: str
):
    """An underscore already in the input is not duplicated by the CamelCase substitution.

    `Location_CenterLat` etc. already have an underscore before the CamelCase substitution runs
    (produced by `unnest("Location", separator="_")`); it must survive unchanged.
    """
    assert _camel_to_snake(camel_str) == expected_snake_str


def test_nged_json_to_metadata_df_and_time_series_df_invalid_json():
    # JSON missing required fields
    invalid_json = b'{"some": "data"}'
    df = pl.read_json(invalid_json)
    with pytest.raises((pt.exceptions.DataFrameValidationError, pl.exceptions.ColumnNotFoundError)):
        _extract_time_series_metadata(df)


def test_extract_power_time_series_drops_malformed_time_rows():
    """A row with an implausible or misaligned `time` is dropped and counted, not raised on."""
    raw_json = b"""
    {
        "data": [
            {"endTime": "1840-06-01T00:30:00Z", "value": 1.0},
            {"endTime": "2026-01-01T00:15:00Z", "value": 2.0},
            {"endTime": "2026-01-01T00:30:00Z", "value": 3.0}
        ]
    }
    """
    df = pl.read_json(raw_json)

    extracted = _extract_power_time_series(df, time_series_id=42)

    assert extracted.n_dropped == 2
    assert extracted.dataframe.height == 1
    assert extracted.dataframe["power"].to_list() == [3.0]
    PowerTimeSeries.validate(extracted.dataframe)


def test_extract_power_time_series_rejects_non_numeric_value():
    """A non-numeric `value` is rejected rather than dropped.

    Contrast `test_extract_power_time_series_drops_malformed_time_rows`: a malformed `time` is
    dropped and counted, because a bad timestamp costs one row, whereas a bad `value` means the
    whole payload is not the shape we think it is.
    """
    invalid_json = (
        b'{"ID": 1, "Location": {"CenterLat": 50, "CenterLon": 0},'
        b' "data": [{"endTime": "2026-01-01T00:00:00Z", "value": "not_a_float"}]}'
    )
    df = pl.read_json(invalid_json)
    with pytest.raises(pl.exceptions.InvalidOperationError, match="conversion from `str` to `f32`"):
        _extract_power_time_series(df, time_series_id=1)


def test_extract_power_time_series_corrects_late_timestamps():
    """A late reading is stored 30 minutes earlier; a correct reading is stored as NGED sent it."""
    raw_json = b"""
    {
        "data": [
            {"endTime": "2026-03-26T08:00:00Z", "value": 1.0},
            {"endTime": "2026-03-26T08:30:00Z", "value": 2.0}
        ]
    }
    """
    df = pl.read_json(raw_json)

    extracted = _extract_power_time_series(df, time_series_id=42)

    assert extracted.dataframe["time"].to_list() == [
        datetime(2026, 3, 26, 7, 30, tzinfo=UTC),
        datetime(2026, 3, 26, 8, 30, tzinfo=UTC),
    ]
    assert extracted.n_dropped == 0


def test_extract_power_time_series_drops_a_reading_the_correction_pushes_out_of_range():
    """A reading is judged on the timestamp that will be stored, not on the timestamp NGED sent.

    A reading stamped exactly `MIN_PLAUSIBLE_DATETIME` is the only reading that can distinguish
    repairing the timestamps before dropping implausible rows from repairing them afterwards. Any
    other reading the repair pushes out of range is misaligned, and so is dropped either way.
    Repairing second would leave the `MIN_PLAUSIBLE_DATETIME` reading to raise out of `validate`.
    One malformed external reading would then fail the whole ingest run.
    """
    raw_json = (
        b'{"data": [{"endTime": "'
        + f"{MIN_PLAUSIBLE_DATETIME:%Y-%m-%dT%H:%M:%S}Z".encode()
        + b'", "value": 1.0}]}'
    )
    df = pl.read_json(raw_json)

    extracted = _extract_power_time_series(df, time_series_id=42)

    assert extracted.dataframe.is_empty()
    assert extracted.n_dropped == 1


@pytest.mark.parametrize("data_field", ['{"endTime": "2026-03-05T12:30:00Z"}', "[[1, 2]]"])
def test_extract_power_time_series_does_not_treat_a_malformed_data_field_as_no_readings(
    data_field: str,
):
    df = pl.read_json(f'{{"ID": 3, "data": {data_field}}}'.encode())

    with pytest.raises(pl.exceptions.PolarsError):
        _extract_power_time_series(df=df, time_series_id=3)


def test_a_file_without_notes_is_not_a_fault():
    """`Notes` is optional, as `information` is `allow_missing`, so its absence is not a fault."""
    df = pl.read_json((_DATA_DIR / "TimeSeries_33_no_data.json").read_bytes())

    metadata_df = _extract_time_series_metadata(df.drop("Notes"))

    assert "information" not in metadata_df.columns
    assert metadata_df["time_series_id"].item() == 33


def test_a_null_location_centre_fails_the_contract_not_the_h3_plugin():
    """A series with no geometry raises a validation error that names `latitude`.

    The JSON `null` is read with dtype Null, which `polars_h3` rejects unless it is cast first.
    """
    no_centre = (
        b'{"ID": 33, "Name": "x", "Type": "PV", "Units": "MW", "LicenceArea": "EMids",'
        b' "SubstationNumber": 900033, "SubstationType": "HV Customer", "Notes": null,'
        b' "Location": {"WKT": null, "SRID": null, "GeometryType": null,'
        b' "CenterLat": null, "CenterLon": null}, "data": []}'
    )

    with pytest.raises(pt.exceptions.DataFrameValidationError, match="latitude"):
        _extract_time_series_metadata(pl.read_json(no_centre))


def test_series_28_readings_before_the_sign_instant_are_negated() -> None:
    """The parser repairs the wrong sign NGED stored for series 28 before 2026-11-25 08:30 UTC."""
    df = pl.DataFrame(
        {
            "data": [
                [
                    {"endTime": "2026-11-25T08:00:00Z", "value": -91.5},
                    {"endTime": "2026-11-25T08:30:00Z", "value": 89.4},
                ]
            ]
        }
    )

    extracted = _extract_power_time_series(df, time_series_id=28)
    other_series = _extract_power_time_series(df, time_series_id=29)

    assert extracted.dataframe["power"].to_list() == pytest.approx([91.5, 89.4])
    assert other_series.dataframe["power"].to_list() == pytest.approx([-91.5, 89.4])
