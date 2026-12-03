"""S3 integration tests for the managed data tables (issue #121).

Exercises the data-table IO layer against a real S3 endpoint — an in-process ``moto`` server, so
no Docker or network — driven entirely through ``Settings`` pointed at an ``s3://`` data-path
root. Proves the two things the S3 migration must guarantee and that the local test suite cannot:

1. Delta and parquet tables round-trip over ``s3://`` through the production write/read helpers
   (``write_power_forecasts`` / ``write_nwp`` / ``Nwp.scan_delta`` / ``upsert_metadata``) using
   only ``Settings.storage_options``.
2. **Partition pruning survives over S3** — the ``.explain()`` plan for a filter on the
   ``experiment_name`` partition column lists only the matching partition's path. The whole
   memory-bounding design (single fold in RAM) depends on this holding on the object store too.

The coverage here goes through the functional ``write_deltalake`` + polars
``scan_delta``/``read_delta`` + obstore paths that production uses for the hot IO. It
deliberately does **not** drive the ``deltalake.DeltaTable`` *class* client
(``delta_table_exists`` / ``DeltaTable(...).partitions()``): that client's connection handling
hangs against moto's in-process dev server (an emulator limitation — it is the standard API and
works on real S3/MinIO), so exercising it here would only add a 3-minute stall, not real signal.

Marked ``integration``; skipped automatically if ``moto`` is not installed.
"""

import urllib.request
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import patito as pt
import polars as pl
import pytest
from contracts.power_schemas import POWER_FCST_QUANTILE_COLUMNS, PowerForecast, TimeSeriesMetadata
from contracts.settings import Settings
from contracts.typing_utils import typeddict_to_dict
from contracts.uri import object_exists
from contracts.weather_schemas import Nwp
from delta_store.nwp import write_nwp
from delta_store.power_forecasts import write_power_forecasts
from deltalake import write_deltalake
from nged_data.storage import (
    _process_file_listing,
    _ProcessedFileListing,
    _RawFileListItem,
    upsert_metadata,
    write_downloaded_files,
)
from polars.testing import assert_frame_equal

from nged_substation_forecast.defs import sign_repair_check
from nged_substation_forecast.defs.cv_assets import PopulationFilter

pytestmark = pytest.mark.integration

ThreadedMotoServer = pytest.importorskip("moto.server").ThreadedMotoServer

_T0 = datetime(2026, 1, 1, tzinfo=UTC)
_BUCKET = "nged-test-bucket"

_CONTINUOUS_BASE_VALUES = {
    "temperature_2m": 15.7031,
    "dew_point_temperature_2m": 9.1234,
    "wind_u_10m": 0.0,
    "wind_v_10m": 5.6789,
    "wind_u_100m": 0.0,
    "wind_v_100m": 8.9101,
    "pressure_surface": 101_234.5,
    "pressure_reduced_to_mean_sea_level": 101_567.8,
    "geopotential_height_500hpa": 5_432.1,
    "downward_long_wave_radiation_flux_surface": 312.34,
    "downward_short_wave_radiation_flux_surface": 456.78,
    "precipitation_surface": 0.00123,
}


@pytest.fixture(scope="module")
def _moto_server() -> Iterator[str]:
    """Start one in-process moto S3 server for the module (no boto3, no Docker).

    Bound to loopback only, on ``port=0``: the OS assigns a free ephemeral port at the moment the
    server itself binds it, so a concurrent caller of this fixture — another ``pytest-xdist``
    worker, most plausibly — can never be handed that same port. ``get_host_and_port()`` reads
    back the port the server actually bound after ``start()``.
    """
    server = ThreadedMotoServer(ip_address="127.0.0.1", port=0, verbose=False)
    server.start()
    try:
        _, port = server.get_host_and_port()
        yield f"http://127.0.0.1:{port}"
    finally:
        server.stop()


@pytest.fixture
def s3_endpoint(_moto_server: str) -> str:
    """Reset moto to a pristine state and (re)create the test bucket for each test.

    moto's S3 backend is process-global and outlives the server object, so it is *not* reset when
    the module-scoped server is reused across tests. Without a per-test reset, any test whose
    write path runs a second time — a re-run, or state left by an earlier test — would read
    leftover objects (a doubled Delta table, a pre-existing metadata parquet) and fail. Resetting
    before every test makes each test independent of execution order and prior state.
    """
    urllib.request.urlopen(
        urllib.request.Request(f"{_moto_server}/moto-api/reset", method="POST")
    ).close()
    # Create the bucket with a bare HTTP PUT — object_store never creates buckets itself.
    urllib.request.urlopen(
        urllib.request.Request(f"{_moto_server}/{_BUCKET}", method="PUT")
    ).close()
    return _moto_server


def _s3_settings(endpoint: str, prefix: str) -> Settings:
    """A ``Settings`` whose data tables live under ``s3://{_BUCKET}/{prefix}`` on the moto server.

    Only ``data_path_internal``/``data_path_delivery`` and the ``data_store_*`` credentials are
    set (both roots point at the same prefix, as in local dev); every ``*_data_path`` derives
    from one of the two roots through the normal validator, so the test drives the real
    derivation + ``storage_options`` chain rather than hand-built URIs.
    """
    return Settings(
        data_path_internal=f"s3://{_BUCKET}/{prefix}",
        data_path_delivery=f"s3://{_BUCKET}/{prefix}",
        data_store_endpoint_url=endpoint,
        data_store_access_key_id="test",
        data_store_secret_access_key="test",
        data_store_region="us-east-1",
        nged_s3_bucket_url="https://example.com",
        nged_s3_bucket_access_key="key",
        nged_s3_bucket_secret="secret",
    )


def _make_forecasts(experiment_name: str, power_fcst: list[float]) -> pt.DataFrame[PowerForecast]:
    n = len(power_fcst)
    return (
        PowerForecast.DataFrame(
            {
                "valid_time": [_T0 + timedelta(hours=i) for i in range(n)],
                "time_series_id": list(range(1, n + 1)),
                "ml_flow_experiment_id": [None] * n,
                "nwp_init_time": [_T0] * n,
                "power_fcst_model_name": ["climatology"] * n,
                "experiment_name": [experiment_name] * n,
                "power_fcst_model_version": [1] * n,
                # 30 min before the earliest valid_time (_T0): the PowerForecast contract
                # requires valid_time strictly after power_fcst_init_time.
                "power_fcst_init_time": [_T0 - timedelta(minutes=30)] * n,
                **dict.fromkeys(POWER_FCST_QUANTILE_COLUMNS, power_fcst),
                "fold_id": ["s3_test"] * n,
            }
        )
        .cast()
        .validate()
    )


def _make_nwp(n: int = 6) -> pt.DataFrame[Nwp]:
    return (
        Nwp.DataFrame(
            {
                "nwp_model_id": ["ECMWF_ENS_0_25_degree"] * n,
                "init_time": [_T0] * n,
                "valid_time": [_T0 + timedelta(hours=(i % 3) + 1) for i in range(n)],
                "ensemble_member": list(range(n - 1, -1, -1)),
                "h3_index": [100 + i for i in range(n)],
                "categorical_precipitation_type_surface": [1] * n,
                "total_cloud_cover_atmosphere": [50.0] * n,
                **{
                    var: [base * (1 + 0.003 * i) for i in range(n)]
                    for var, base in _CONTINUOUS_BASE_VALUES.items()
                },
            }
        )
        .cast()
        .validate()
    )


def _make_metadata() -> pt.DataFrame[TimeSeriesMetadata]:
    rows = [
        {
            "time_series_id": ts_id,
            "time_series_name": f"Test Substation {ts_id}",
            "time_series_type": "Disaggregated Demand",
            "units": "MW",
            "licence_area": "EMids",
            "substation_number": ts_id,
            "substation_type": "Primary",
            "latitude": 52.0,
            "longitude": -1.0,
            "h3_res_5": 599423199024775167,
        }
        for ts_id in (1, 2, 3)
    ]
    return pt.DataFrame(rows).set_model(TimeSeriesMetadata).cast().validate()


def test_power_forecasts_round_trip_and_pruning_over_s3(s3_endpoint: str) -> None:
    """``write_power_forecasts`` writes to S3 and the filtered scan prunes partitions over S3."""
    settings = _s3_settings(s3_endpoint, "forecasts")
    uri = settings.power_forecasts_data_path
    opts = settings.storage_options
    assert uri.startswith("s3://")

    # Two experiments = two on-disk partitions.
    write_power_forecasts(
        _make_forecasts("expA", [1.0, 2.0, 3.0, 4.0]),
        uri,
        replace_partition=("expA", "s3_test"),
        storage_options=opts,
    )
    write_power_forecasts(
        _make_forecasts("expB", [5.0, 6.0, 7.0, 8.0]),
        uri,
        replace_partition=("expB", "s3_test"),
        storage_options=opts,
    )

    both = pl.read_delta(uri, storage_options=typeddict_to_dict(opts))
    assert set(both["experiment_name"].unique()) == {"expA", "expB"}
    assert both.height == 8

    # Partition pruning must survive over S3: the explain plan lists only expA's path.
    scan = pt.LazyFrame.from_existing(
        pl.scan_delta(uri, storage_options=typeddict_to_dict(opts))
    ).set_model(PowerForecast)
    plan = PopulationFilter(experiment_name="expA").apply(scan).explain()
    assert "experiment_name=expA" in plan
    assert "experiment_name=expB" not in plan


def test_nwp_round_trip_over_s3(s3_endpoint: str) -> None:
    """``write_nwp`` writes to S3, and ``Nwp.scan_delta`` reads it back with the same options."""
    settings = _s3_settings(s3_endpoint, "nwp")
    uri = settings.nwp_data_path
    opts = settings.storage_options

    write_nwp(_make_nwp(), uri, opts)
    write_nwp(_make_nwp(), uri, opts)

    back = Nwp.scan_delta(uri, storage_options=opts).collect()
    assert back.height == 6
    assert set(back["ensemble_member"]) == set(range(6))


def test_nwp_schema_guard_preserves_incompatible_s3_table(s3_endpoint: str) -> None:
    settings = _s3_settings(s3_endpoint, "incompatible-nwp")
    uri = settings.nwp_data_path
    opts = typeddict_to_dict(settings.storage_options)
    old = _make_nwp().drop("wind_v_100m")
    write_deltalake(
        table_or_uri=uri,
        data=old.to_arrow(),
        storage_options=opts,
        partition_by=["nwp_model_id", "init_time"],
    )
    before = pl.read_delta(uri, storage_options=opts).sort("h3_index")
    with pytest.raises(ValueError, match=r"incompatible column set.*wind_v_100m"):
        write_nwp(nwp=_make_nwp(), table_uri=uri, storage_options=settings.storage_options)
    assert_frame_equal(
        before, pl.read_delta(uri, storage_options=opts).sort("h3_index"), check_exact=True
    )


def test_metadata_parquet_round_trip_over_s3(s3_endpoint: str) -> None:
    """``upsert_metadata`` creates then reads a parquet file on S3 (object_exists + parquet IO)."""
    settings = _s3_settings(s3_endpoint, "meta")
    uri = settings.metadata_path
    opts = settings.storage_options

    assert not object_exists(uri, opts)

    metadata = _make_metadata()
    stats = upsert_metadata(metadata, uri, opts)
    assert stats["metadata_n_new_TimeSeriesIDs"] == 3

    assert object_exists(uri, opts)
    back = pl.read_parquet(uri, storage_options=typeddict_to_dict(opts))
    assert back.height == 3

    # A second upsert of identical rows is a no-op (exercises the read-existing S3 path).
    stats2 = upsert_metadata(metadata, uri, opts)
    assert stats2["metadata_n_new_TimeSeriesIDs"] == 0


def test_downloaded_files_list_round_trip_over_s3(s3_endpoint: str) -> None:
    """``write_downloaded_files`` replaces the list object on S3, keeping microsecond times.

    ``read_downloaded_files`` is not driven here, because it checks the Delta table with the
    ``DeltaTable`` client that hangs against moto (see the module docstring).
    """
    settings = _s3_settings(s3_endpoint, "downloaded")
    uri = settings.list_of_downloaded_files_path
    opts = settings.storage_options
    last_modified = datetime(2026, 3, 26, 14, 5, 0, 123456, tzinfo=UTC)

    def listing(*paths: str) -> pt.DataFrame[_ProcessedFileListing]:
        return _process_file_listing(
            [
                _RawFileListItem(path=path, filesize_bytes=1, last_modified=last_modified)
                for path in paths
            ]
        )

    key = "timeseries/1774512000000_1774533600000/TimeSeries_23_a_b.json"
    other_key = "timeseries/1774512000000_1774555200000/TimeSeries_24_a_b.json"
    write_downloaded_files(uri, listing(key), opts)
    write_downloaded_files(uri, listing(other_key), opts)

    back = pl.read_parquet(uri, storage_options=typeddict_to_dict(opts))
    assert back.rows() == [(other_key, last_modified)]


def test_sign_repair_reader_reads_the_raw_power_table_over_s3(s3_endpoint: str) -> None:
    """``_read_series_28_readings`` passes the store's options to its Delta scan.

    The check itself is not driven here, because it checks the raw table's existence with the
    ``DeltaTable`` client that hangs against moto (see the module docstring).
    """
    settings = _s3_settings(s3_endpoint, "raw-power")
    uri = settings.power_time_series_data_path
    sign_change = datetime(2026, 11, 25, 8, 30, tzinfo=UTC)
    before = sign_change - timedelta(minutes=30)
    readings = pl.DataFrame(
        {
            "time_series_id": pl.Series([28, 28, 29], dtype=pl.Int32),
            "time": [before, sign_change, sign_change],
            "power": pl.Series([-90.0, 89.0, 5.0], dtype=pl.Float32),
        }
    )
    write_deltalake(
        table_or_uri=uri,
        data=readings.to_arrow(),
        storage_options=typeddict_to_dict(settings.storage_options),
    )

    back = sign_repair_check._read_series_28_readings(
        raw_path=uri, storage_options=settings.storage_options
    )

    assert back == {before: -90.0, sign_change: 89.0}
