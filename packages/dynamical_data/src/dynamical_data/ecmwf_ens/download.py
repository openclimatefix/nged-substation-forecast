"""Opening and downloading one ECMWF ENS run from the Dynamical.org catalog."""

import concurrent.futures
import json
import urllib.error
from datetime import UTC, datetime
from typing import Final, Literal

import dynamical_catalog
import numpy as np
import patito as pt
import polars as pl
import xarray as xr
from contracts.geo_schemas import H3GridWeights
from contracts.weather_schemas import NWP_VARIABLE_EMPTY_WINDOWS, Nwp, variables_known_empty_at


class NwpRunNotYetAvailable(Exception):
    """Raised when Dynamical.org has not finished publishing the run for ``nwp_init_time``.

    Either the run is not yet in the catalog (`open_ecmwf_ens_run`), or it is present but an
    (ensemble member, lead time) slice of an instantaneous variable is still unwritten
    (`raise_if_instantaneous_slices_empty`). The ``ecmwf_ens`` asset retries both.
    """


class NwpCatalogUnreachable(Exception):
    """Raised when the Dynamical.org STAC catalog could not be fetched, and trying again may work.

    `open_ecmwf_ens_run` raises this when `dynamical_catalog.CatalogFetchError` was caused by a
    network error, a timeout, or an HTTP 5xx, 429, or 409 response. The ``dynamical_catalog``
    package fetches ``catalog.json`` and then the one collection that the caller opens, and each
    fetch makes up to 3 attempts. The ``ecmwf_ens`` asset retries this exception on the same
    ladder as `NwpRunNotYetAvailable`, except for a run initialised more than 36 hours ago.
    """


def _is_transient_catalog_failure(exc: BaseException) -> bool:
    """Whether a `CatalogFetchError` can heal by trying again, judged from its cause chain.

    ``dynamical_catalog`` fails after one attempt on an HTTP 4xx response (other than 429 and 409)
    and on a response that is not valid JSON, because those do not change between attempts. Waiting
    does not heal them either, so they are not transient here.
    """
    cause = exc.__cause__
    while cause is not None:
        if isinstance(cause, json.JSONDecodeError):
            return False
        if (
            isinstance(cause, urllib.error.HTTPError)
            and 400 <= cause.code < 500
            and cause.code not in (409, 429)
        ):
            return False
        cause = cause.__cause__
    return True


_ECMWF_ENS_VARS_TO_DOWNLOAD: Final[tuple[str, ...]] = (
    "temperature_2m",
    "dew_point_temperature_2m",
    "wind_u_10m",
    "wind_v_10m",
    "wind_u_100m",
    "wind_v_100m",
    "pressure_surface",
    "pressure_reduced_to_mean_sea_level",
    "geopotential_height_500hpa",
    "downward_long_wave_radiation_flux_surface",
    "downward_short_wave_radiation_flux_surface",
    "precipitation_surface",
    "categorical_precipitation_type_surface",
    "total_cloud_cover_atmosphere",
)

_ECMWF_ENS_VARS_WITH_EMPTY_WINDOWS: Final[frozenset[str]] = frozenset(
    frozenset(_ECMWF_ENS_VARS_TO_DOWNLOAD) & NWP_VARIABLE_EMPTY_WINDOWS.keys()
)
"""The downloaded variables that upstream NaN-fills for part of the archive."""

ECMWF_ENS_INSTANTANEOUS_VARS: Final[frozenset[str]] = (
    frozenset(_ECMWF_ENS_VARS_TO_DOWNLOAD)
    - Nwp.deaccumulated_var_names
    - Nwp.categorical_var_names
    - _ECMWF_ENS_VARS_WITH_EMPTY_WINDOWS
)
"""The downloaded variables describing conditions at one instant, under their *download* names.

None of these is ever legitimately null, anywhere in any run. Because of that,
`dynamical_data.ecmwf_ens.upstream_nulls.assess_upstream_grid_point_nulls` counts them separately
from the de-accumulated variables, and the ``ecmwf_ens`` asset gates a check on that count being
zero.

The set leaves out every variable in `contracts.weather_schemas.NWP_VARIABLE_EMPTY_WINDOWS`,
because upstream holds no values for those in some runs. `instantaneous_vars_to_check` adds back
the instantaneous ones for a run outside their windows.

Derived from the download list so upstream checks describe exactly the requested dataset. Wind
arrives as ``wind_u_*``/``wind_v_*`` and stays as components through H3 aggregation and storage.
Feature engineering derives speed and bearing after temporal interpolation.
"""


def instantaneous_vars_to_check(ds: xr.Dataset) -> frozenset[str]:
    """The instantaneous variables that must hold values in the run that ``ds`` holds.

    That is `ECMWF_ENS_INSTANTANEOUS_VARS`, plus each instantaneous variable in
    `contracts.weather_schemas.NWP_VARIABLE_EMPTY_WINDOWS` whose window does not contain the
    run's ``init_time``. A variable in that set is never legitimately null outside its window.

    Args:
        ds: One downloaded run, with ``init_time`` as a scalar coordinate.

    Returns:
        Variable names, under their *download* names.
    """
    # Microsecond precision makes `.item()` return a `datetime` rather than an integer.
    naive_init_time: datetime = ds["init_time"].values.astype("datetime64[us]").item()
    init_time = naive_init_time.replace(tzinfo=UTC)
    populated_with_windows = (
        _ECMWF_ENS_VARS_WITH_EMPTY_WINDOWS
        - Nwp.categorical_var_names
        - variables_known_empty_at(init_time)
    )
    return ECMWF_ENS_INSTANTANEOUS_VARS | populated_with_windows


def open_ecmwf_ens_run(
    nwp_init_time: datetime,
    h3_grid: pt.DataFrame[H3GridWeights],
) -> xr.Dataset:
    """Lazily open the ECMWF ENS Icechunk store and slice it to the requested run and H3 grid.

    No data is downloaded: the returned dataset is still backed by lazy Dask/Zarr arrays.
    Call `download_ecmwf_ens_data` to actually fetch the data.

    Args:
        nwp_init_time: The initialisation time to open. Must be timezone aware.
        h3_grid: The H3 grid to use for spatial bounds.

    Returns:
        The catalog's dataset, sliced to the one `init_time` and to the latitude/longitude
        bounding box of `h3_grid`'s `nwp_lat`/`nwp_lon` columns, still lazy and holding the
        14 downloaded ECMWF ENS variables.
    """
    # Convention-sensitive to the *real* Dynamical.org catalog: this function bakes in assumptions
    # about its shape (longitude in [-180, 180], descending latitude, coordinate/dimension names).
    # The offline tests share those assumptions, so they cannot catch a mismatch with the live
    # catalog. After changing this function, run the network-gated test manually:
    #     uv run pytest --run-network -m network
    # See
    # <https://openclimatefix.github.io/nged-substation-forecast/architecture/testing/#network-gated-tests>.

    # Reusable-package input validation, not a reachable production state. The `ecmwf_ens` asset
    # always sources `h3_grid` from `h3_grid_weights`, which raises on an empty cell list before
    # writing anything. So the file that asset reads can never hold zero rows.
    if h3_grid.is_empty():
        raise ValueError("h3_grid is empty. Cannot download ECMWF data for an empty grid.")

    if nwp_init_time.utcoffset() is None:
        raise ValueError(f"nwp_init_time must be timezone aware. {nwp_init_time.tzinfo=}")

    # The xarray selection needs nwp_init_time timezone-naive, so nwp_init_time is converted to UTC
    # and then stripped of tzinfo here.
    utc_nwp_init_time = np.datetime64(nwp_init_time.astimezone(UTC).replace(tzinfo=None))

    try:
        ds = dynamical_catalog.open("ecmwf-ifs-ens-forecast-15-day-0-25-degree", chunks=None)
    except dynamical_catalog.CatalogFetchError as exc:
        if _is_transient_catalog_failure(exc):
            raise NwpCatalogUnreachable(
                f"Could not fetch the Dynamical.org STAC catalog: {exc}"
            ) from exc
        raise

    ds = ds[list(_ECMWF_ENS_VARS_TO_DOWNLOAD)]

    if utc_nwp_init_time not in ds.init_time.values:
        raise NwpRunNotYetAvailable(f"{utc_nwp_init_time} is not in ds.init_time.values")

    # This check guards the Dynamical.org catalog itself, an external substrate we neither control
    # nor version-pin, so its shape can change under us between runs.
    if ds.longitude.size == 0 or ds.latitude.size == 0:
        raise ValueError("Dataset has empty longitude or latitude coordinates.")

    # Validate longitude range.
    # NOTE: Dynamical.org converts the longitude range to [-180, 180].
    if ds.longitude.min() < -180 or ds.longitude.max() > 180:
        raise ValueError("Dataset longitude must be in the range [-180, 180]")

    min_lat, max_lat, min_lon, max_lon = h3_grid.select(
        min_lat=pl.col("nwp_lat").min(),
        max_lat=pl.col("nwp_lat").max(),
        min_lon=pl.col("nwp_lon").min(),
        max_lon=pl.col("nwp_lon").max(),
    ).row(0)

    lat_slice = _calc_slice_for_lat_or_lng("latitude", ds, min_lat, max_lat)
    lon_slice = _calc_slice_for_lat_or_lng("longitude", ds, min_lon, max_lon)

    # NOTE: The slice below fails if the requested region crosses the anti-meridian. The GB
    # service area never does, so that case is not handled.
    ds_sliced = ds.sel(latitude=lat_slice, longitude=lon_slice, init_time=utc_nwp_init_time)

    # An empty spatial intersection here would otherwise surface much later as a confusing
    # KeyError during DataFrame conversion, so the intersection is checked and named explicitly now.
    if ds_sliced.longitude.size == 0 or ds_sliced.latitude.size == 0:
        raise ValueError("No spatial overlap found between H3 grid and NWP dataset.")

    return ds_sliced


def download_ecmwf_ens_data(ds_sliced: xr.Dataset) -> xr.Dataset:
    """Download (compute) a lazily-opened, already-sliced ECMWF ENS dataset.

    Args:
        ds_sliced: A lazy dataset as returned by `open_ecmwf_ens_run`.

    Returns:
        The same variables and coordinates as `ds_sliced`. Each variable is now backed by an
        in-memory `xr.DataArray` rather than a lazy Dask/Zarr array. Up to four variables are
        downloaded concurrently.
    """

    def download_array(var_name: str) -> dict[str, xr.DataArray]:
        return {var_name: ds_sliced[var_name].compute()}

    # The download is I/O bound (S3 network requests). We use a ThreadPoolExecutor to parallelise
    # network latency across multiple variables. A ProcessPoolExecutor would be less efficient here
    # due to the high serialisation overhead of Xarray objects between processes.
    #
    # max_workers is capped rather than left at the default (one thread per variable, i.e. 14).
    # Investigation of issue #276 found that 13 concurrent chunked-zarr fetches self-contend badly
    # (S3 rate limiting or connection-pool starvation). Most variables finish in 5-20s, but a few
    # straggle for minutes, which makes the whole download 600s+. Capping at 4 removed the
    # stragglers entirely and cut a real download from 645s to 22.5s.
    #
    # 4 is the cap *per partition*, not per machine. `ecmwf_ens` runs up to its `ECMWF` pool limit
    # of partitions at once (4, set in `dagster.yaml`), so the fetches in flight against
    # Dynamical.org are the product of the two. Lower this cap before raising that limit.
    #
    # The slowdown is a recent regression, not a pre-existing property of the download. Dagster's
    # run history shows per-partition downloads holding a steady ~48-54s right up to 2026-06-30
    # 12:26 UTC. Every run afterwards (2026-07-01 onwards) took 3-12 min. That boundary
    # lines up exactly with an `icechunk` 2.0.6 -> 2.1.0 bump in the same `uv.lock` update
    # (commit b46d145, 2026-06-30 12:26:50 UTC). The leading theory is a change in icechunk's
    # underlying S3 client (connection pooling/concurrency handling) between those two versions.
    # That theory has not been confirmed by pinning back to 2.0.6 and re-testing.
    data_arrays: dict[str, xr.DataArray] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(download_array, str(name)) for name in ds_sliced.data_vars]
        for future in concurrent.futures.as_completed(futures):
            data_arrays.update(future.result())

    return xr.Dataset(data_arrays)


def raise_if_instantaneous_slices_empty(ds: xr.Dataset) -> None:
    """Raise `NwpRunNotYetAvailable` when a run is still being published.

    Dynamical.org fills a run in pieces, so a run read part-way through can have whole (ensemble
    member, lead time) slices that are NaN at every grid point. An instantaneous variable is never
    legitimately NaN across a whole slice, so one wholly-NaN slice means the run is unfinished.
    Waiting is then the right response. A run whose NaN grid points are only scattered is treated as
    finished, so it passes through to `contracts.weather_schemas.Nwp.validate`, as does any other
    contract violation. De-accumulated variables are not checked here, because they are legitimately
    empty at lead-0, and `Nwp.validate` raises `NwpVariableWhollyMissing` when a de-accumulated
    variable is wholly missing. `categorical_precipitation_type_surface` is not checked either,
    because the column is empty in runs from 2024-04-01 to 2024-11-12.
    `total_cloud_cover_atmosphere` is checked only for a run outside its empty window, per
    `instantaneous_vars_to_check`.

    Reasoning and the 2026-10-02 incident:
    <https://openclimatefix.github.io/nged-substation-forecast/architecture/ecmwf-ens-known-issues/#an-empty-slice-or-a-wholly-missing-variable-is-retried-not-failed-outright>

    Args:
        ds: A downloaded dataset, as returned by `download_ecmwf_ens_data`.

    Raises:
        NwpRunNotYetAvailable: If any instantaneous variable has a slice that is NaN at every
            grid point. The message names each variable and its count of empty slices.
    """
    empty_slices = (
        ds[sorted(instantaneous_vars_to_check(ds))].isnull().all(dim=["latitude", "longitude"])
    )
    n_empty_per_variable = {
        str(name): int(array.sum()) for name, array in empty_slices.data_vars.items()
    }
    unfinished = {name: n for name, n in n_empty_per_variable.items() if n > 0}
    if unfinished:
        raise NwpRunNotYetAvailable(
            "Instantaneous variables with (ensemble_member, lead_time) slices that are NaN at "
            f"every grid point, so the run is still being published: {unfinished}"
        )


def _calc_slice_for_lat_or_lng(
    coord_name: Literal["latitude", "longitude"],
    ds: xr.Dataset,
    min_coord: float,
    max_coord: float,
) -> slice:
    """Build a `slice` in whichever direction the coordinate is stored, ascending or descending.

    `xarray`'s `.sel(dim=slice(a, b))` is sensitive to coordinate direction: passing `(min, max)`
    against a descending coordinate returns an empty selection rather than raising. The direction
    therefore has to be checked rather than assumed. In the ECMWF ENS catalog on Dynamical.org,
    latitude runs from +90 to -90 (descending) and longitude runs from -180 to 179.75 (ascending, at
    the catalog's native 0.25-degree grid spacing).

    Args:
        coord_name: Which coordinate this slice is for. Names the coordinate read from `ds` to
            establish its direction, and names the two error cases below.
        ds: The dataset `coord_name` is read from.
        min_coord: The lower bound of the region to slice to.
        max_coord: The upper bound of the region to slice to.

    Returns:
        `slice(min_coord, max_coord)` if the coordinate is ascending, or `slice(max_coord,
        min_coord)` if it is descending — whichever order `xarray` needs for that direction.
    """
    if min_coord == max_coord:
        raise ValueError(f"{min_coord=} cannot be equal to {max_coord=} for {coord_name}")

    coord_array = ds[coord_name].values
    if len(coord_array) <= 1:
        raise ValueError(
            f"ds.{coord_name}.values must have multiple values. Found {len(coord_array)} values"
        )

    is_ascending = coord_array[0] < coord_array[-1]
    return slice(min_coord, max_coord) if is_ascending else slice(max_coord, min_coord)
