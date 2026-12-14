"""The pipeline's environment-resolved configuration, and the cached accessor that reaches it.

`Settings` is the configuration class itself, and `get_settings()` is the cached accessor that
keeps one shared instance. Prefer the accessor wherever a `Settings` would otherwise be built
while a module is still being imported. Building a `Settings` is what reads `.env` and the
environment. An import-time build therefore couples a pure schema module to the environment, and
freezes the values before a test can change them. A function is unaffected if it builds its own
`Settings` when it runs, and every `Settings` this repo's Dagster code builds is built inside a
function body. `PROJECT_ROOT` resolves the workspace root. The `.env` file and the repo-relative
path defaults are anchored to that root. Anchoring the defaults to a resolved root is what lets
one set of defaults serve an editable install, a non-editable install, and the Docker image
alike.
"""

from functools import lru_cache
from pathlib import Path
from typing import Final, Self

import obstore
from pydantic import AnyHttpUrl, Field, TypeAdapter, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from contracts.uri import ObjectStoreOptions, uri_join

url_adapter = TypeAdapter(AnyHttpUrl)


def _find_project_root(start: Path) -> Path:
    """Walk up from ``start`` to the uv workspace root, marked by its ``uv.lock`` file.

    ``uv.lock`` exists only at the workspace root, so the first ancestor holding one is the
    project root. The walk resolves correctly for every install mode that keeps the virtualenv
    inside the repo. An editable install walks up from the source checkout. A non-editable install
    (``uv sync --no-editable``) walks up from ``<repo>/.venv/lib/python*/site-packages/``, past the
    venv, to the same root. The production Docker image copies ``uv.lock`` to ``/app``, so in the
    image the root resolves to ``/app``. The image's ``COPY conf/`` places the cross-validation
    fold definitions and the model config under ``/app`` too.

    When no ancestor holds a ``uv.lock`` — a wheel installed into a venv outside any
    workspace checkout — fall back to the current working directory. A deployment with no
    ``uv.lock`` above it has two options. Run it with its working directory at a directory laid out
    like the repo root. Or set each path setting explicitly via its environment variable
    (``CV_CONFIG_PATH``, etc.).

    Args:
        start: File or directory to walk up from (typically ``Path(__file__)``).

    Returns:
        The workspace root, or ``Path.cwd()`` if no ancestor contains ``uv.lock``.
    """
    for parent in start.resolve().parents:
        if (parent / "uv.lock").is_file():
            return parent
    return Path.cwd()


PROJECT_ROOT: Final[Path] = _find_project_root(Path(__file__))
"""The repo root — anchor for the repo-relative defaults below (``conf/``, ``data/``, ``.env``).

Resolved by `_find_project_root`; see its docstring for the per-install-mode behaviour
and the caveat for wheels installed outside a workspace checkout.
"""


class Settings(BaseSettings):
    """Every setting the pipeline reads from its environment.

    The fields cover the data paths, the object-store credentials, the MLflow tracking URI, and
    the four Sentry settings: ``sentry_dsn``, ``sentry_environment``,
    ``sentry_traces_sample_rate``, and ``sentry_monitor_forecasts``.

    Each field takes its value from an environment variable of the same name, from the workspace
    ``.env``, or from the default declared here, in that order of precedence. The managed
    data-table paths default to ``""``, a sentinel meaning "derive me". Pydantic runs the
    ``after``-mode model validator ``_derive_unset_paths`` once, immediately after the
    ``Settings`` is built. That validator fills a path left unset from ``data_path_internal`` or
    ``data_path_delivery``. A caller therefore never observes the
    sentinel and always reads a concrete path, while a path set explicitly keeps the value it was
    given. Every value is read when the ``Settings`` is built. A test that changes the
    environment afterwards therefore has to build a fresh ``Settings``. If that test reads
    through the cached accessor, it must call ``get_settings.cache_clear()`` first.
    """

    mlflow_tracking_uri: str = Field(
        default="sqlite:///mlflow.db",
        description=(
            "MLflow tracking URI. Centralised here for environment-specific configuration"
            " (e.g., local SQLite for development, remote server for production)."
            " The application entrypoint should read this setting and set the"
            " MLFLOW_TRACKING_URI environment variable accordingly, which MLflow will"
            " automatically pick up."
        ),
    )

    # Credentials for NGED's *source* bucket, which lives in NGED's AWS account. Empty by default,
    # not required: `get_nged_s3_store` is their only consumer, and its only caller is the
    # `power_time_series_and_metadata` ingest asset. Making them required would mean every Delta
    # read, training run and dashboard could not build a `Settings` without third-party credentials
    # it never uses. `.env` is gitignored, so a fresh clone could not run the test suite at all.
    # That is exactly what "the whole system must be exercisable on one laptop" forbids:
    # https://openclimatefix.github.io/nged-substation-forecast/design-philosophy/design-principles/#6-the-whole-system-must-be-exercisable-on-one-laptop
    #
    # Absence is therefore caught at the point of *use*, in `get_nged_s3_store`. Catching it there
    # confines a mis-wired secret to the one schedule that needs it.
    nged_s3_bucket_url: str = Field(
        default="",
        description=(
            "NGED source S3 bucket URL. Typically stored in the .env file. Empty unless you need"
            " to ingest from NGED's bucket; `get_nged_s3_store` raises if it is."
        ),
    )
    nged_s3_bucket_access_key: str = Field(
        default="",
        description="Access key for the NGED source S3 bucket. Typically stored in the .env file.",
    )
    nged_s3_bucket_secret: str = Field(
        default="",
        description="Secret key for the NGED source S3 bucket. Typically stored in the .env file.",
    )

    def require_nged_source_credentials(self) -> None:
        """Raise ``ValueError`` unless all three NGED source-bucket credentials are set.

        Call this immediately before doing something that reads NGED's bucket, so the failure names
        the missing configuration instead of surfacing as an opaque auth error from ``obstore``.

        Do *not* call this method from process start-up or module import in order to fail a
        deployment fast. Inference needs none of these credentials, so a start-up call would stop
        the forecast over a missing ingest secret. See the [AWS
        runbook](https://openclimatefix.github.io/nged-substation-forecast/live_service/aws/#step-8-store-secrets-in-parameter-store).

        Raises:
            ValueError: Naming exactly which of the three environment variables are unset.
        """
        missing = [
            name
            for name, value in (
                ("NGED_S3_BUCKET_URL", self.nged_s3_bucket_url),
                ("NGED_S3_BUCKET_ACCESS_KEY", self.nged_s3_bucket_access_key),
                ("NGED_S3_BUCKET_SECRET", self.nged_s3_bucket_secret),
            )
            if not value
        ]
        if missing:
            raise ValueError(
                f"NGED source-bucket credentials are not set: {', '.join(missing)}. Reading"
                " NGED's telemetry needs all three. Set them in `.env` (locally) or inject them"
                " from Parameter Store (on AWS). Everything that does not read NGED's own bucket"
                " — training, cross-validation, the dashboards, every Delta read — works without"
                " them."
            )

    def get_nged_s3_store(self) -> obstore.store.S3Store:
        """Returns an initialised obstore.store.S3Store instance for the NGED bucket.

        Returns:
            An ``S3Store`` bound to ``nged_s3_bucket_url`` and authenticated with the
            ``nged_s3_bucket_access_key`` / ``nged_s3_bucket_secret`` pair, ready to read
            NGED's source JSON files.

        Raises:
            ValueError: If any of the three source-bucket credentials is unset.
        """
        self.require_nged_source_credentials()
        return obstore.store.S3Store.from_url(
            url=self.nged_s3_bucket_url,
            config={
                "aws_access_key_id": self.nged_s3_bucket_access_key,
                "aws_secret_access_key": self.nged_s3_bucket_secret,
            },
        )

    cv_config_path: Path = Field(
        default=PROJECT_ROOT / "conf" / "cv" / "default.yaml",
        description=(
            "Path to the canonical cross-validation fold definitions. These folds are the"
            " shared leaderboard evaluation protocol; read them from here, never hard-coded."
        ),
    )
    # --- Storage roots -------------------------------------------------------------------
    #
    # data_path_internal and data_path_delivery hold the (S3-capable) data tables;
    # local_artifacts_path holds the always-local artifacts, such as the study submission log.
    # Why the three roots are split, and what belongs in each:
    # https://openclimatefix.github.io/nged-substation-forecast/live_service/setup/

    data_path_internal: str = Field(
        default=str(PROJECT_ROOT / "data"),
        description=(
            "Root of OCF's own working data tables (NWP, power, forecast_metrics, …). A local"
            " path by default; may be a remote URI (e.g. 's3://bucket/data') so the data tables"
            " live on S3. Every *_data_path below that is left unset derives from this root,"
            " except the NGED-facing delivery tables, which derive from data_path_delivery"
            " instead."
        ),
    )
    data_path_delivery: str = Field(
        default=str(PROJECT_ROOT / "data"),
        description=(
            "Root of the NGED-facing delivery tables (power_forecasts, effective_capacity, …)."
            " Defaults to the same local path as data_path_internal, so local dev sees one"
            " directory and the split is invisible; on AWS this points at the separate,"
            " NGED-facing bucket."
        ),
    )
    local_artifacts_path: str = Field(
        default=str(PROJECT_ROOT / "data"),
        description=(
            "Root of the always-local artifacts (the study submission log and the Primary"
            " substation and solar forecasts' bundles). Kept separate from"
            " the data-table roots because these back local-filesystem-only libraries and"
            " must stay local even when the data tables live on S3."
        ),
    )

    # --- Object-store credentials for the data tables (used only when a data-path root is remote)
    #
    # All four are empty by default. On AWS they stay unset, because object_store — the Rust
    # object-storage library underneath delta-rs, Polars, and obstore — auto-discovers the
    # credentials of the AWS Identity and Access Management (IAM) role. Set them only for a dev
    # endpoint or for MinIO, the S3-compatible store a developer runs locally in place of S3. The
    # AWS/dev split, and how these four data-store settings differ from the nged_s3_bucket_*
    # source-bucket credentials above:
    # https://openclimatefix.github.io/nged-substation-forecast/live_service/setup/

    data_store_endpoint_url: str = Field(
        default="",
        description=(
            "S3-compatible endpoint URL for the data tables (e.g. a MinIO/dev endpoint). Empty on"
            " AWS, where the endpoint is inferred. When set, the store is also allowed to use"
            " plain HTTP (dev endpoints rarely have TLS)."
        ),
    )
    data_store_access_key_id: str = Field(
        default="", description="Access key for the data-table object store; empty on AWS (IAM)."
    )
    data_store_secret_access_key: str = Field(
        default="", description="Secret key for the data-table object store; empty on AWS (IAM)."
    )
    data_store_region: str = Field(
        default="", description="Region for the data-table object store; empty to auto-discover."
    )

    @property
    def storage_options(self) -> ObjectStoreOptions:
        """delta-rs / polars / obstore ``storage_options`` for the managed data tables.

        Empty on AWS, where object_store auto-discovers the IAM-role credentials and region of
        the AWS Fargate task the pipeline runs in. Empty too for a local data-path root, because
        delta-rs ignores storage_options there. Populated from the ``data_store_*`` settings only
        for a dev/MinIO/S3-compatible endpoint. The ``aws_*`` keys are the shared object_store
        aliases understood by delta-rs, polars cloud IO, and obstore alike, so one value feeds
        every IO site. Returned as an ``ObjectStoreOptions`` ``TypedDict``, so that ``ty``, the
        type checker this repo runs, checks each key here, where the keys are authored. Widen the
        ``TypedDict`` to a plain ``dict`` at each IO boundary with ``typeddict_to_dict``.
        """
        options: ObjectStoreOptions = {}
        if self.data_store_endpoint_url:
            options["aws_endpoint_url"] = self.data_store_endpoint_url
            options["aws_allow_http"] = "true"
        if self.data_store_access_key_id:
            options["aws_access_key_id"] = self.data_store_access_key_id
        if self.data_store_secret_access_key:
            options["aws_secret_access_key"] = self.data_store_secret_access_key
        if self.data_store_region:
            options["aws_region"] = self.data_store_region
        return options

    # --- Managed data tables (derive from a root unless explicitly set) --------------------
    #
    # Each defaults to "" — a sentinel meaning "derive from data_path_internal or
    # data_path_delivery in _derive_unset_paths". The derive-from-root convention and per-table
    # overrides: https://openclimatefix.github.io/nged-substation-forecast/live_service/setup/

    nged_data_path: str = ""
    """Directory holding the NGED power_time_series Delta table and metadata parquet."""
    nwp_data_path: str = ""
    """Delta table of NWP weather data."""
    power_forecasts_data_path: str = ""
    """Delta table of power forecasts, partitioned by experiment_name and fold_id, so its files
    are grouped on disk by those two columns.

    An NGED-facing delivery table — derives from data_path_delivery, not data_path_internal.
    """
    forecast_metrics_data_path: str = ""
    """Delta table of forecast evaluation metrics."""
    power_time_series_data_path: str = ""
    """Delta table of half-hourly power observations (under nged_data_path)."""
    cleaned_power_time_series_data_path: str = ""
    """Delta table of `CleanedPowerTimeSeries` (under nged_data_path): every raw power row plus a
    `drop_reason` column. Written by the `clean_nged_power_data` asset and read by every
    consumer of observed power except the ingest."""
    metadata_path: str = ""
    """Parquet file of per-series substation metadata (under nged_data_path)."""
    list_of_downloaded_files_path: str = ""
    """Parquet file that lists the NGED JSON files the ingest has already downloaded (under
    nged_data_path)."""
    eligible_time_series_data_path: str = Field(
        default="",
        description=(
            "Delta table of the canonical per-fold eligible time_series_id population, written"
            " by the eligible_time_series asset (partitioned by fold_id) and read by"
            " trained_cv_model, so every CV run trains a fold on the identical population."
            " cv_power_forecasts inherits that same population"
            " from the trained model's trained_time_series_ids rather than reading this table."
        ),
    )
    effective_capacity_data_path: str = Field(
        default="",
        description=(
            "Delta table of per-series effective capacity (v0.1: full-history P99 of |power|),"
            " written by the effective_capacity asset and read by the metrics asset as the NMAE"
            " denominator. An NGED-facing delivery table — derives from data_path_delivery, not"
            " data_path_internal."
        ),
    )
    h3_grid_weights_path: str = ""
    """Parquet file of fractional H3 cell overlap with the Great Britain boundary."""

    # --- Always-local artifacts (derive from local_artifacts_path unless explicitly set) --

    primary_substation_bundle_path: str = Field(
        default="",
        description=(
            "Directory of the exported Primary substation neural net v1 bundle that the"
            " live_primary_substation_forecasts asset loads with"
            " substation_demand_forecaster.bundle.load_bundle. The production image copies the"
            " bundle here at build time, from the primary_substation_bundle build context."
        ),
    )

    solar_bundle_path: str = Field(
        default="",
        description=(
            "Directory of the exported Solar farm neural net v1 bundle that the"
            " live_solar_forecasts asset loads with solar_forecaster.bundle.load_bundle. The"
            " production image copies the bundle here at build time, from the solar_bundle build"
            " context."
        ),
    )

    # --- Sentry observability (all optional; an empty data source name (DSN) disables Sentry) ---

    sentry_dsn: str = Field(
        default="",
        description=(
            "Sentry.io project DSN. Empty (the default) disables Sentry entirely — every Sentry"
            " code path becomes a no-op — so laptops and CI need no Sentry config. Set it in the"
            " .env file to enable error telemetry. Passed explicitly to sentry_sdk.init as the"
            " single source of truth (the SDK would otherwise also auto-read the SENTRY_DSN env"
            " var)."
        ),
    )
    sentry_environment: str = Field(
        default="local",
        description=(
            "Sentry environment tag, the dimension that separates deployments in Sentry's UI,"
            " alerts, and cron monitors. The always-on production box sets 'production'; each"
            " developer overrides the 'local' fallback with '<name>-laptop' (e.g. 'jacks-laptop')"
            " so laptop telemetry is cleanly filterable and a production-scoped alert never fires"
            " for a laptop."
        ),
    )
    sentry_traces_sample_rate: float = Field(
        default=0.0,
        description=(
            "Fraction of transactions sampled for Sentry performance tracing (off by default)."
        ),
    )
    sentry_monitor_forecasts: bool = Field(
        default=False,
        description=(
            "Send the live_primary_substation_forecasts and live_solar_forecasts success"
            " check-ins to Sentry's cron monitors (the missed-check-in alarms). True only on the"
            " always-on production deployment; left False on laptops so an intermittently-run"
            " laptop never registers a monitor environment that Sentry would then mark as missed."
        ),
    )

    @model_validator(mode="after")
    def _derive_unset_paths(self) -> Self:
        """Fill any unset ("") path from its root, so callers always see a concrete path.

        The default layout lives here and nowhere else. A field set explicitly (e.g. via its env
        var) keeps its value; only the "" sentinels are derived.
        """
        self.nged_data_path = self.nged_data_path or uri_join(self.data_path_internal, "NGED")
        self.nwp_data_path = self.nwp_data_path or uri_join(self.data_path_internal, "NWP")
        self.forecast_metrics_data_path = self.forecast_metrics_data_path or uri_join(
            self.data_path_internal, "forecast_metrics"
        )
        self.eligible_time_series_data_path = self.eligible_time_series_data_path or uri_join(
            self.data_path_internal, "eligible_time_series"
        )
        self.h3_grid_weights_path = self.h3_grid_weights_path or uri_join(
            self.data_path_internal, "h3_grid_weights.parquet"
        )
        # NGED-facing delivery tables derive from data_path_delivery instead, so a new delivery
        # table can't silently land in the internal bucket by inheriting the default derivation.
        # `power_forecast` and `effective_capacity` are two of the five tables in NGED's stable
        # delivery contract — the agreement with NGED about which tables we publish, not a Patito
        # schema of the kind this package otherwise calls a contract. The other three tables are
        # listed at
        # <https://openclimatefix.github.io/nged-substation-forecast/roadmap/delivery-tables/>,
        # with what each one holds. Why the delivery tables live in a bucket of their own is at
        # <https://openclimatefix.github.io/nged-substation-forecast/architecture/forecast-delivery/#securing-it>.
        self.power_forecasts_data_path = self.power_forecasts_data_path or uri_join(
            self.data_path_delivery, "power_forecasts"
        )
        self.effective_capacity_data_path = self.effective_capacity_data_path or uri_join(
            self.data_path_delivery, "effective_capacity"
        )
        # Derived from nged_data_path (itself derived above).
        self.power_time_series_data_path = self.power_time_series_data_path or uri_join(
            self.nged_data_path, "power_time_series.delta"
        )
        self.cleaned_power_time_series_data_path = (
            self.cleaned_power_time_series_data_path
            or uri_join(self.nged_data_path, "cleaned_power_time_series.delta")
        )
        self.metadata_path = self.metadata_path or uri_join(self.nged_data_path, "metadata.parquet")
        self.list_of_downloaded_files_path = self.list_of_downloaded_files_path or uri_join(
            self.nged_data_path, "list_of_downloaded_files.parquet"
        )
        # Always-local artifacts.
        self.primary_substation_bundle_path = self.primary_substation_bundle_path or uri_join(
            self.local_artifacts_path, "primary_substation_bundle"
        )
        self.solar_bundle_path = self.solar_bundle_path or uri_join(
            self.local_artifacts_path, "solar_bundle"
        )
        return self

    # Tell Pydantic to override defaults with fields set in the .env file.
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        extra="forbid",
        env_file_encoding="utf-8",
        env_prefix="",
    )

    @field_validator("nged_s3_bucket_url")
    @classmethod
    def validate_url(cls, v: str) -> str:
        """Validate that the S3 bucket URL is a valid URL, if one was given at all.

        Empty means "no NGED ingest configured", which is the default and not an error;
        ``require_nged_source_credentials`` is what rejects it where it matters. A *non-empty*
        value still has to be a real URL — strict about malformed, liberal about missing.
        """
        if v:
            url_adapter.validate_python(v)
        return v


@lru_cache
def get_settings() -> Settings:
    """Return the shared, lazily-constructed ``Settings`` singleton.

    Prefer ``get_settings()`` over constructing ``Settings()`` at module import time, because
    instantiation reads ``.env`` and the environment. Deferring that read to first *use* keeps
    library modules such as the ``contracts`` schemas importable whatever the environment holds.
    Deferring it also lets a test change the environment before the first read.

    Cached with ``lru_cache`` so every caller shares one instance. Call
    ``get_settings.cache_clear()`` in a test that needs to re-read the environment after changing
    it.
    """
    return Settings()
