"""Read the header every research bundle shares: the format, the component kind, and the release.

The research code in the `nged-ml-research` git repo exports each bundle as a directory whose
`manifest.json` names one component, its kind, and the bundle's release. A forecaster package reads
the rest of its own bundle's files on top of `read_bundle_header`.
"""

import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Final

from contracts.common import DELIVERY_QUANTILES

BUNDLE_FORMAT_VERSION: Final[str] = "2"
"""The `bundle_format_version` the forecaster packages read; the manifest stores it as a string."""


@dataclass(frozen=True)
class BundleRelease:
    """Which refit of which research code a bundle is, and the earliest origin it can serve."""

    model_release: int
    """The release number that production gives the bundle, or 0 for a bundle that is not a
    release."""
    research_commit: str
    refit_month: str
    refit_time_utc: datetime
    """The refit's look-ahead boundary, from the manifest: the training rows' origins are at or
    before it, so the bundle's forecasts are honest only for origins at or after it. Always
    timezone-aware, in UTC."""


@dataclass(frozen=True)
class BundleHeader:
    """The parts of a bundle every forecaster package reads before its own files."""

    component_name: str
    component: dict[str, Any]
    """The component's entry in `manifest.json`."""
    shared_files: dict[str, str]
    """Paths, relative to the bundle directory, of the files every component reads."""
    config: dict[str, Any]
    """The parsed `config.json`."""
    release: BundleRelease


def read_json(path: Path) -> Any:
    """Parse the JSON file at `path`."""
    return json.loads(path.read_text())


def check(*, name: str, found: object, expected: object) -> None:
    """Raise `ValueError` unless the bundle's value `found` equals the code's value `expected`."""
    if found != expected:
        msg = f"bundle {name} is {found!r}; this package implements {expected!r}"
        raise ValueError(msg)


def check_quantile_levels(*, levels: list[float], name: str) -> None:
    """Raise `ValueError` unless a neural network's quantile `levels` are `DELIVERY_QUANTILES`."""
    check(
        name=name,
        found=tuple(float(level) for level in levels),
        expected=DELIVERY_QUANTILES,
    )


def _parse_refit_time_utc(value: str) -> datetime:
    """Parse the manifest's `refit_time_utc`, which must be an ISO 8601 time with offset +00:00.

    Args:
        value: The manifest's `refit_time_utc` string.

    Returns:
        The refit time, timezone-aware, in UTC.

    Raises:
        ValueError: If `value` is not an ISO 8601 time, or carries no UTC offset or a non-zero one.
    """
    msg = f"bundle refit_time_utc is {value!r}; it must be a UTC time ending in +00:00 or Z"
    try:
        refit_time = datetime.fromisoformat(value)
    except (TypeError, ValueError) as error:
        raise ValueError(msg) from error
    if refit_time.utcoffset() != timedelta(0):
        raise ValueError(msg)
    return refit_time


def read_bundle_header(*, path: Path, kind: str) -> BundleHeader:
    """Read the manifest and `config.json` of the bundle in directory `path`.

    Args:
        path: The bundle directory, holding `manifest.json`.
        kind: The component `kind` the calling package implements.

    Returns:
        The bundle's component, shared file paths, parsed `config.json`, and release.

    Raises:
        ValueError: If the format version is not `BUNDLE_FORMAT_VERSION`, the manifest does not
            hold exactly one component, the component's kind is not `kind`, or `refit_time_utc`
            is not a UTC time with its offset.
        KeyError: If the manifest lacks a key this function reads.
        FileNotFoundError: If `manifest.json` or `config.json` is missing.
    """
    manifest = read_json(path / "manifest.json")
    check(
        name="bundle_format_version",
        found=manifest["bundle_format_version"],
        expected=BUNDLE_FORMAT_VERSION,
    )
    if len(manifest["components"]) != 1:
        msg = f"expected one component, found {sorted(manifest['components'])}"
        raise ValueError(msg)
    (component_name, component), *_ = manifest["components"].items()
    check(name="component kind", found=component["kind"], expected=kind)
    config = read_json(path / manifest["shared_files"]["config"])
    release = BundleRelease(
        model_release=int(manifest["model_release"]),
        research_commit=str(manifest["research_git"]["commit"]),
        refit_month=str(manifest["refit_month"]),
        refit_time_utc=_parse_refit_time_utc(manifest["refit_time_utc"]),
    )
    return BundleHeader(
        component_name=component_name,
        component=component,
        shared_files=manifest["shared_files"],
        config=config,
        release=release,
    )
