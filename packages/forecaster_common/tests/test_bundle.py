import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from contracts.common import DELIVERY_QUANTILES
from forecaster_common.bundle import (
    BundleRelease,
    check,
    check_quantile_levels,
    read_bundle_header,
)

_KIND = "example_nn_v1"


def _write_bundle(root: Path, *, manifest_changes: dict[str, Any] | None = None) -> Path:
    manifest: dict[str, Any] = {
        "bundle_format_version": "2",
        "model_release": 3,
        "research_git": {"commit": "abc123"},
        "refit_month": "2026-04",
        "refit_time_utc": "2026-04-01T00:00:00+00:00",
        "shared_files": {"config": "config.json"},
        "components": {"example": {"kind": _KIND, "seeds": [1]}},
    }
    manifest |= manifest_changes or {}
    root.mkdir()
    (root / "manifest.json").write_text(json.dumps(manifest))
    (root / "config.json").write_text(json.dumps({"shared": {"answer": 42}}))
    return root


def test_read_bundle_header_returns_the_component_the_config_and_the_release(
    tmp_path: Path,
) -> None:
    header = read_bundle_header(path=_write_bundle(tmp_path / "b"), kind=_KIND)

    assert header.component_name == "example"
    assert header.component == {"kind": _KIND, "seeds": [1]}
    assert header.shared_files == {"config": "config.json"}
    assert header.config == {"shared": {"answer": 42}}
    assert header.release == BundleRelease(
        model_release=3,
        research_commit="abc123",
        refit_month="2026-04",
        refit_time_utc=datetime(2026, 4, 1, tzinfo=UTC),
    )


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"bundle_format_version": "1"}, "bundle_format_version is '1'"),
        (
            {"components": {"a": {"kind": _KIND}, "b": {"kind": _KIND}}},
            r"expected one component, found \['a', 'b'\]",
        ),
        ({"components": {"a": {"kind": "other_kind"}}}, "component kind is 'other_kind'"),
        (
            {"refit_time_utc": "2026-04-01T00:00:00"},
            "bundle refit_time_utc is '2026-04-01T00:00:00'; it must be a UTC time",
        ),
        (
            {"refit_time_utc": "2026-04-01T01:00:00+01:00"},
            r"bundle refit_time_utc is '2026-04-01T01:00:00\+01:00'",
        ),
        ({"refit_time_utc": "December"}, "bundle refit_time_utc is 'December'"),
        ({"refit_time_utc": 20260401}, "bundle refit_time_utc is 20260401"),
    ],
    ids=[
        "format version",
        "two components",
        "wrong kind",
        "naive refit time",
        "BST refit time",
        "not a time",
        "not a string",
    ],
)
def test_read_bundle_header_rejects_a_bundle_the_package_cannot_serve(
    tmp_path: Path, changes: dict[str, Any], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        read_bundle_header(path=_write_bundle(tmp_path / "b", manifest_changes=changes), kind=_KIND)


def test_read_bundle_header_reads_a_refit_time_ending_in_z(tmp_path: Path) -> None:
    root = _write_bundle(tmp_path / "b", manifest_changes={"refit_time_utc": "2026-04-01T00:00Z"})

    header = read_bundle_header(path=root, kind=_KIND)

    assert header.release.refit_time_utc == datetime(2026, 4, 1, tzinfo=UTC)


def test_read_bundle_header_raises_key_error_for_a_missing_key(tmp_path: Path) -> None:
    root = _write_bundle(tmp_path / "b")
    manifest = json.loads((root / "manifest.json").read_text())
    del manifest["refit_month"]
    (root / "manifest.json").write_text(json.dumps(manifest))

    with pytest.raises(KeyError, match="refit_month"):
        read_bundle_header(path=root, kind=_KIND)


def test_read_bundle_header_raises_file_not_found_for_a_missing_config(tmp_path: Path) -> None:
    root = _write_bundle(tmp_path / "b")
    (root / "config.json").unlink()

    with pytest.raises(FileNotFoundError):
        read_bundle_header(path=root, kind=_KIND)


def test_check_names_the_value_found_and_the_value_implemented() -> None:
    check(name="x", found=1, expected=1)
    with pytest.raises(ValueError, match="bundle x is 2; this package implements 1"):
        check(name="x", found=2, expected=1)


def test_check_quantile_levels_accepts_only_the_delivery_quantiles() -> None:
    check_quantile_levels(levels=list(DELIVERY_QUANTILES), name="q")
    with pytest.raises(ValueError, match=r"bundle q is"):
        check_quantile_levels(levels=list(DELIVERY_QUANTILES[:-1]), name="q")
