"""Tests of `scripts/deploy/verify_bundle.py`, the image build's check of the bundle."""

import hashlib
import importlib.util
import json
import subprocess
import sys
from collections.abc import Callable
from importlib import metadata
from pathlib import Path
from types import ModuleType
from typing import Final

import pytest
from _primary_substation_nn_v1_bundle_test_data import write_bundle
from _solar_farm_nn_v1_bundle_test_data import write_solar_bundle
from _wind_farm_nn_v2_bundle_test_data import write_wind_bundle

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "deploy" / "verify_bundle.py"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("verify_bundle", _SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


verify_bundle = _load_script()

# Manifest entries the image leaves out, so the check must not report them as missing.
_NOT_SHIPPED = (
    "fixtures/origin_2026-04-17/outputs_native.parquet",
    "components/primary_substation_nn_v1/seed0.pt",
)


_HOLIDAY_CALENDAR_2015_TO_2035: Final[dict[str, object]] = {
    "holiday_calendar_sha256": "ba204203583edc36c20de704f4301ee2274cdf3e7836fa3c8bc967d731ed234f",
    "holiday_calendar_years": [2015, 2035],
}


def _installed_versions() -> dict[str, str]:
    """The library versions installed now, with torch's research-side CUDA label."""
    versions = {name: metadata.version(name) for name in ("holidays", "pvlib")}
    return versions | {"torch": metadata.version("torch").split("+")[0] + "+cu130"}


def _seal(
    root: Path,
    *,
    library_versions: dict[str, str] | None = None,
    libraries_not_applicable: list[str] | None = None,
    holiday_calendar: dict[str, object] | None = None,
) -> None:
    """Record every file's SHA-256 in the manifest, plus two entries the image does not ship."""
    manifest = json.loads((root / "manifest.json").read_text())
    manifest["library_versions"] = (
        _installed_versions() if library_versions is None else library_versions
    )
    if libraries_not_applicable is not None:
        manifest["libraries_not_applicable"] = libraries_not_applicable
    if holiday_calendar is not None:
        manifest |= holiday_calendar
    manifest["sha256"] = {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "manifest.json"
    } | dict.fromkeys(_NOT_SHIPPED, "0" * 64)
    (root / "manifest.json").write_text(json.dumps(manifest))


@pytest.fixture
def bundle_dir(tmp_path: Path) -> Path:
    root = write_bundle(tmp_path / "bundle")
    _seal(root)
    return root


def test_a_sealed_bundle_has_no_faults_and_loads(bundle_dir: Path) -> None:
    assert verify_bundle.bundle_faults(bundle_dir) == []
    assert verify_bundle.main(bundle_dir, "primary_substation") == 0


def test_a_solar_bundle_that_lists_holidays_as_not_applicable_loads_with_the_solar_loader(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = write_solar_bundle(tmp_path / "solar_bundle")
    versions = _installed_versions()
    del versions["holidays"]
    _seal(root, library_versions=versions, libraries_not_applicable=["holidays"])
    assert verify_bundle.main(root, "solar_farm") == 0
    out = capsys.readouterr().out
    assert "2 sites, every SHA-256 matches" in out
    assert "model_release " in out
    assert "research commit " in out


def test_a_wind_bundle_that_lists_holidays_and_pvlib_as_not_applicable_loads_with_the_wind_loader(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = write_wind_bundle(tmp_path / "wind_bundle")
    versions = {"torch": _installed_versions()["torch"]}
    _seal(root, library_versions=versions, libraries_not_applicable=["holidays", "pvlib"])
    assert verify_bundle.main(root, "wind_farm") == 0
    assert "3 sites, every SHA-256 matches" in capsys.readouterr().out


_WRITERS: Final[dict[str, Callable[[Path], Path]]] = {
    "demand": write_bundle,
    "solar": write_solar_bundle,
    "wind": write_wind_bundle,
}


@pytest.mark.parametrize(
    ("bundle", "entry_name"),
    [
        ("demand", "solar_farm"),
        ("solar", "primary_substation"),
        ("solar", "wind_farm"),
        ("wind", "solar_farm"),
    ],
)
def test_a_bundle_checked_against_the_other_entry_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], bundle: str, entry_name: str
) -> None:
    root = _WRITERS[bundle](tmp_path / "bundle")
    if bundle == "wind":
        _seal(root, library_versions={"torch": _installed_versions()["torch"]})
    else:
        _seal(root)
    assert verify_bundle.main(root, entry_name) == 1
    assert f"the loader for {entry_name!r} rejects the bundle" in capsys.readouterr().err


def test_an_unknown_entry_name_fails(bundle_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert verify_bundle.main(bundle_dir, "tidal_farm") == 1
    assert "no registry entry is named 'tidal_farm'" in capsys.readouterr().err


def test_each_kind_of_fault_is_reported(bundle_dir: Path) -> None:
    (bundle_dir / "primaries.json").unlink()
    (bundle_dir / "extra.json").write_text("{}")
    (bundle_dir / "config.json").write_text((bundle_dir / "config.json").read_text() + " ")
    assert verify_bundle.bundle_faults(bundle_dir) == [
        "missing: primaries.json",
        "not in the manifest: extra.json",
        "SHA-256 differs: config.json",
    ]
    assert verify_bundle.main(bundle_dir, "primary_substation") == 1


def test_a_bundle_the_service_cannot_serve_fails_the_check(bundle_dir: Path) -> None:
    config = json.loads((bundle_dir / "config.json").read_text())
    config["components"]["primary_substation_nn_v1"]["trailing_weather_constants"][
        "cams_columns_source"
    ] = "arm replay"
    (bundle_dir / "config.json").write_text(json.dumps(config))
    _seal(bundle_dir)
    assert verify_bundle.bundle_faults(bundle_dir) == []
    result = subprocess.run(
        [sys.executable, str(_SCRIPT), str(bundle_dir), "primary_substation"],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert result.returncode == 1
    assert "cams_columns_source" in result.stderr


def test_a_refit_time_without_a_utc_offset_fails_on_one_line(
    bundle_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = json.loads((bundle_dir / "manifest.json").read_text())
    manifest["refit_time_utc"] = "2026-10-01T00:00:00"
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest))
    assert verify_bundle.main(bundle_dir, "primary_substation") == 1
    assert capsys.readouterr().err == (
        "  [FAIL] the loader for 'primary_substation' rejects the bundle: bundle refit_time_utc is "
        "'2026-10-01T00:00:00'; it must be a UTC time ending in +00:00 or Z\n"
    )


@pytest.mark.parametrize(
    ("library_versions", "fault"),
    [
        (_installed_versions() | {"holidays": "0.1"}, "holidays"),
        (_installed_versions() | {"pvlib": "0.1"}, "pvlib"),
        (_installed_versions() | {"torch": "1.0.0+cu130"}, "torch"),
        (
            {"pvlib": metadata.version("pvlib"), "torch": _installed_versions()["torch"]},
            "the manifest records no holidays version",
        ),
        (
            {name: _installed_versions()[name] for name in ("holidays", "pvlib")},
            "the manifest records no torch version",
        ),
    ],
    ids=["holidays", "pvlib", "torch", "holidays unrecorded", "torch unrecorded"],
)
def test_a_library_version_the_bundle_was_not_exported_with_fails_the_check(
    bundle_dir: Path, library_versions: dict[str, str], fault: str
) -> None:
    _seal(bundle_dir, library_versions=library_versions)
    (line,) = verify_bundle.library_faults(bundle_dir)
    assert fault in line
    assert verify_bundle.main(bundle_dir, "primary_substation") == 1


def test_torch_is_compared_without_its_local_label(bundle_dir: Path) -> None:
    versions = _installed_versions()
    for torch_version in (versions["torch"], metadata.version("torch").split("+")[0]):
        _seal(bundle_dir, library_versions=versions | {"torch": torch_version})
        assert verify_bundle.library_faults(bundle_dir) == []


@pytest.mark.parametrize("installed", ["2.15.0", "2.15.0+cpu"], ids=["no label", "cpu label"])
def test_the_installed_torch_label_is_ignored_too(
    bundle_dir: Path, monkeypatch: pytest.MonkeyPatch, installed: str
) -> None:
    real_version = verify_bundle.metadata.version
    monkeypatch.setattr(
        verify_bundle.metadata,
        "version",
        lambda name: installed if name == "torch" else real_version(name),
    )
    _seal(bundle_dir, library_versions=_installed_versions() | {"torch": "2.15.0+cu130"})
    assert verify_bundle.library_faults(bundle_dir) == []


def test_listing_torch_does_not_stop_a_torch_mismatch_from_being_reported(
    bundle_dir: Path,
) -> None:
    _seal(
        bundle_dir,
        library_versions=_installed_versions() | {"torch": "1.0.0+cu130"},
        libraries_not_applicable=["torch"],
    )
    lines = verify_bundle.library_faults(bundle_dir)
    assert any("libraries_not_applicable names torch" in line for line in lines)
    assert any("torch" in line and "1.0.0" in line for line in lines)


def test_a_library_the_bundle_does_not_use_is_skipped_when_the_manifest_says_so(
    bundle_dir: Path,
) -> None:
    only_torch = {"torch": _installed_versions()["torch"]}
    _seal(bundle_dir, library_versions=only_torch, libraries_not_applicable=["holidays", "pvlib"])
    assert verify_bundle.library_faults(bundle_dir) == []
    assert verify_bundle.main(bundle_dir, "primary_substation") == 0


def test_a_library_that_is_not_applicable_is_not_checked_but_the_other_still_is(
    bundle_dir: Path,
) -> None:
    versions = _installed_versions() | {"pvlib": "0.1"}
    del versions["holidays"]
    _seal(bundle_dir, library_versions=versions, libraries_not_applicable=["holidays"])
    (line,) = verify_bundle.library_faults(bundle_dir)
    assert "pvlib" in line


def test_a_forgotten_version_is_not_taken_for_not_applicable(bundle_dir: Path) -> None:
    only_torch = {"torch": _installed_versions()["torch"]}
    _seal(bundle_dir, library_versions=only_torch, libraries_not_applicable=["holidays"])
    (line,) = verify_bundle.library_faults(bundle_dir)
    assert "records no pvlib version" in line


@pytest.mark.parametrize(
    ("not_applicable", "holiday_calendar", "fault"),
    [
        (["torch"], None, "libraries_not_applicable names torch"),
        (["holidays"], None, "both recorded and listed"),
        (["holidays"], _HOLIDAY_CALENDAR_2015_TO_2035, "holidays is in libraries_not_applicable"),
    ],
    ids=["torch cannot be skipped", "recorded and listed", "calendar recorded and listed"],
)
def test_a_contradictory_not_applicable_list_is_a_fault(
    bundle_dir: Path,
    not_applicable: list[str],
    holiday_calendar: dict[str, object] | None,
    fault: str,
) -> None:
    _seal(bundle_dir, libraries_not_applicable=not_applicable, holiday_calendar=holiday_calendar)
    assert any(fault in line for line in verify_bundle.library_faults(bundle_dir))


@pytest.mark.parametrize(
    ("manifest_fields", "fault"),
    [
        ({"libraries_not_applicable": "holidays"}, "must be a list"),
        ({"libraries_not_applicable": None}, "must be a list"),
        ({"library_versions": None}, "must be an object"),
        ({"library_versions": {"torch": None}}, "must be an object"),
    ],
    ids=["string", "null list", "null versions", "null torch"],
)
def test_a_malformed_library_field_is_a_fault_not_a_traceback(
    bundle_dir: Path, manifest_fields: dict[str, object], fault: str
) -> None:
    manifest = json.loads((bundle_dir / "manifest.json").read_text())
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest | manifest_fields))
    (line,) = verify_bundle.library_faults(bundle_dir)
    assert fault in line


def test_the_holiday_calendar_digest_matches_researchs_value_for_2015_to_2035() -> None:
    assert (
        verify_bundle.holiday_calendar_sha256(first_year=2015, last_year=2035)
        == _HOLIDAY_CALENDAR_2015_TO_2035["holiday_calendar_sha256"]
    )


def _versions_with_holidays(holidays_version: str | None) -> dict[str, str]:
    versions = _installed_versions()
    del versions["holidays"]
    return versions if holidays_version is None else versions | {"holidays": holidays_version}


@pytest.mark.parametrize(
    "holidays_version",
    [metadata.version("holidays"), "0.110", None],
    ids=["same version", "different version", "no version"],
)
def test_any_holidays_version_passes_when_the_calendar_matches(
    bundle_dir: Path, holidays_version: str | None
) -> None:
    _seal(
        bundle_dir,
        library_versions=_versions_with_holidays(holidays_version),
        holiday_calendar=_HOLIDAY_CALENDAR_2015_TO_2035,
    )
    assert verify_bundle.library_faults(bundle_dir) == []


@pytest.mark.parametrize(
    ("holiday_calendar_sha256", "faults"),
    [
        ("a9023cc9cc848157059765ae067e5be7931fb3e4e888580d086a88a7fd8035b7", 0),
        (_HOLIDAY_CALENDAR_2015_TO_2035["holiday_calendar_sha256"], 1),
    ],
    ids=["2020 digest", "2015 to 2035 digest"],
)
def test_the_digest_is_taken_over_the_years_the_manifest_records(
    bundle_dir: Path, holiday_calendar_sha256: str, faults: int
) -> None:
    # The first digest is of the nine 2020 England bank holidays, written out by hand. Boxing Day
    # fell on a Saturday, so 26 December and its substitute day, 28 December, both count.
    _seal(
        bundle_dir,
        holiday_calendar={
            "holiday_calendar_sha256": holiday_calendar_sha256,
            "holiday_calendar_years": [2020, 2020],
        },
    )
    assert len(verify_bundle.library_faults(bundle_dir)) == faults


@pytest.mark.parametrize(
    ("holidays_version", "exported_with"),
    [("0.110", "holidays 0.110"), (None, "an unrecorded holidays version")],
    ids=["different version", "no version"],
)
def test_a_different_holiday_calendar_fails_naming_both_digests_and_versions(
    bundle_dir: Path, holidays_version: str | None, exported_with: str
) -> None:
    _seal(
        bundle_dir,
        library_versions=_versions_with_holidays(holidays_version),
        holiday_calendar=_HOLIDAY_CALENDAR_2015_TO_2035 | {"holiday_calendar_sha256": "0" * 64},
    )
    (line,) = verify_bundle.library_faults(bundle_dir)
    installed_digest = _HOLIDAY_CALENDAR_2015_TO_2035["holiday_calendar_sha256"]
    for part in ("0" * 64, installed_digest, exported_with, metadata.version("holidays")):
        assert part in line


@pytest.mark.parametrize(
    ("holiday_calendar", "fault"),
    [
        ({"holiday_calendar_sha256": None}, "must be a string"),
        ({"holiday_calendar_years": None}, "holiday_calendar_years must be"),
        ({"holiday_calendar_years": [2015]}, "holiday_calendar_years must be"),
        ({"holiday_calendar_years": [2035, 2015]}, "holiday_calendar_years must be"),
        ({"holiday_calendar_years": [True, 2035]}, "holiday_calendar_years must be"),
    ],
    ids=["digest not a string", "no years", "one year", "years reversed", "boolean"],
)
def test_a_malformed_holiday_calendar_is_a_fault_not_a_traceback(
    bundle_dir: Path, holiday_calendar: dict[str, object], fault: str
) -> None:
    _seal(bundle_dir, holiday_calendar=_HOLIDAY_CALENDAR_2015_TO_2035 | holiday_calendar)
    (line,) = verify_bundle.library_faults(bundle_dir)
    assert fault in line
