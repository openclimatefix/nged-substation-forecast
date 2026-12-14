"""Tests of `scripts/deploy/verify_bundle.py`, the image build's check of the bundle."""

import hashlib
import importlib.util
import json
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from types import ModuleType

import pytest
from _primary_substation_nn_v1_bundle_test_data import write_bundle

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


def _installed_versions() -> dict[str, str]:
    """The library versions installed now, with torch's research-side CUDA label."""
    versions = {name: metadata.version(name) for name in ("holidays", "pvlib")}
    return versions | {"torch": metadata.version("torch").split("+")[0] + "+cu130"}


def _seal(
    root: Path,
    *,
    library_versions: dict[str, str] | None = None,
    libraries_not_applicable: list[str] | None = None,
) -> None:
    """Record every file's SHA-256 in the manifest, plus two entries the image does not ship."""
    manifest = json.loads((root / "manifest.json").read_text())
    manifest["library_versions"] = (
        _installed_versions() if library_versions is None else library_versions
    )
    if libraries_not_applicable is not None:
        manifest["libraries_not_applicable"] = libraries_not_applicable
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
    assert verify_bundle.main(bundle_dir) == 0


def test_each_kind_of_fault_is_reported(bundle_dir: Path) -> None:
    (bundle_dir / "primaries.json").unlink()
    (bundle_dir / "extra.json").write_text("{}")
    (bundle_dir / "config.json").write_text((bundle_dir / "config.json").read_text() + " ")
    assert verify_bundle.bundle_faults(bundle_dir) == [
        "missing: primaries.json",
        "not in the manifest: extra.json",
        "SHA-256 differs: config.json",
    ]
    assert verify_bundle.main(bundle_dir) == 1


def test_a_bundle_the_service_cannot_serve_fails_the_check(bundle_dir: Path) -> None:
    config = json.loads((bundle_dir / "config.json").read_text())
    config["components"]["primary_substation_nn_v1"]["trailing_weather_constants"][
        "cams_columns_source"
    ] = "arm replay"
    (bundle_dir / "config.json").write_text(json.dumps(config))
    _seal(bundle_dir)
    assert verify_bundle.bundle_faults(bundle_dir) == []
    result = subprocess.run(
        [sys.executable, str(_SCRIPT), str(bundle_dir)],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert result.returncode != 0
    assert "cams_columns_source" in result.stderr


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
    assert verify_bundle.main(bundle_dir) == 1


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
    assert verify_bundle.main(bundle_dir) == 0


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
    ("not_applicable", "fault"),
    [
        (["torch"], "libraries_not_applicable names torch"),
        (["holidays"], "both recorded and listed"),
    ],
    ids=["torch cannot be skipped", "recorded and listed"],
)
def test_a_contradictory_not_applicable_list_is_a_fault(
    bundle_dir: Path, not_applicable: list[str], fault: str
) -> None:
    _seal(bundle_dir, libraries_not_applicable=not_applicable)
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
