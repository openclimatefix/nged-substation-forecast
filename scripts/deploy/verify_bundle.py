"""Check the bundle inside the production image against its own manifest, then load it.

`build_and_verify_image.sh` pipes this file to `python -I -` inside the built image, with no
network, so the check reads the bundle the image will serve rather than the copy on the host. The
image leaves out the bundle's `fixtures/` folder and its `.pt` weights, which only research's
`reference_check.py` reads, so those entries of the manifest are expected to be absent.

Exits 1 with one line per fault if a file's SHA-256 differs from `manifest.json`, a file the
image needs is missing, the image holds a file the manifest does not list, or an installed
library's version differs from the version research exported the bundle with, unless the
manifest's `libraries_not_applicable` list names `holidays` or `pvlib` as unused by the bundle. A
manifest that records `holiday_calendar_sha256` and `holiday_calendar_years` is checked on the
England bank-holiday calendar instead of the `holidays` version.
The second argument names the component kind the bundle must hold, `primary_substation_nn_v1` or
`solar_farm_nn_v1`, and the script exits 1 if the manifest names another kind. That kind chooses the
loader: `solar_forecaster.bundle.load_bundle` for a Solar farm neural net v1 bundle, and
`substation_demand_forecaster.bundle.load_bundle` followed by `require_servable_bundle` for a
Primary substation neural net v1 bundle. Exits non-zero, with a traceback, if the loader rejects
the bundle.
"""

import hashlib
import json
import sys
from importlib import metadata
from pathlib import Path
from typing import Final

import holidays
from solar_forecaster.bundle import KIND as SOLAR_FARM_NN_V1_KIND
from solar_forecaster.bundle import load_bundle as load_solar_bundle
from substation_demand_forecaster.bundle import KIND as PRIMARY_SUBSTATION_NN_V1_KIND
from substation_demand_forecaster.bundle import load_bundle, require_servable_bundle

NOT_SHIPPED_PREFIX: Final[str] = "fixtures/"
NOT_SHIPPED_SUFFIX: Final[str] = ".pt"

PINNED_LIBRARIES: Final[tuple[str, ...]] = ("holidays", "pvlib")
"""Libraries whose version can change the input columns, so the image's versions are checked.

`holidays` supplies the dates behind the bank-holiday columns, and `pvlib` computes the sun
columns."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bundle_faults(bundle_dir: Path) -> list[str]:
    """Return one line per file of `bundle_dir` that disagrees with its `manifest.json`."""
    expected: dict[str, str] = json.loads((bundle_dir / "manifest.json").read_text())["sha256"]
    shipped = {
        name: digest
        for name, digest in expected.items()
        if not name.startswith(NOT_SHIPPED_PREFIX) and not name.endswith(NOT_SHIPPED_SUFFIX)
    }
    present = {
        str(path.relative_to(bundle_dir))
        for path in bundle_dir.rglob("*")
        if path.is_file() and path.name != "manifest.json"
    }
    faults = [f"missing: {name}" for name in sorted(shipped.keys() - present)]
    faults += [f"not in the manifest: {name}" for name in sorted(present - expected.keys())]
    faults += [
        f"SHA-256 differs: {name}"
        for name in sorted(shipped.keys() & present)
        if _sha256(bundle_dir / name) != shipped[name]
    ]
    return faults


def holiday_calendar_sha256(*, first_year: int, last_year: int) -> str:
    """Return the SHA-256 hex digest of the installed `holidays`' England bank holidays.

    The digest is taken over UTF-8 text holding one ISO date `YYYY-MM-DD` per line, each line
    ending in a newline, sorted ascending, for every GB holiday with `subdiv="ENG"` from
    `first_year` to `last_year` inclusive. Holiday names are left out. This definition must match
    the definition the research repository's bundle export uses exactly, because the image build
    compares this digest with the `holiday_calendar_sha256` that export writes to the manifest.
    """
    dates = sorted(
        holidays.country_holidays("GB", subdiv="ENG", years=range(first_year, last_year + 1))
    )
    return hashlib.sha256("".join(f"{day.isoformat()}\n" for day in dates).encode()).hexdigest()


def _holiday_calendar_faults(
    recorded_digest: object, years: object, recorded_version: str | None, installed_version: str
) -> list[str]:
    """Return the fault, if any, from comparing the manifest's holiday calendar with the image's."""
    if not isinstance(recorded_digest, str):
        return ["holiday_calendar_sha256 must be a string"]
    match years:
        case [int(first), int(last)] if bool not in (type(first), type(last)) and first <= last:
            pass
        case _:
            return ["holiday_calendar_years must be a list of a first and a last year"]
    installed_digest = holiday_calendar_sha256(first_year=first, last_year=last)
    if installed_digest == recorded_digest:
        return []
    exported_with = (
        "an unrecorded holidays version"
        if recorded_version is None
        else f"holidays {recorded_version}"
    )
    fault = (
        f"the England bank-holiday calendar for {first} to {last} differs: holidays "
        f"{installed_version} gives {installed_digest}, the bundle was exported with "
        f"{exported_with}, which gives {recorded_digest}"
    )
    return [fault]


def _base_version(version: str) -> str:
    """Return a version without its local label: `2.15.0+cpu` gives `2.15.0`."""
    return version.split("+", maxsplit=1)[0]


def library_faults(bundle_dir: Path) -> list[str]:
    """Return one line per installed library whose version differs from the bundle's manifest.

    The manifest must record a `torch` version, which is compared without its local label, because
    research's CUDA wheel and the image's CPU wheel of one release differ only in that label.

    Each of `holidays` and `pvlib` must either match the version in `library_versions` exactly, or
    appear in the manifest's `libraries_not_applicable` list, which says the bundle does not use
    that library. A library that is neither recorded nor listed is a fault, so a forgotten version
    is not mistaken for "not applicable". A library that is both recorded and listed is a fault too.

    A manifest that records `holiday_calendar_sha256` and `holiday_calendar_years` is checked on the
    England bank-holiday calendar instead of the `holidays` version. The installed `holidays` may
    differ from the recorded version, or the manifest may record no `holidays` version, as long as
    the installed `holidays` gives the digest the manifest records for those years.
    """
    manifest = json.loads((bundle_dir / "manifest.json").read_text())
    recorded = manifest.get("library_versions", {})
    not_applicable = manifest.get("libraries_not_applicable", [])
    if not isinstance(recorded, dict) or not all(
        isinstance(version, str) for version in recorded.values()
    ):
        return ["library_versions must be an object whose values are version strings"]
    if not isinstance(not_applicable, list):
        return ["libraries_not_applicable must be a list of library names"]
    faults = [
        f"libraries_not_applicable names {name}, which can only be {' or '.join(PINNED_LIBRARIES)}"
        for name in not_applicable
        if name not in PINNED_LIBRARIES
    ]
    if "holiday_calendar_sha256" in manifest and "holidays" in not_applicable:
        faults.append(
            "holiday_calendar_sha256 is recorded and holidays is in libraries_not_applicable"
        )
    for name in PINNED_LIBRARIES:
        if name in not_applicable:
            if name in recorded:
                faults.append(f"{name} is both recorded and listed in libraries_not_applicable")
            continue
        installed = metadata.version(name)
        if name == "holidays" and "holiday_calendar_sha256" in manifest:
            faults += _holiday_calendar_faults(
                recorded_digest=manifest["holiday_calendar_sha256"],
                years=manifest.get("holiday_calendar_years"),
                recorded_version=recorded.get(name),
                installed_version=installed,
            )
        elif name not in recorded:
            faults.append(
                f"the manifest records no {name} version and does not list {name} in "
                "libraries_not_applicable"
            )
        elif installed != recorded[name]:
            faults.append(f"{name} {installed} is installed, the bundle needs {recorded[name]}")
    if "torch" not in recorded:
        faults.append("the manifest records no torch version")
    else:
        installed = _base_version(metadata.version("torch"))
        if installed != _base_version(recorded["torch"]):
            faults.append(f"torch {installed} is installed, the bundle needs {recorded['torch']}")
    return faults


def kind_faults(bundle_dir: Path, expected_kind: str) -> list[str]:
    """Return the fault, if any, when the manifest's component kind is not `expected_kind`.

    The build script names the kind each image path must hold, so a demand bundle passed as the
    solar bundle, or the reverse, fails here rather than shipping under a tag that names the
    releases the wrong way round.
    """
    manifest = json.loads((bundle_dir / "manifest.json").read_text())
    kinds = sorted(
        str(component.get("kind")) for component in manifest.get("components", {}).values()
    )
    if kinds == [expected_kind]:
        return []
    return [f"the bundle's component kind is {kinds}, but this path must hold {expected_kind!r}"]


def main(bundle_dir: Path, expected_kind: str) -> int:
    """Print the bundle's faults and return 1 if it has any, otherwise load it and return 0."""
    if expected_kind not in (PRIMARY_SUBSTATION_NN_V1_KIND, SOLAR_FARM_NN_V1_KIND):
        print(f"  [FAIL] no loader for the kind {expected_kind!r}", file=sys.stderr)
        return 1
    faults = (
        kind_faults(bundle_dir, expected_kind)
        + bundle_faults(bundle_dir)
        + library_faults(bundle_dir)
    )
    for fault in faults:
        print(f"  [FAIL] {fault}", file=sys.stderr)
    if faults:
        return 1
    if expected_kind == SOLAR_FARM_NN_V1_KIND:
        solar = load_solar_bundle(bundle_dir)
        print(
            f"  {solar.farms.height} solar farms, {len(solar.weather_to_power.seeds)}"
            f" weather_to_power seeds, {len(solar.calibrator.seeds)} calibrator seeds,"
            " every SHA-256 matches."
        )
        release = solar.release
        print(f"  model_release {release.model_release}, refit month {release.refit_month}")
        print(f"  research commit {release.research_commit}")
        return 0
    bundle = load_bundle(bundle_dir)
    require_servable_bundle(bundle)
    print(f"  {len(bundle.primaries)} Primaries, {len(bundle.seeds)} seeds, every SHA-256 matches.")
    release = bundle.release
    print(f"  model_release {release.model_release}, refit month {release.refit_month}")
    print(f"  research commit {release.research_commit}")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), sys.argv[2]))
