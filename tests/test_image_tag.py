"""Tests of `scripts/deploy/_image_tag.sh`, which derives the image tag from the bundles.

The tests write one bundle per entry of `LIVE_FORECASTERS`, so a registry entry that
`_image_tag.sh` does not read fails them.
"""

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Final

import pytest

from nged_substation_forecast.defs.forecasters import LIVE_FORECASTERS

_SCRIPT: Final[Path] = Path(__file__).resolve().parents[1] / "scripts" / "deploy" / "_image_tag.sh"
_ENTRIES: Final[tuple[str, ...]] = tuple(entry.name for entry in LIVE_FORECASTERS)
_RELEASES: Final[dict[str, int]] = {name: 3 + 4 * index for index, name in enumerate(_ENTRIES)}
"""A distinct `model_release` per entry, so the tag shows which manifests the script read."""

pytestmark = pytest.mark.skipif(shutil.which("jq") is None, reason="needs jq")


def _tag(bundles: Path) -> subprocess.CompletedProcess[str]:
    # The deploy scripts call `image_tag` inside a command substitution under `set -euo pipefail`.
    command = f'set -euo pipefail; source "{_SCRIPT}"; tag="$(image_tag "{bundles}")"; echo "$tag"'
    return subprocess.run(
        ["bash", "-c", command], capture_output=True, text=True, check=False, cwd=_SCRIPT.parent
    )


def _bundles(tmp_path: Path, *, manifests: dict[str, dict]) -> Path:
    """Write one manifest per registry entry under one bundles directory and return it."""
    for name, manifest in manifests.items():
        (tmp_path / name).mkdir(parents=True)
        (tmp_path / name / "manifest.json").write_text(json.dumps(manifest))
    return tmp_path


def _manifests(**overrides: dict) -> dict[str, dict]:
    """Every entry's manifest with its release from `_RELEASES`, except the entries overridden."""
    return {name: {"model_release": release} for name, release in _RELEASES.items()} | overrides


def test_the_tag_names_the_commit_and_every_entrys_release(tmp_path: Path) -> None:
    result = _tag(_bundles(tmp_path, manifests=_manifests()))
    assert result.returncode == 0, result.stderr
    commit, *releases = result.stdout.strip().split("-")
    assert len(commit) == 8
    numbers = [re.fullmatch(r"[a-z]+(\d+)", release) for release in releases]
    assert all(numbers), releases
    assert sorted(int(number[1]) for number in numbers if number) == sorted(_RELEASES.values())


@pytest.mark.parametrize("refitted", _ENTRIES)
def test_a_refit_of_any_bundle_changes_the_tag(tmp_path: Path, refitted: str) -> None:
    first = _tag(_bundles(tmp_path / "first", manifests=_manifests()))
    refit = _manifests(**{refitted: {"model_release": _RELEASES[refitted] + 1}})
    assert _tag(_bundles(tmp_path / "refit", manifests=refit)).stdout != first.stdout


@pytest.mark.parametrize("entry", _ENTRIES)
@pytest.mark.parametrize(
    "manifest", [{}, {"model_release": "3"}], ids=["no model_release", "malformed model_release"]
)
def test_a_manifest_without_a_release_exits_2_rather_than_printing_a_tag(
    tmp_path: Path, entry: str, manifest: dict
) -> None:
    result = _tag(_bundles(tmp_path, manifests=_manifests(**{entry: manifest})))
    assert result.returncode == 2
    assert result.stdout == ""


@pytest.mark.parametrize("entry", _ENTRIES)
def test_a_missing_manifest_exits_2(tmp_path: Path, entry: str) -> None:
    bundles = _bundles(tmp_path, manifests=_manifests())
    (bundles / entry / "manifest.json").unlink()
    result = _tag(bundles)
    assert result.returncode == 2
    assert result.stdout == ""
