"""Tests of `scripts/deploy/_image_tag.sh`, which derives the image tag from both bundles."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "deploy" / "_image_tag.sh"

pytestmark = pytest.mark.skipif(shutil.which("jq") is None, reason="needs jq")


def _tag(demand: Path, solar: Path) -> subprocess.CompletedProcess[str]:
    # The deploy scripts call `image_tag` inside a command substitution under `set -euo pipefail`.
    command = (
        f'set -euo pipefail; source "{_SCRIPT}"; tag="$(image_tag "{demand}" "{solar}")";'
        ' echo "$tag"'
    )
    return subprocess.run(
        ["bash", "-c", command], capture_output=True, text=True, check=False, cwd=_SCRIPT.parent
    )


def _bundles(tmp_path: Path, *, demand: dict, solar: dict) -> tuple[Path, Path]:
    """Write the two bundles' manifests and return their directories."""
    paths = (tmp_path / "demand", tmp_path / "solar")
    for path, manifest in zip(paths, (demand, solar), strict=True):
        path.mkdir()
        (path / "manifest.json").write_text(json.dumps(manifest))
    return paths


def test_the_tag_names_the_commit_and_both_releases(tmp_path: Path) -> None:
    result = _tag(*_bundles(tmp_path, demand={"model_release": 3}, solar={"model_release": 7}))
    assert result.returncode == 0, result.stderr
    commit, demand, solar = result.stdout.strip().split("-")
    assert len(commit) == 8
    assert (demand, solar) == ("d3", "s7")


def test_a_refit_of_either_bundle_changes_the_tag(tmp_path: Path) -> None:
    tags = set()
    for name, demand, solar in (("first", 3, 7), ("demand_refit", 4, 7), ("solar_refit", 3, 8)):
        (tmp_path / name).mkdir()
        bundles = _bundles(
            tmp_path / name, demand={"model_release": demand}, solar={"model_release": solar}
        )
        tags.add(_tag(*bundles).stdout)
    assert len(tags) == 3


@pytest.mark.parametrize(
    ("demand", "solar"),
    [
        ({}, {"model_release": 7}),
        ({"model_release": 3}, {}),
        ({"model_release": "3"}, {"model_release": 7}),
    ],
    ids=["no demand model_release", "no solar model_release", "malformed model_release"],
)
def test_a_manifest_without_a_release_exits_2_rather_than_printing_a_tag(
    tmp_path: Path, demand: dict, solar: dict
) -> None:
    result = _tag(*_bundles(tmp_path, demand=demand, solar=solar))
    assert result.returncode == 2
    assert result.stdout == ""


def test_a_missing_manifest_exits_2(tmp_path: Path) -> None:
    demand, solar = _bundles(tmp_path, demand={"model_release": 3}, solar={"model_release": 7})
    (solar / "manifest.json").unlink()
    result = _tag(demand, solar)
    assert result.returncode == 2
    assert result.stdout == ""
