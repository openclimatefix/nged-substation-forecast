"""Tests of `scripts/deploy/build_and_verify_image.sh`, run against stub `docker` and `uname`."""

import json
import os
import re
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest

from nged_substation_forecast.defs.forecasters import LIVE_FORECASTERS

_REPO: Final[Path] = Path(__file__).resolve().parents[1]
_SCRIPTS: Final[Path] = _REPO / "scripts" / "deploy"
_SCRIPT: Final[Path] = _SCRIPTS / "build_and_verify_image.sh"

pytestmark = pytest.mark.skipif(
    shutil.which("jq") is None or shutil.which("rsync") is None, reason="needs jq and rsync"
)

_STUB_DOCKER: Final[str] = """#!/usr/bin/env bash
echo "docker $*" >> "$STUB_LOG"
if [[ "$1" == build ]]; then
  for arg in "$@"; do
    if [[ "$arg" == bundles=* ]]; then
      (cd "${arg#bundles=}" && find . | sort) > "$STUB_TREE"
      [[ -f "${arg#bundles=}/solar_farm/linked.json" \
        && ! -L "${arg#bundles=}/solar_farm/linked.json" ]] && touch "$STUB_LINK_IS_FILE"
    fi
  done
elif [[ "$1" == run && " $* " == *" -I - "* ]]; then
  cat > /dev/null
  exit "${STUB_VERIFY_EXIT:-0}"
elif [[ "$1" == run ]]; then
  exit 0
elif [[ "$1" == image ]]; then
  echo 1048576
fi
"""


@dataclass(frozen=True)
class _Run:
    returncode: int
    log: str
    tree: str
    link_staged_as_file: bool
    leftover_staging_dirs: list[Path]


def _run(tmp_path: Path, *, extra_args: Sequence[str] = (), verify_exit: int = 0) -> _Run:
    """Run the build script with stub `docker` and `uname` on the PATH."""
    stubs = tmp_path / "stubs"
    stubs.mkdir()
    (stubs / "docker").write_text(_STUB_DOCKER)
    (stubs / "uname").write_text("#!/usr/bin/env bash\necho aarch64\n")
    for stub in stubs.iterdir():
        stub.chmod(0o755)

    real = tmp_path / "real"
    (real / "ps" / "components" / "c").mkdir(parents=True)
    (real / "ps" / "fixtures").mkdir()
    (real / "sf").mkdir()
    (real / "ps" / "manifest.json").write_text(json.dumps({"model_release": 3}))
    (real / "ps" / "components" / "c" / "weights.pt").write_text("w")
    (real / "ps" / "components" / "c" / "weights.safetensors").write_text("s")
    (real / "ps" / "fixtures" / "golden.json").write_text("f")
    (real / "sf" / "manifest.json").write_text(json.dumps({"model_release": 7}))
    (real / "target.json").write_text("t")
    (real / "sf" / "linked.json").symlink_to(real / "target.json")
    bundles = tmp_path / "bundles"
    bundles.mkdir()
    (bundles / "primary_substation").symlink_to(real / "ps")
    (bundles / "solar_farm").symlink_to(real / "sf")

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    log, tree, link_marker = scratch / "log", scratch / "tree", scratch / "link_is_file"
    environment = os.environ | {
        "PATH": f"{stubs}:{os.environ['PATH']}",
        "TMPDIR": str(scratch),
        "STUB_LOG": str(log),
        "STUB_TREE": str(tree),
        "STUB_LINK_IS_FILE": str(link_marker),
        "STUB_VERIFY_EXIT": str(verify_exit),
    }
    result = subprocess.run(
        ["bash", str(_SCRIPT), str(bundles), *extra_args],
        capture_output=True,
        text=True,
        check=False,
        cwd=_REPO,
        env=environment,
    )
    return _Run(
        returncode=result.returncode,
        log=log.read_text() if log.exists() else "",
        tree=tree.read_text() if tree.exists() else "",
        link_staged_as_file=link_marker.exists(),
        leftover_staging_dirs=list(scratch.glob("tmp.*")),
    )


def test_the_staged_context_follows_symlinks_and_leaves_out_fixtures_and_weights(
    tmp_path: Path,
) -> None:
    run = _run(tmp_path)
    assert run.returncode == 0
    staged = run.tree.splitlines()
    assert "./primary_substation/manifest.json" in staged
    assert "./solar_farm/manifest.json" in staged
    assert "./primary_substation/components/c/weights.safetensors" in staged
    assert run.link_staged_as_file
    assert not any("fixtures" in path for path in staged)
    assert not any(path.endswith(".pt") for path in staged)


def test_each_entry_is_verified_at_its_own_path(tmp_path: Path) -> None:
    run = _run(tmp_path)
    for entry in ("primary_substation", "solar_farm"):
        assert re.search(rf"-I - /app/bundles/{entry} {entry}$", run.log, re.MULTILINE)


def test_a_failing_bundle_check_exits_1(tmp_path: Path) -> None:
    assert _run(tmp_path, verify_exit=1).returncode == 1


def test_the_staging_directory_is_removed(tmp_path: Path) -> None:
    run = _run(tmp_path)
    assert run.tree != ""
    assert run.leftover_staging_dirs == []


def test_a_second_argument_exits_2(tmp_path: Path) -> None:
    assert _run(tmp_path, extra_args=["extra"]).returncode == 2


def test_the_script_and_the_tag_script_cover_exactly_the_registry_entries() -> None:
    expected = {entry.name for entry in LIVE_FORECASTERS}
    entries = re.search(r"^ENTRIES=\((.*)\)$", _SCRIPT.read_text(), re.MULTILINE)
    assert entries is not None
    assert set(entries.group(1).split()) == expected
    tag_script = (_SCRIPTS / "_image_tag.sh").read_text()
    for name in expected:
        assert name in tag_script
