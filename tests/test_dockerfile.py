"""Tests that the `Dockerfile` and the build script agree on where the bundles live."""

import re
from pathlib import Path
from typing import Final

_REPO: Final[Path] = Path(__file__).resolve().parents[1]


def test_bundles_path_env_matches_the_copy_destination() -> None:
    dockerfile = (_REPO / "Dockerfile").read_text()
    copy = re.search(r"^COPY --from=bundles .* (\S+)$", dockerfile, re.MULTILINE)
    env = re.search(r"^ENV BUNDLES_PATH=(\S+)$", dockerfile, re.MULTILINE)
    assert copy is not None
    assert env is not None
    assert copy.group(1).rstrip("/") == env.group(1).rstrip("/")
    script = (_REPO / "scripts" / "deploy" / "build_and_verify_image.sh").read_text()
    assert f'"{env.group(1).rstrip("/")}/${{ENTRY}}"' in script
