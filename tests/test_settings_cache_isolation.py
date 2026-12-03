"""Regression test for `_settings_cache_isolation.py`.

Runs a throwaway pytest session in a subprocess, so that its tests share one `get_settings()`
cache, as the tests in one pytest-xdist worker do, and so that the cache-clearing fixture of the
outer session cannot touch the subprocess's cache. The session has three ways for a `Settings`
built from a patched `DATA_PATH_INTERNAL` to reach a test that expects the real path:

- The inner `conftest.py` caches a patched `Settings` at import, before any test runs. Only the
  clear before each test removes that `Settings` from the cache before `test_1_reads_real_settings`.
- `test_2_patches_settings` caches a patched `Settings` with `monkeypatch.setenv`.
- `test_b.py` reads `get_settings()` in a module-scoped fixture. pytest sets that fixture up before
  any function-scoped fixture of `test_3_module_fixture_reads_real_settings`, so only the clear
  after `test_2_patches_settings` keeps the patched `Settings` out of the module-scoped fixture.
"""

import shutil
from pathlib import Path

import pytest

# `pytester` is a builtin plugin that pytest does not load by default. Loading it in this module
# keeps its extra command-line options out of every other test module.
pytest_plugins = ["pytester"]

_PATCHED: str = "/patched/data/path/internal"

_INNER_CONFTEST = f'''
import os

from contracts.settings import get_settings

os.environ["DATA_PATH_INTERNAL"] = "{_PATCHED}"
get_settings()
del os.environ["DATA_PATH_INTERNAL"]
'''

_INNER_TEST_A = f'''
from contracts.settings import get_settings


def test_1_reads_real_settings():
    assert get_settings().data_path_internal != "{_PATCHED}"


def test_2_patches_settings(monkeypatch):
    monkeypatch.setenv("DATA_PATH_INTERNAL", "{_PATCHED}")
    assert get_settings().data_path_internal == "{_PATCHED}"
'''

_INNER_TEST_B = f'''
import pytest
from contracts.settings import get_settings


@pytest.fixture(scope="module")
def data_path_internal():
    return get_settings().data_path_internal


def test_3_module_fixture_reads_real_settings(data_path_internal):
    assert data_path_internal != "{_PATCHED}"
'''


@pytest.mark.parametrize(
    ("load_plugin", "expected_failures"),
    [(False, 2), (True, 0)],
    ids=["without_plugin_leaks", "with_plugin_isolated"],
)
def test_patched_settings_do_not_leak_into_the_next_test(
    pytester: pytest.Pytester, load_plugin: bool, expected_failures: int
) -> None:
    """Without the plugin `test_1` and `test_3` read the patched path; with the plugin neither does."""
    shutil.copy(Path(__file__).parent / "_settings_cache_isolation.py", pytester.path)
    pytester.makeconftest(_INNER_CONFTEST)
    pytester.makepyfile(test_a=_INNER_TEST_A, test_b=_INNER_TEST_B)
    plugin_args = ["-p", "_settings_cache_isolation"] if load_plugin else []
    result = pytester.runpytest_subprocess("-p", "no:xdist", *plugin_args)
    result.assert_outcomes(passed=3 - expected_failures, failed=expected_failures)


def test_plugin_fixture_applies_to_the_whole_suite(request: pytest.FixtureRequest) -> None:
    """`addopts` loads the plugin, so its fixture applies to every test in the repo."""
    assert "_clear_settings_cache" in request.fixturenames
