"""Regression test for `_settings_cache_isolation.py`.

Runs a throwaway pytest session holding two tests in a fixed order. The first patches
`DATA_PATH_INTERNAL` and reads `get_settings()`. The second asserts that `get_settings()` no longer
returns the patched path. The session runs in a subprocess so that its two tests share one
`get_settings()` cache, as two tests in one pytest-xdist worker do, and so that the
cache-clearing fixture of the outer session cannot touch the subprocess's cache.
"""

import shutil
from pathlib import Path

import pytest

# `pytester` is a builtin plugin that pytest does not load by default. Loading it in this module
# keeps its extra command-line options out of every other test module.
pytest_plugins = ["pytester"]

_LEAKY_TESTS = """
from contracts.settings import get_settings

PATCHED = "/patched/data/path/internal"


def test_1_patches_settings(monkeypatch):
    monkeypatch.setenv("DATA_PATH_INTERNAL", PATCHED)
    assert get_settings().data_path_internal == PATCHED


def test_2_reads_real_settings():
    assert get_settings().data_path_internal != PATCHED
"""


@pytest.mark.parametrize(
    ("load_plugin", "expected_failures"),
    [(False, 1), (True, 0)],
    ids=["without_plugin_leaks", "with_plugin_isolated"],
)
def test_patched_settings_do_not_leak_into_the_next_test(
    pytester: pytest.Pytester, load_plugin: bool, expected_failures: int
) -> None:
    """Without the plugin the second test reads the patched path; with the plugin it does not."""
    shutil.copy(Path(__file__).parent / "_settings_cache_isolation.py", pytester.path)
    pytester.makepyfile(test_leak=_LEAKY_TESTS)
    plugin_args = ["-p", "_settings_cache_isolation"] if load_plugin else []
    result = pytester.runpytest_subprocess("-p", "no:xdist", *plugin_args)
    result.assert_outcomes(passed=2 - expected_failures, failed=expected_failures)


def test_plugin_is_loaded_for_the_whole_suite(pytestconfig: pytest.Config) -> None:
    """`addopts` loads the plugin, so its fixture applies to every test in the repo."""
    assert pytestconfig.pluginmanager.hasplugin("_settings_cache_isolation")
