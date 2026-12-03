"""Clear the `get_settings()` cache before and after every test in the repo.

`contracts.settings.get_settings` is a process-global `lru_cache`. A test that patches a settings
variable such as `DATA_PATH_INTERNAL` with `monkeypatch.setenv`, then calls `get_settings()`, caches
a `Settings` built from the patched environment. Monkeypatch restores the environment at teardown,
but not the cache. Without this plugin, a later test in the same pytest-xdist worker would read the
temporary paths from the cached `Settings` instead of the real paths.

The fixture lives in a plugin loaded by `-p _settings_cache_isolation` in `addopts`, rather than in
the root `conftest.py`, so that `tests/test_settings_cache_isolation.py` can load the same plugin
into a throwaway pytest run and prove the leak is closed. A fixture registered by a plugin applies
to every test, in `tests/` and in each `packages/*/tests` suite alike.
"""

from collections.abc import Iterator

import pytest


@pytest.fixture(autouse=True)
def _clear_settings_cache() -> Iterator[None]:
    """Clear the `get_settings()` cache before the test runs, and again after its teardown.

    The clear after teardown matters as much as the clear before. A module-scoped fixture of the
    next test module is set up before this function-scoped fixture, so only the clear after the
    previous test keeps a patched `Settings` out of that module-scoped fixture.
    """
    # Imported here, not at module level, because `-p` loads this plugin before pytest-cov starts
    # measuring. A module-level import would leave the body of `contracts/settings.py` unmeasured
    # in a `--cov` run.
    from contracts.settings import get_settings

    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
