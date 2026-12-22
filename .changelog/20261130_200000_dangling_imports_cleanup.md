# Remove code that imports what no longer exists; the test suite runs again

A static check of every import found 40 that name something fracton no longer defines. On main, `pytest tests/` ran
zero tests: it stopped at 7 collection errors, all from those imports.

## Removed (dead since an earlier change, each unable to import)
- **Tests of the v1 storage API, removed in v2.** `fracton.storage` raises ImportError for `KronosMemory`, and the
  v1 code is archived in `storage/legacy/v1_rag/`:
  - `tests/test_kronos_memory.py`
  - `tests/storage/test_kronos_memory.py`
  - `tests/test_enhanced_metrics.py`
  - `tests/test_foundations_integration.py`
  - `tests/test_gpu_performance.py`
  - `tests/test_kronos_integration_complete.py`
- `tests/storage/test_end_to_end_cli.py`: imports `cli_avatar` from a sibling repository that is no longer
  maintained.
- `examples/kronos_demo.py`: v1 only.
- `examples/mobius_substrate_demo.py` and `examples/mobius_thermodynamics_demo.py`: they import `fracton.mobius.*`,
  which moved out of fracton with the physics simulations (see the README's repository scope).

## Fixed
- `fracton/examples/__init__.py` and `gaia_integration.py`:
  - `fracton.detect_patterns` → `fracton.lang.primitives.detect_patterns` (it is not exported at the top level);
  - the call to the removed `fracton.get_runtime_stats()` is replaced by printing `fracton.__version__`.
- `examples/pac_native_demo.py`: `fracton.create_physics_engine` → `fracton.core.create_physics_engine` (the
  top-level name forwards with a DeprecationWarning).
- `fracton/storage/__init__.py`: the module docstring described v1 (`KronosMemory`, `KronosBackend`). It now
  describes v2 with a `KronosGraph` example, which was run.

## Verified
- The full suite, with a 60 s per-test timeout, on main and on this branch, same environment:
  - **Main:** 44 failed, 800 passed, 47 skipped, 60 errors. The 7 collection errors are among the 60, and
    `pytest tests/` without `--continue-on-collection-errors` runs nothing.
  - **This branch:** 44 failed, 800 passed, 47 skipped, 53 errors, with no collection errors.
  - No test changed state; the 7 removed files account for the difference.

## Found, not fixed here (the remaining failures on main)
- 25 tests pass `documentation_depth=` to `KronosNode`, which no longer takes it (`tests/storage/test_kronos_v2_*`).
- 3 call `KronosGraph.to_dict`, which no longer exists.
- 9 hit the 60 s timeout. They hang with no CPU, so they are probably waiting on a network service.
- 7 expect a `ValueError` that is no longer raised.
- 18 need ChromaDB and 17 need `pytest-benchmark` (optional dependencies, not installed in this run).
- `pytest.ini` uses a `[tool:pytest]` header, which pytest ignores in a `pytest.ini` file. Its markers and addopts
  have never applied.
- `examples/chatbot/` (wired into `docker-compose.yml` and `DOCKER.md`) is built on v1 `KronosMemory` and cannot
  run. Port to `KronosGraph`, or retire.
