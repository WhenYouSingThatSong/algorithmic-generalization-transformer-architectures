"""Dependency-free test runner (pytest is unavailable offline on this server)."""
import importlib
import sys
import time
import traceback
from pathlib import Path
from typing import Callable, List, Tuple

TESTS_DIR: Path = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR))
import conftest  # noqa: E402,F401  (adds data/models/scripts to sys.path)


def collect_tests(patterns: List[str]) -> List[Tuple[str, Callable[[], None]]]:
    tests: List[Tuple[str, Callable[[], None]]] = []
    for path in sorted(TESTS_DIR.glob('test_*.py')):
        if patterns and not any(p in path.stem for p in patterns):
            continue
        module = importlib.import_module(path.stem)
        tests += [(f'{path.stem}::{name}', getattr(module, name))
                  for name in dir(module) if name.startswith('test_')]
    return tests


def execute_tests(tests: List[Tuple[str, Callable[[], None]]]) -> int:
    failures: int = 0
    for name, test in tests:
        start: float = time.time()
        try:
            test()
            print(f'PASS {name} ({time.time() - start:.1f}s)', flush=True)
        except Exception:
            failures += 1
            print(f'FAIL {name}\n{traceback.format_exc()}', flush=True)
    print(f'{len(tests) - failures} passed, {failures} failed', flush=True)
    return failures


if __name__ == '__main__':
    sys.exit(1 if execute_tests(collect_tests(sys.argv[1:])) else 0)
