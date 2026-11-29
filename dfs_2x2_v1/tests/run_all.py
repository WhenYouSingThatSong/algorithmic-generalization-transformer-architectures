"""Run every DFS test (previous-phase tests and the free-running core tests); writes reports/test_results.json."""
import importlib
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List

TESTS_DIR: Path = Path(__file__).resolve().parent
EXPERIMENT_ROOT: Path = TESTS_DIR.parent
sys.path[:0] = [str(TESTS_DIR), str(EXPERIMENT_ROOT)]
import core_helpers  # noqa: E402,F401  (CPU-only environment first)
import conftest  # noqa: E402,F401  (adds data/models/scripts for the previous-phase tests)


def collect(patterns: List[str]) -> List[str]:
    names = sorted(p.stem for p in TESTS_DIR.glob('test_*.py'))
    return [n for n in names if not patterns or any(p in n for p in patterns)]


def main() -> int:
    results: List[Dict[str, Any]] = []
    for name in collect(sys.argv[1:]):
        module = importlib.import_module(name)
        for attr in sorted(a for a in dir(module) if a.startswith('test_') and callable(getattr(module, a))):
            start = time.time()
            try:
                getattr(module, attr)()
                results.append(dict(test=f'{name}.{attr}', status='PASS', seconds=round(time.time() - start, 2)))
                print(f'PASS {name}.{attr} ({time.time() - start:.1f}s)', flush=True)
            except Exception:
                results.append(dict(test=f'{name}.{attr}', status='FAIL', seconds=round(time.time() - start, 2),
                                    error=traceback.format_exc()))
                print(f'FAIL {name}.{attr}\n{traceback.format_exc()}', flush=True)
    failed = [r for r in results if r['status'] != 'PASS']
    out = EXPERIMENT_ROOT / 'reports' / ('test_results.json' if not sys.argv[1:] else 'test_results_partial.json')
    out.write_text(json.dumps(dict(passed=len(results) - len(failed), failed=len(failed), results=results), indent=1))
    print(f'{len(results) - len(failed)} passed, {len(failed)} failed', flush=True)
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
