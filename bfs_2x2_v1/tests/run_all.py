"""Minimal test runner (no pytest in the shared venv). Writes reports/test_results.json."""
import importlib
import json
import sys
import time
import traceback
from pathlib import Path
EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXPERIMENT_ROOT), str(EXPERIMENT_ROOT.parent)]
import tests.helpers  # noqa: F401  (sets CPU-only environment first)

MODULES: tuple[str, ...] = ('test_contract', 'test_semantics', 'test_feedback_gradient', 'test_corruption',
                            'test_recovery_plan', 'test_runtime')
BASIC = {
    'test_contract': ('test_contract_only_two_factors_change', 'test_capacity_changes_only_backbone',
                     'test_parameter_inventory_and_initialization_identical_within_capacity'),
    'test_semantics': ('test_phase5_self_test_cases',),
    'test_runtime': ('test_gpu_requires_matching_approval', 'test_output_dirs_are_stage_scoped',
                     'test_formal_train_needs_approval'),
}


def main() -> int:
    basic = sys.argv[1:] == ['--basic']
    selected = list(BASIC) if basic else sys.argv[1:] or list(MODULES)
    results = []
    for name in selected:
        module = importlib.import_module(f'tests.{name}')
        for attr in BASIC[name] if basic else sorted(a for a in dir(module) if a.startswith('test_')):
            start = time.time()
            try:
                details = getattr(module, attr)()
                results.append(dict(test=f'{name}.{attr}', status='PASS', seconds=round(time.time()-start, 2), details=details))
                print(f'PASS {name}.{attr} ({time.time()-start:.1f}s)', flush=True)
            except Exception:
                results.append(dict(test=f'{name}.{attr}', status='FAIL', seconds=round(time.time()-start, 2), error=traceback.format_exc()))
                print(f'FAIL {name}.{attr}\n{traceback.format_exc()}', flush=True)
    failed = [r for r in results if r['status'] != 'PASS']
    out = EXPERIMENT_ROOT/'reports'/('test_results.json' if not sys.argv[1:] else 'test_results_partial.json')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(passed=len(results)-len(failed), failed=len(failed), results=results), indent=2, default=str))
    print(f'{len(results)-len(failed)} passed, {len(failed)} failed', flush=True)
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
