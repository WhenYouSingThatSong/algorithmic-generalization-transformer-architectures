import sys
from pathlib import Path

EXPERIMENT_ROOT: Path = Path(__file__).resolve().parents[1]
for folder in ('data', 'models', 'scripts'):
    sys.path.insert(0, str(EXPERIMENT_ROOT / folder))
