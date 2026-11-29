"""DFS 2x2 free-running experiment core. Importing it puts the read-only DFS modules on sys.path."""
import sys
from pathlib import Path

EXPERIMENT_ROOT: Path = Path(__file__).resolve().parents[1]
REPO_ROOT: Path = EXPERIMENT_ROOT.parent
for _folder in (EXPERIMENT_ROOT / 'models', EXPERIMENT_ROOT / 'data', EXPERIMENT_ROOT, REPO_ROOT):
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))
