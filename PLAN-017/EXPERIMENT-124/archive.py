"""Compatibility entry for the original GPU 6 runner."""
from pathlib import Path
import runpy

if __name__ == '__main__':
    runpy.run_path(str(Path(__file__).with_name("ledger.py")),run_name="__main__")
