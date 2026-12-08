"""Make the scripts in utils/ importable from the tests.

Layout:
    <project root>/
    |- utils/   load_kienstock.py, process_kienstock.py
    |- tests/   conftest.py (this file), test_*.py
"""
import sys
from pathlib import Path

UTILS = Path(__file__).resolve().parent.parent / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))
