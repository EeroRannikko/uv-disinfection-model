"""Location of the project's data/ directory.

Resolved from this file rather than the working directory, so the default
paths work both from the repo root (pytest) and from notebooks/.
Assumes the src/ layout with an editable install (pip install -e .).
"""
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
