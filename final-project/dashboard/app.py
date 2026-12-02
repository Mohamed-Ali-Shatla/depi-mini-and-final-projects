"""Thin Streamlit entrypoint for `streamlit run app.py`."""

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from review_dashboard.ui import run_app  # noqa: E402

if __name__ == "__main__":
    run_app()
