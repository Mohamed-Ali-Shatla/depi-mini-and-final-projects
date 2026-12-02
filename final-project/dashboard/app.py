"""Self-contained entrypoint for `streamlit run dashboard/app.py`."""

import sys
from pathlib import Path

DASHBOARD_DIR = Path(__file__).resolve().parent
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

from modules.ui import run_app  # noqa: E402

if __name__ == "__main__":
    run_app()
