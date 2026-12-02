"""Generate optimized Parquet cache in data/processed/ from raw model_output.csv."""

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from review_dashboard.config import PROCESSED_DIR, PROCESSED_PARQUET, get_data_dir  # noqa: E402
from review_dashboard.data import load_reviews  # noqa: E402


def main() -> None:
    t0 = time.perf_counter()
    data_dir = get_data_dir()
    df = load_reviews(data_dir=data_dir, prefer_parquet=False)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROCESSED_PARQUET, index=False, compression="snappy")
    elapsed = time.perf_counter() - t0
    size_mb = PROCESSED_PARQUET.stat().st_size / (1024 * 1024)
    print(
        f"Built {PROCESSED_PARQUET} ({len(df):,} rows, {size_mb:.2f} MB) in {elapsed:.3f}s"
    )


if __name__ == "__main__":
    main()
