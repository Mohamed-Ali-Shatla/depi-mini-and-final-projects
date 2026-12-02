# Egyptian App Market — Competitive Review Intelligence Dashboard

An Arabic (RTL) interactive Streamlit dashboard and standalone offline HTML report generator for analyzing customer reviews across **5 domains** and **16 Egyptian apps** (`model_output.csv`, 63,204 reviews up to `2026-09-29`).

## Project Structure

```text
.
├── .streamlit/config.toml        # Editorial light theme configuration
├── app.py                        # Thin Streamlit entrypoint (`streamlit run app.py`)
├── dashboard/app.py              # Compatibility shim (`streamlit run dashboard/app.py`)
├── data/processed/               # Generated Parquet cache (`reviews.parquet`)
├── scripts/build_processed.py    # Reproducible script to build Parquet from raw CSV
├── src/review_dashboard/
│   ├── config.py                 # Paths, thresholds, palette, labels, GENERIC_TOPICS
│   ├── data.py                   # Loading, cleaning, low-info flagging, Parquet fallback
│   ├── metrics.py                # Single source of truth for KPIs, pivots, insights, gaps
│   ├── charts.py                 # Pure Plotly figure builders (no Streamlit calls)
│   ├── styles.py                 # Editorial RTL CSS & isolated right-sidebar styling
│   ├── ui.py                     # Streamlit layout, filters, and lazy export trigger
│   └── report_export.py          # Offline-ready RTL HTML report builder (HTML-escaped)
├── tests/                        # pytest + Streamlit AppTest suite
├── pyproject.toml                # pytest configuration
├── requirements.txt              # Pinned compatible dependencies
├── model_output.csv              # Raw review-level dataset (do not modify)
├── competitive_output.csv        # Reference sector aggregation (regression baseline)
└── gaps_summary.csv              # Legacy static gaps file (regression reference only)
```

## Setup & Running

- **Python**: `>= 3.10` (verified on Python 3.14, Streamlit 1.68.0, pandas 2.3.3, plotly 7.0.0).
- Install dependencies:

```bash
pip install -r requirements.txt
```

- (Optional, recommended for faster startup) Build the optimized Parquet cache:

```bash
python scripts/build_processed.py
```

- Run the dashboard:

```bash
streamlit run app.py
```

- Override data directory via environment variable if raw CSVs are stored elsewhere:

```bash
set REVIEWS_DATA_DIR=C:\path\to\csvs
streamlit run app.py
```

## Analytical Methodology & Thresholds

- **Metrics**:
  - `complaint_pct = (Negative / total_reviews) * 100`
  - `praise_pct = (Positive / total_reviews) * 100`
  - `complaint_pct + praise_pct` may not equal `100%` because `Neutral` (3-star) reviews are retained in the denominator.
  - `net_sentiment = praise_pct - complaint_pct`
- **Common Overlapping Window (Default)**: Computed dynamically per domain as `max(min_date per app) -> min(max_date per app)` so cross-app comparisons are evaluated over the same calendar period. When a wider window is selected, a coverage warning is displayed.
- **Weighted Insights**: Sector-level insight cards compute app-level metrics directly from row-level data (matching KPI cards) and topic-level averages weighted by review counts, excluding cells with `n < MIN_N_HEATMAP`.
- **Small-Sample Protection**:
  - `MIN_N_HEATMAP = 30`: Heatmap cells with fewer than 30 reviews are masked as `—` with Wilson 95% confidence intervals shown in tooltips.
  - `MIN_N_KPI_BADGE = 100`: Displays a `"عينة صغيرة"` badge on the KPI card when total reviews `< 100`.
  - `MIN_N_TREND_MONTH = 10`: Flags low-volume and partial months on the monthly trend chart; months with zero reviews appear as gaps (not interpolated).
- **Dynamic Competitive Gaps**:
  - `MIN_N_GAP = 100`, `MIN_GAP_POINTS = 10.0`.
  - For each topic with at least 2 apps meeting `MIN_N_GAP`, `gap_size = net_best - net_worst`, comparing like-for-like metrics (`complaint%` and `praise%` for both sides) and updating dynamically with all filters.
- **Low-Information Filter (`is_low_information`)**:
  - Flags reviews with `< 4` Arabic/Latin letters, letter-to-non-whitespace ratio `< 0.5`, or exact duplicates of short generic praise phrases (`<= 20` chars, `Positive`) appearing `> 20` times for the same app. Enabled by default; disabling it reproduces `competitive_output.csv` exactly.
- **Generic Topics (`GENERIC_TOPICS`)**: Top-5 problem chart excludes broad catch-all buckets by default so actionable issues surface first, while reporting the share of complaints in generic buckets.

## Offline HTML Export

Clicking **«تجهيز تقرير HTML للتنزيل»** in the sidebar lazily generates a self-contained RTL HTML file embedding `Plotly.js` inline so all interactive charts work 100% offline. Typography falls back gracefully to system Arabic fonts (`Segoe UI`, `Tahoma`, `Arial`) when offline.

## Running Tests

```bash
python -m pytest
```
