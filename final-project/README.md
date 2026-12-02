# Egyptian App Market — Competitive Review Intelligence

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B)
![NLP](https://img.shields.io/badge/NLP-BERTopic%20%26%20Transformers-0F6B5C)
![Dataset](https://img.shields.io/badge/Reviews-63%2C204%20%7C%2016%20Apps%20%7C%205%20Domains-2D4F8A)

An end-to-end NLP and Business Intelligence pipeline for competitive analysis of **63,204 Google Play customer reviews** across **5 major sectors** and **16 leading Egyptian mobile apps** (spanning **July 2023 – September 2026**).

The project transforms raw, noisy Egyptian Arabic and Franco-Arab user feedback into standardized topic classifications, complaint severity levels, cross-competitor gap insights, and an interactive **Arabic (RTL) Streamlit Dashboard** with offline HTML report export.

---

## Covered Sectors & Applications

| Domain | Applications | Total Reviews |
|---|---|---:|
| **Transport Services** | Careem, DiDi, inDrive, Uber | 15,998 |
| **Telecom** | Orange Egypt, Vodafone Egypt, WE | 12,000 |
| **E-commerce** | Amazon, Jumia, Noon | 11,999 |
| **Payments** | Etisalat Cash, Fawry, Instapay | 11,999 |
| **Banking** | Banque Misr, CIB, NBE | 11,208 |
| **Total** | **16 Apps** | **63,204** |

---

## End-to-End Pipeline Architecture

```text
Google Play Store (google-play-scraper)
   │
   ▼  1. Collection (notebooks/1_collection/)
data/raw/raw_data.csv (63,209 reviews)
   │
   ▼  2. Arabic & Franco-Arab Normalization (notebooks/2_normalization/)
data/cleaned/cleaned_a.csv
   │
   ▼  3. Cleaning & Exploratory Data Analysis (notebooks/3_cleaning_eda/)
data/cleaned/cleaned_final.csv (63,204 reviews)
   │
   ▼  4. Topic Modeling & Severity Classification (notebooks/4_model/)
data/processed/model_output.csv (22 topics + High/Medium/Low severity)
   │
   ▼  5. Competitive Gap Analysis (notebooks/5_competitive/)
data/processed/competitive_output.csv & gaps_summary.csv
   │
   ▼  6. Interactive BI & Offline Reporting (dashboard/)
Arabic (RTL) Streamlit + Plotly Dashboard & Self-Contained HTML Export
```

---

## Key Features & Methodology

- **Egyptian Arabic & Franco-Arab Normalization:** Dedicated text normalization handling Egyptian dialect variations, Franco-Arab (`is_franco`) detection, and noise filtering.
- **Multi-Domain Topic Modeling (`BERTopic`):** Contrastive `sentence-transformers` embeddings paired with UMAP dimensionality reduction and HDBSCAN clustering, mapped to **22 standardized, brand-agnostic Arabic business topics**.
- **Hybrid Severity Classification:** Evaluates all **22,208 negative reviews** into **High** (3,845), **Medium** (10,065), and **Low** (8,298) severity tiers while keeping positive and neutral reviews unassigned (`NaN`).
- **Competitive Gap Detection:** Computes per-app and per-topic `complaint_pct`, `praise_pct`, and `net_sentiment` (`praise_pct - complaint_pct`) to surface statistically meaningful competitive advantages and pain points.
- **Interactive Arabic (RTL) Dashboard:** Built with Streamlit and Plotly, featuring:
  - Dynamic **common overlapping date-window** filtering for fair cross-app comparisons.
  - **Small-sample protection** (`MIN_N_HEATMAP = 30`, `MIN_N_GAP = 100`) with Wilson 95% confidence intervals.
  - **Low-information review filtering** (`is_low_information`) to exclude short/spam generic praise.
  - **100% offline HTML report export** embedding `Plotly.js` inline.
  - Full analytical and architectural documentation is available in [`dashboard/README.md`](dashboard/README.md).

---

## Dashboard Preview

### KPI Summary & App Overview
![KPI Summary & App Overview](screenshots/kpi_overview.png)

### Sector Leader & Strengths Card
![Sector Leader & Strengths Card](screenshots/sector_leader.png)

### Top 5 Problems by Severity & Monthly Complaint Trend
![Top 5 Problems by Severity & Monthly Complaint Trend](screenshots/top_problems_and_trend.png)

### Net Sentiment Diagnosis: Strengths vs. Weaknesses
![Net Sentiment Diagnosis: Strengths vs. Weaknesses](screenshots/net_sentiment_diagnosis.png)

### Competitive Net Sentiment Gaps
![Competitive Net Sentiment Gaps](screenshots/competitive_gaps.png)

---

## Quick Start

### 1. Clone the Repository

```bash
git clone <repository-url>
cd "final projet"
```

### 2. Run the Interactive Dashboard

```bash
cd dashboard
python -m venv venv

# Windows
venv\Scripts\activate
# macOS / Linux
# source venv/bin/activate

pip install -r requirements.txt

# Optional (recommended for faster startup): build the Parquet cache
python scripts/build_processed.py

# Launch the dashboard
streamlit run app.py
```

On Windows, you can also launch the dashboard directly using [`dashboard/run_dashboard.bat`](dashboard/run_dashboard.bat).

### 3. Run Dashboard Tests

```bash
cd dashboard
python -m pytest
```

### 4. Re-run the Full NLP & Data Pipeline (Optional)

To execute the data collection, normalization, EDA, or `BERTopic` modeling notebooks from the root directory, install the full pipeline dependencies:

```bash
pip install -r requirements.txt
```

> **Note:** `notebooks/4_model/Habiba_Sameh.ipynb` uses `bertopic`, `sentence-transformers`, and `transformers` and is optimized for GPU acceleration (Google Colab T4/A100).

---

## Repository Structure

```text
.
├── README.md
├── requirements.txt                    # Full pipeline dependencies
├── data/
│   ├── raw/                            # Raw scraped Google Play reviews (overall & per-app)
│   ├── cleaned/                        # Normalized & cleaned datasets
│   └── processed/                      # Model outputs, competitive metrics & gap summaries
├── notebooks/
│   ├── 1_collection/                   # Google Play review scraping
│   ├── 2_normalization/                # Arabic & Franco-Arab text normalization
│   ├── 3_cleaning_eda/                 # Cleaning & Exploratory Data Analysis
│   ├── 4_model/                        # BERTopic modeling & hybrid severity classification
│   └── 5_competitive/                  # Competitive benchmarking & gap extraction
├── dashboard/
│   ├── app.py                          # Streamlit entrypoint
│   ├── README.md                       # Detailed dashboard & methodology documentation
│   ├── requirements.txt                # Dashboard-specific dependencies
│   ├── run_dashboard.bat               # Windows one-click launcher
│   ├── scripts/build_processed.py      # Parquet cache builder
│   ├── src/review_dashboard/           # Modular dashboard source package
│   └── tests/                          # pytest + Streamlit AppTest suite
├── docs/
│   └── schema.md                       # Dataset schema specification
└── screenshots/                        # Dashboard preview images
```

---

## Team

| Name | LinkedIn | GitHub |
|---|---|---|
| **Mohamed Ali Shatla** | [LinkedIn](https://www.linkedin.com/in/mohamed-ali-shatla/) | [GitHub](https://github.com/Mohamed-Ali-Shatla) |
| **Salma Mamdouh Abdelfatah Abdelkareem** | [LinkedIn](https://www.linkedin.com/in/salmaa-mamdouh) | [GitHub](https://github.com/Salma-Mamdouh) |
| **Omar Tamer Fawzy** | [LinkedIn](https://www.linkedin.com/in/omar-tamer7777) | [GitHub](https://github.com/omartamer65455) |
| **Habiba Sameh Shoaib** | [LinkedIn](https://www.linkedin.com/in/habiba-sameh-shoaib/) | [GitHub](https://github.com/habibasamehibrahem126-cmyk) |
| **Karim Elawadi** | [LinkedIn](https://www.linkedin.com/in/karim-elawadi/) | [GitHub](https://github.com/karimelawadi) |
