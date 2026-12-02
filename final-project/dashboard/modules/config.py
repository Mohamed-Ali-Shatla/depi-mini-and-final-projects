"""Central configuration, constants, thresholds, palette, and paths."""

import os
from pathlib import Path

# Project root resolution: src/review_dashboard/config.py -> ../../
PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent.parent


def get_data_dir() -> Path:
    """Resolve raw CSV data directory via REVIEWS_DATA_DIR, data/processed/, data/raw/, or project root."""
    env_dir = os.environ.get("REVIEWS_DATA_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    for sub in ("data/processed", "data/raw"):
        candidate = PROJECT_ROOT / sub
        if candidate.is_dir() and (candidate / "model_output.csv").exists():
            return candidate
    return PROJECT_ROOT


PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PROCESSED_PARQUET = PROCESSED_DIR / "reviews.parquet"

# Analytical thresholds (documented in README & methodology footer)
MIN_N_HEATMAP: int = 30
MIN_N_GAP: int = 100
MIN_GAP_POINTS: float = 10.0
MIN_N_KPI_BADGE: int = 100
MIN_N_TREND_MONTH: int = 10

# Net Sentiment assessment thresholds (praise_pct - complaint_pct)
NET_SENTIMENT_EXCELLENT: float = 50.0
NET_SENTIMENT_GOOD: float = 20.0
NET_SENTIMENT_WEAK: float = 0.0

# Low-information / spam filter thresholds
LOW_INFO_MIN_LETTERS: int = 4
LOW_INFO_MIN_LETTER_RATIO: float = 0.5
LOW_INFO_DUP_THRESHOLD: int = 20
LOW_INFO_MAX_DUP_LEN: int = 20

# Executive Editorial BI Palette
PALETTE = {
    "bg": "#F7F6F2",
    "card": "#FFFFFF",
    "sidebar": "#EFECE4",
    "ink": "#182026",
    "muted": "#5C676D",
    "line": "#E2DFD7",
    "teal": "#0F6B5C",
    "terracotta": "#B4491F",
    "navy": "#2D4F8A",
    "amber": "#C98322",
    "slate": "#8C9BA5",
}

DOMAIN_LABELS_AR = {
    "Banking": "الخدمات المصرفية (Banking)",
    "E-commerce": "التجارة الإلكترونية (E-commerce)",
    "Payments": "المدفوعات الرقمية (Payments)",
    "Telecom": "الاتصالات (Telecom)",
    "Transport Services": "خدمات النقل (Transport Services)",
}

DATE_PRESET_OPTIONS = [
    "الفترة المشتركة بين شركات القطاع",
    "كل الفترة",
    "آخر 7 أيام",
    "آخر 30 يوم",
    "آخر 90 يوم",
    "آخر سنة",
    "فترة مخصصة",
]

GENERIC_TOPICS: frozenset[str] = frozenset(
    {
        "ملاحظات واستخدام عام",
        "خدمات الدفع والتحويل العامة",
        "تجربة التسوق العامة",
        "خدمات الاتصالات العامة",
        "تجربة النقل والرحلات العامة",
        "الخدمات المصرفية العامة",
    }
)
