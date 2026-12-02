"""Data loading, low-information filtering, validation, and caching."""

import logging
from pathlib import Path
import pandas as pd

from .config import (
    LOW_INFO_DUP_THRESHOLD,
    LOW_INFO_MAX_DUP_LEN,
    LOW_INFO_MIN_LETTER_RATIO,
    LOW_INFO_MIN_LETTERS,
    PROCESSED_PARQUET,
    get_data_dir,
)

logger = logging.getLogger(__name__)

REQUIRED_MODEL_COLS = [
    "review_id",
    "app_name",
    "domain",
    "rating",
    "date",
    "review_text",
    "review_type",
    "normalized_text",
    "topic_label",
    "severity",
]

RUNTIME_DROP_COLS = ["normalized_text"]


def is_low_information(df: pd.DataFrame) -> pd.Series:
    """Flag low-information/spam reviews using a transparent, deterministic rule.

    A review is flagged as low-information if ANY of the following holds:
    1. Fewer than `LOW_INFO_MIN_LETTERS` (4) alphabetic/Arabic letters after normalization.
    2. Ratio of letters to non-whitespace characters is below `LOW_INFO_MIN_LETTER_RATIO` (0.5).
    3. Exact duplicate of a short generic praise phrase (`<= 20` chars, `Positive` review)
       appearing more than `LOW_INFO_DUP_THRESHOLD` (20) times for the same app.
    """
    text_col = "normalized_text" if "normalized_text" in df.columns else "review_text"
    txt = df[text_col].fillna("").astype(str)

    letters = txt.str.findall(r"[A-Za-z\u0621-\u064A]").str.len()
    non_space_len = txt.str.replace(r"\s+", "", regex=True).str.len().clip(lower=1)
    ratio = letters / non_space_len

    short_or_symbol = (letters < LOW_INFO_MIN_LETTERS) | (ratio < LOW_INFO_MIN_LETTER_RATIO)

    # Identify repeated short generic praise phrases per app
    is_pos = df["review_type"].astype(str) == "Positive"
    is_short_phrase = txt.str.len() <= LOW_INFO_MAX_DUP_LEN
    pos_short = df.loc[is_pos & is_short_phrase, ["app_name", text_col]]
    if pos_short.empty:
        is_dup_praise = pd.Series(False, index=df.index)
    else:
        pair_counts = pos_short.groupby(["app_name", text_col], observed=True).size()
        dup_pairs = pair_counts[pair_counts > LOW_INFO_DUP_THRESHOLD].index
        idx_pairs = pd.MultiIndex.from_arrays([df["app_name"].astype(str), txt])
        is_dup_praise = pd.Series(idx_pairs.isin(dup_pairs), index=df.index) & is_pos

    return (short_or_symbol | is_dup_praise).astype(bool)


def prepare_reviews_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean, enrich with vectorized flags, and optimize memory dtypes."""
    df = raw_df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    invalid_dates = int(df["date"].isna().sum())
    if invalid_dates > 0:
        logger.warning("Dropped %d rows with invalid dates.", invalid_dates)
        df = df.dropna(subset=["date"]).copy()

    df["severity"] = df["severity"].fillna("غير محدد").astype(str)
    df["is_low_info"] = is_low_information(df)
    df["is_neg"] = df["review_type"].astype(str) == "Negative"
    df["is_pos"] = df["review_type"].astype(str) == "Positive"
    df["is_neu"] = df["review_type"].astype(str) == "Neutral"
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce").fillna(0).astype("int8")

    # Drop heavy text normalization columns not needed at runtime
    drop_cols = [c for c in RUNTIME_DROP_COLS if c in df.columns]
    if drop_cols:
        df = df.drop(columns=drop_cols)

    for cat_col in ["app_name", "domain", "review_type", "topic_label", "severity"]:
        if cat_col in df.columns:
            df[cat_col] = df[cat_col].astype("category")

    return df


def _resolve_file(filename: str, data_dir: Path) -> Path:
    path = data_dir / filename
    if not path.exists():
        raise FileNotFoundError(
            f"تعذر العثور على ملف البيانات المطلوب: {path} | "
            f"Required data file not found: {path}"
        )
    return path


def load_reviews(
    data_dir: Path | None = None,
    parquet_path: Path | None = None,
    prefer_parquet: bool = True,
) -> pd.DataFrame:
    """Load reviews from optimized Parquet cache if available, else from model_output.csv."""
    pq = parquet_path or PROCESSED_PARQUET
    if prefer_parquet and pq.exists():
        try:
            df = pd.read_parquet(pq)
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            return df
        except Exception as exc:
            logger.warning("Failed to read parquet cache (%s); falling back to CSV.", exc)

    resolved_dir = data_dir or get_data_dir()
    csv_path = _resolve_file("model_output.csv", resolved_dir)
    raw_df = pd.read_csv(csv_path, usecols=REQUIRED_MODEL_COLS)
    return prepare_reviews_dataframe(raw_df)


def load_competitive_reference(data_dir: Path | None = None) -> pd.DataFrame:
    """Load competitive_output.csv (used as regression reference)."""
    resolved_dir = data_dir or get_data_dir()
    csv_path = _resolve_file("competitive_output.csv", resolved_dir)
    return pd.read_csv(csv_path)


def load_gaps_reference(data_dir: Path | None = None) -> pd.DataFrame:
    """Load gaps_summary.csv (used as regression reference)."""
    resolved_dir = data_dir or get_data_dir()
    csv_path = _resolve_file("gaps_summary.csv", resolved_dir)
    return pd.read_csv(csv_path)
