"""Unit and integration tests for analytical validity, consistency, and edge cases."""

from datetime import date
import numpy as np
import pandas as pd
import pytest

from review_dashboard.config import MIN_GAP_POINTS, MIN_N_GAP, MIN_N_HEATMAP
from review_dashboard.data import load_competitive_reference, load_reviews
from review_dashboard.metrics import (
    classify_net_sentiment,
    compute_app_kpis,
    compute_app_vs_sector_gaps,
    compute_common_window,
    compute_domain_coverage,
    compute_dynamic_gaps,
    compute_heatmap_pivots,
    compute_monthly_trend,
    compute_sector_champion,
    compute_sector_insights,
    compute_sector_metrics,
    compute_sector_sentiment_assessment,
    compute_top_problems,
)


@pytest.fixture(scope="module")
def reviews_df() -> pd.DataFrame:
    return load_reviews(prefer_parquet=True)


@pytest.fixture(scope="module")
def competitive_ref() -> pd.DataFrame:
    return load_competitive_reference()


def test_regression_matches_competitive_output_when_low_info_off(
    reviews_df: pd.DataFrame, competitive_ref: pd.DataFrame
) -> None:
    """1. Regression: with low-info OFF and full range, all 83 cells match competitive_output.csv."""
    recomputed = pd.concat(
        [
            compute_sector_metrics(reviews_df[reviews_df["domain"] == d])
            for d in reviews_df["domain"].astype(str).unique()
        ],
        ignore_index=True,
    )
    merged = competitive_ref.merge(
        recomputed, on=["domain", "app_name", "topic_label"], suffixes=("_ref", "_calc")
    )
    assert len(merged) == len(competitive_ref) == 83
    assert (merged["total_reviews_ref"] == merged["total_reviews_calc"]).all()
    assert np.allclose(merged["complaint_pct_ref"], merged["complaint_pct_calc"], atol=0.05)
    assert np.allclose(merged["praise_pct_ref"], merged["praise_pct_calc"], atol=0.05)


def test_insight_strip_consistency_with_app_kpis(reviews_df: pd.DataFrame) -> None:
    """2. Consistency: weighted insight strip matches app KPIs and argmin/argmax is exact."""
    clean_df = reviews_df[~reviews_df["is_low_info"]]
    for domain in sorted(clean_df["domain"].astype(str).unique()):
        dom_df = clean_df[clean_df["domain"] == domain]
        sector_df = compute_sector_metrics(dom_df)

        for value_col in ["complaint_pct", "praise_pct"]:
            insights = compute_sector_insights(dom_df, sector_df, value_col, min_n=MIN_N_HEATMAP)
            app_stats = insights["app_stats"]

            # Every app's stat in insights must equal compute_app_kpis
            for _, row in app_stats.iterrows():
                app_df = dom_df[dom_df["app_name"] == row["app_name"]]
                kpis = compute_app_kpis(app_df)
                assert row["total_reviews"] == kpis["total_reviews"]
                assert row["complaint_pct"] == kpis["complaint_pct"]
                assert row["praise_pct"] == kpis["praise_pct"]

            # Best performer must be exact argmin (complaints) / argmax (praise)
            expected_best = (
                app_stats.loc[app_stats["complaint_pct"].idxmin(), "app_name"]
                if value_col == "complaint_pct"
                else app_stats.loc[app_stats["praise_pct"].idxmax(), "app_name"]
            )
            assert insights["best_app"] == expected_best


def test_dynamic_gaps_same_metric_and_filter_responsive(reviews_df: pd.DataFrame) -> None:
    """3. Gaps: same-metric net sentiment, >= MIN_GAP_POINTS, >= MIN_N_GAP, never negative, date-responsive."""
    clean_df = reviews_df[~reviews_df["is_low_info"]]
    all_gaps = pd.concat(
        [
            compute_dynamic_gaps(
                compute_sector_metrics(clean_df[clean_df["domain"] == d]),
                min_n_gap=MIN_N_GAP,
                min_gap_points=MIN_GAP_POINTS,
            )
            for d in clean_df["domain"].astype(str).unique()
        ],
        ignore_index=True,
    )
    assert not all_gaps.empty
    assert (all_gaps["gap_size"] >= MIN_GAP_POINTS).all()
    assert (all_gaps["gap_size"] > 0).all()
    assert (all_gaps["best_n"] >= MIN_N_GAP).all()
    assert (all_gaps["worst_n"] >= MIN_N_GAP).all()
    assert np.allclose(all_gaps["gap_size"], all_gaps["best_net"] - all_gaps["worst_net"], atol=0.11)

    # Filter responsiveness: compare Transport Services full vs last 30 days
    ts_full = compute_dynamic_gaps(compute_sector_metrics(clean_df[clean_df["domain"] == "Transport Services"]))
    ts_30d = compute_dynamic_gaps(
        compute_sector_metrics(
            clean_df[
                (clean_df["domain"] == "Transport Services")
                & (clean_df["date"] >= pd.Timestamp("2026-08-31"))
            ]
        )
    )
    assert not ts_full.equals(ts_30d)


def test_common_window_and_coverage_warning(reviews_df: pd.DataFrame) -> None:
    """4. Common window equals max(min_date per app); coverage warning triggers on full range."""
    for domain in sorted(reviews_df["domain"].astype(str).unique()):
        c_start, c_end = compute_common_window(reviews_df, domain)
        dom_df = reviews_df[reviews_df["domain"] == domain]
        expected_start = dom_df.groupby("app_name", observed=True)["date"].min().max().date()
        assert c_start == expected_start

        _, covered_common = compute_domain_coverage(reviews_df, domain, c_start, c_end)
        assert covered_common is True

        full_start = reviews_df["date"].min().date()
        full_end = reviews_df["date"].max().date()
        _, covered_full = compute_domain_coverage(reviews_df, domain, full_start, full_end)
        # All domains except maybe E-commerce have apps starting well after 2023-07-28
        if domain != "E-commerce":
            assert covered_full is False


def test_small_n_masking_in_heatmap_and_insights(reviews_df: pd.DataFrame) -> None:
    """5. Small-n masking: cells with n < MIN_N_HEATMAP are NaN in masked pivot."""
    # Narrow window where Telecom has small-n cells
    sub = reviews_df[
        (reviews_df["domain"] == "Telecom")
        & (reviews_df["date"] >= pd.Timestamp("2026-09-25"))
        & (reviews_df["date"] <= pd.Timestamp("2026-09-29"))
    ]
    sec = compute_sector_metrics(sub)
    apps = sorted(sub["app_name"].astype(str).unique().tolist())
    pivots = compute_heatmap_pivots(sec, apps, "complaint_pct", min_n=MIN_N_HEATMAP)

    small_mask = pivots["counts"] < MIN_N_HEATMAP
    assert small_mask.any().any(), "Expected at least one small-n cell in 5-day Telecom slice"
    assert pivots["masked"].where(small_mask).isna().all().all()


def test_edge_cases(reviews_df: pd.DataFrame) -> None:
    """6. Edge cases: empty result, single-day, 1-month app, generic toggle, Payments few topics."""
    # Empty slice
    empty = reviews_df[reviews_df["date"] < pd.Timestamp("2020-01-01")]
    kpis_empty = compute_app_kpis(empty)
    assert kpis_empty["total_reviews"] == 0
    assert kpis_empty["is_small_sample"] is True
    assert compute_monthly_trend(empty, date(2020, 1, 1), date(2020, 1, 2)).empty
    assert compute_dynamic_gaps(compute_sector_metrics(empty)).empty

    # Single-day range
    one_day = reviews_df[
        (reviews_df["app_name"] == "Orange Egypt")
        & (reviews_df["date"] == pd.Timestamp("2026-09-29"))
    ]
    trend_1d = compute_monthly_trend(one_day, date(2026, 9, 29), date(2026, 9, 29))
    assert len(trend_1d) == 1

    # Payments (few topics, generic toggle ON vs OFF)
    pay = reviews_df[reviews_df["domain"] == "Payments"]
    sec_pay = compute_sector_metrics(pay)
    assert len(sec_pay["topic_label"].unique()) == 3
    sb_excl, total_neg, gen_neg = compute_top_problems(
        pay[pay["app_name"] == "Fawry"], exclude_generic=True
    )
    sb_incl, _, _ = compute_top_problems(
        pay[pay["app_name"] == "Fawry"], exclude_generic=False
    )
    assert total_neg > 0 and gen_neg > 0
    assert len(sb_incl) >= len(sb_excl)


def test_sector_champion_ranks_by_net_sentiment(reviews_df: pd.DataFrame) -> None:
    """7. Section 4: strongest company in each sector matches highest net sentiment."""
    for domain in sorted(reviews_df["domain"].astype(str).unique()):
        dom_df = reviews_df[reviews_df["domain"] == domain]
        sec_df = compute_sector_metrics(dom_df)
        champ_info = compute_sector_champion(dom_df, sec_df, min_n=MIN_N_HEATMAP)
        assert champ_info
        ranking = champ_info["ranking"]
        assert ranking.iloc[0]["rank"] == 1
        assert ranking.iloc[0]["net_sentiment"] == ranking["net_sentiment"].max()
        assert len(champ_info["strengths"]) > 0


def test_net_sentiment_classification_tiers(reviews_df: pd.DataFrame) -> None:
    """8. Section 4: Net Sentiment tiers classify >=50, 20..49.9, 0..19.9, <0 accurately."""
    assert classify_net_sentiment(60.0)["label"] == "ممتاز"
    assert classify_net_sentiment(30.0)["label"] == "جيد"
    assert classify_net_sentiment(10.0)["label"] == "ضعيف — يحتاج تدخل"
    assert classify_net_sentiment(-15.0)["label"] == "حرج / سيء"

    banking_assess = compute_sector_sentiment_assessment(reviews_df[reviews_df["domain"] == "Banking"])
    assert len(banking_assess) == 3
    assert banking_assess[0]["net_sentiment"] >= banking_assess[1]["net_sentiment"]


def test_app_vs_sector_gaps_compares_against_all_peers(reviews_df: pd.DataFrame) -> None:
    """9. Section 3 Option 1: compares selected app against weighted average of all other peers."""
    ts_df = reviews_df[reviews_df["domain"] == "Transport Services"]
    sec_df = compute_sector_metrics(ts_df)
    vs_uber = compute_app_vs_sector_gaps(sec_df, "Uber", min_n_gap=MIN_N_GAP)
    assert not vs_uber.empty
    # Transport Services has 4 apps, so peers_count <= 3 and >= 1
    assert (vs_uber["peers_count"] >= 1).all()
    assert (vs_uber["peers_count"] <= 3).all()
    assert (vs_uber["best_peer_app"] != "Uber").all()
