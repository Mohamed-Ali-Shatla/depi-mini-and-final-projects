"""Tests for standalone HTML export validity, methodology footer, and XSS escaping."""

import pandas as pd
import plotly.express as px

from review_dashboard.metrics import compute_app_kpis, safe_escape
from review_dashboard.report_export import build_standalone_html_report


def test_export_html_escapes_malicious_strings_and_includes_methodology() -> None:
    """8. Export test: <script> in topic_label is escaped; methodology footer and counts present."""
    xss_topic = '<script>alert("xss")</script>'
    df = pd.DataFrame(
        {
            "review_id": ["1", "2"],
            "app_name": ["TestApp", "TestApp"],
            "domain": ["Telecom", "Telecom"],
            "rating": [1, 5],
            "date": pd.to_datetime(["2026-09-01", "2026-09-02"]),
            "review_text": ["bad", "good"],
            "review_type": ["Negative", "Positive"],
            "topic_label": [xss_topic, xss_topic],
            "severity": ["High", "غير محدد"],
            "is_low_info": [False, False],
            "is_neg": [True, False],
            "is_pos": [False, True],
            "is_neu": [False, False],
        }
    )
    kpis = compute_app_kpis(df)
    gaps_df = pd.DataFrame(
        [
            {
                "domain": "Telecom",
                "topic_label": xss_topic,
                "best_app": "GoodApp",
                "worst_app": "TestApp",
                "best_net": 50.0,
                "worst_net": -50.0,
                "best_complaint_pct": 10.0,
                "best_praise_pct": 60.0,
                "best_n": 150,
                "worst_complaint_pct": 60.0,
                "worst_praise_pct": 10.0,
                "worst_n": 150,
                "gap_size": 100.0,
                "sentence": f"Test {xss_topic}",
            }
        ]
    )
    fig = px.bar(gaps_df, x="gap_size", y="best_app")
    html_out = build_standalone_html_report(
        domain_label="Telecom",
        selected_app="TestApp",
        date_preset="كل الفترة",
        start_date="2026-09-01",
        end_date="2026-09-02",
        window_review_count=2,
        n_domains=5,
        n_apps=16,
        kpis=kpis,
        fig_top=fig,
        fig_trend=None,
        fig_heat=None,
        insights={
            "hottest_topic": xss_topic,
            "hottest_val": 50.0,
            "best_app": "GoodApp",
            "best_app_val": 10.0,
            "widest_topic": xss_topic,
            "widest_spread": 50.0,
        },
        value_col="complaint_pct",
        heatmap_guide="دليل القراءة",
        fig_gaps=fig,
        gaps_df=gaps_df,
        is_common_covered=True,
        generic_excluded=True,
        data_last_date="2026-09-29",
    )

    assert "<!DOCTYPE html>" in html_out
    assert '<script>alert("xss")</script>' not in html_out
    assert safe_escape(xss_topic) in html_out
    assert "ملاحظات المنهجية" in html_out
    assert "2026-09-29" in html_out
