"""Editorial RTL CSS injection for Streamlit."""

import streamlit as st


def inject_custom_css() -> None:
    """Apply clean editorial RTL styling with standard left-side Streamlit sidebar."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&display=swap');

        html, body, .stApp {
            font-family: 'IBM Plex Sans Arabic', 'Segoe UI', Tahoma, Arial, sans-serif;
            color: #182026;
        }

        .stApp {
            background-color: #F7F6F2;
        }

        section[data-testid="stSidebar"] {
            background-color: #EFECE4;
            border-inline-end: 1px solid #E2DFD7;
        }

        [data-testid="stSidebar"] [data-testid="stSidebarContent"] {
            direction: rtl;
            text-align: right;
        }

        [data-testid="stMainBlockContainer"], .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1320px;
        }

        .rtl-block {
            direction: rtl;
            text-align: right;
        }

        .hero-header {
            direction: rtl;
            text-align: right;
            background: #FFFFFF;
            border: 1px solid #E2DFD7;
            border-top: 4px solid #0F6B5C;
            border-radius: 10px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1.15rem;
        }

        .hero-kicker {
            font-size: 0.82rem;
            font-weight: 600;
            color: #0F6B5C;
            margin-bottom: 0.25rem;
        }

        .hero-title {
            font-size: 1.6rem;
            font-weight: 700;
            color: #182026;
            margin: 0 0 0.35rem 0;
            line-height: 1.35;
        }

        .hero-sub {
            font-size: 0.93rem;
            color: #5C676D;
            margin: 0;
            line-height: 1.6;
        }

        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 0.85rem;
            margin-bottom: 0.6rem;
            direction: rtl;
        }

        @media (max-width: 1150px) {
            .kpi-grid {
                grid-template-columns: repeat(3, minmax(0, 1fr));
            }
        }

        @media (max-width: 750px) {
            .kpi-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }

        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2DFD7;
            border-radius: 10px;
            padding: 1rem 1.15rem;
            text-align: right;
        }

        .kpi-label {
            font-size: 0.84rem;
            color: #5C676D;
            font-weight: 500;
            margin-bottom: 0.35rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.4rem;
        }

        .kpi-value {
            font-size: 1.65rem;
            font-weight: 700;
            color: #182026;
            font-variant-numeric: tabular-nums;
            line-height: 1.2;
        }

        .kpi-note {
            font-size: 0.8rem;
            color: #5C676D;
            margin-top: 0.3rem;
            font-variant-numeric: tabular-nums;
        }

        .kpi-highlight-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            margin-top: 0.45rem;
            padding: 0.22rem 0.65rem;
            border-radius: 7px;
            font-size: 0.9rem;
            font-weight: 700;
            font-variant-numeric: tabular-nums;
        }

        .kpi-pill-navy {
            background: #EAEFF7;
            border: 1px solid #C9D7EC;
            color: #2D4F8A;
        }

        .kpi-pill-alert {
            background: #FDF4F0;
            border: 1px solid #F0C7B8;
            color: #B4491F;
        }

        .small-sample-badge {
            background: #FDF4F0;
            border: 1px solid #F0C7B8;
            color: #B4491F;
            border-radius: 999px;
            padding: 0.08rem 0.5rem;
            font-size: 0.72rem;
            font-weight: 700;
        }

        .sample-footnote {
            direction: rtl;
            text-align: right;
            font-size: 0.8rem;
            color: #5C676D;
            margin-bottom: 1.25rem;
        }

        .kpi-accent-teal { border-top: 3px solid #0F6B5C; }
        .kpi-accent-terracotta { border-top: 3px solid #B4491F; }
        .kpi-accent-navy { border-top: 3px solid #2D4F8A; }
        .kpi-accent-amber { border-top: 3px solid #C98322; }

        .section-header {
            direction: rtl;
            text-align: right;
            margin: 2.5rem 0 1rem 0;
            padding-bottom: 0.55rem;
            border-top: 2px solid #C2BCB0;
            border-bottom: 1px solid #E2DFD7;
            position: relative;
        }

        .section-header::before {
            content: "";
            display: block;
            width: 56px;
            height: 3px;
            background: #0F6B5C;
            margin-top: -2px;
            margin-bottom: 1rem;
        }

        .section-tag {
            display: inline-block;
            font-size: 0.76rem;
            font-weight: 600;
            color: #2D4F8A;
            background: #EAEFF7;
            border: 1px solid #D3DCEB;
            border-radius: 999px;
            padding: 0.12rem 0.65rem;
            margin-bottom: 0.35rem;
        }

        .section-title {
            font-size: 1.22rem;
            font-weight: 700;
            color: #182026;
            margin: 0;
        }

        .section-desc {
            font-size: 0.88rem;
            color: #5C676D;
            margin: 0.2rem 0 0 0;
        }

        .chart-card {
            background: #FFFFFF;
            border: 1px solid #E2DFD7;
            border-radius: 10px;
            padding: 0.9rem 1.1rem 0.45rem 1.1rem;
            margin-bottom: 0.6rem;
        }

        .chart-title {
            direction: rtl;
            text-align: right;
            font-size: 1rem;
            font-weight: 700;
            color: #182026;
            margin-bottom: 0.15rem;
        }

        .chart-sub {
            direction: rtl;
            text-align: right;
            font-size: 0.82rem;
            color: #5C676D;
            margin-bottom: 0.3rem;
        }

        .insight-strip {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.75rem;
            margin: 0.6rem 0 0.8rem 0;
            direction: rtl;
        }

        @media (max-width: 900px) {
            .insight-strip {
                grid-template-columns: 1fr;
            }
        }

        .insight-pill {
            background: #FFFFFF;
            border: 1px solid #E2DFD7;
            border-radius: 8px;
            padding: 0.7rem 0.9rem;
            text-align: right;
        }

        .insight-pill-label {
            font-size: 0.78rem;
            color: #5C676D;
            margin-bottom: 0.2rem;
        }

        .insight-pill-val {
            font-size: 0.94rem;
            font-weight: 700;
            color: #182026;
        }

        .heatmap-guide {
            direction: rtl;
            text-align: right;
            background: #FFFFFF;
            border: 1px solid #E2DFD7;
            border-radius: 8px;
            padding: 0.55rem 0.9rem;
            font-size: 0.84rem;
            color: #5C676D;
            margin-bottom: 0.6rem;
        }

        .gap-card {
            direction: rtl;
            text-align: right;
            background: #FFFFFF;
            border: 1px solid #E2DFD7;
            border-radius: 10px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.85rem;
        }

        .gap-card.highlight-app {
            border: 1.5px solid #2D4F8A;
            background: #FCFBF8;
        }

        .gap-card-head {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.5rem;
            margin-bottom: 0.75rem;
            padding-bottom: 0.55rem;
            border-bottom: 1px solid #EFECE4;
        }

        .gap-topic {
            font-size: 1.02rem;
            font-weight: 700;
            color: #182026;
        }

        .gap-diff-pill {
            background: #FBECE6;
            border: 1px solid #F0C7B8;
            color: #B4491F;
            border-radius: 999px;
            padding: 0.18rem 0.75rem;
            font-size: 0.83rem;
            font-weight: 700;
            font-variant-numeric: tabular-nums;
        }

        .gap-compare-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.75rem;
            margin-bottom: 0.75rem;
        }

        .gap-compare-grid-3 {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.75rem;
            margin-bottom: 0.75rem;
        }

        @media (max-width: 900px) {
            .gap-compare-grid, .gap-compare-grid-3 {
                grid-template-columns: 1fr;
            }
        }

        .gap-side {
            border-radius: 8px;
            padding: 0.65rem 0.85rem;
        }

        .gap-side-weak {
            background: #FDF4F0;
            border: 1px solid #F2D2C6;
        }

        .gap-side-strong {
            background: #EFF7F5;
            border: 1px solid #C6E2DB;
        }

        .gap-side-title {
            font-size: 0.78rem;
            color: #5C676D;
            margin-bottom: 0.2rem;
        }

        .gap-side-value {
            font-size: 0.95rem;
            font-weight: 700;
            font-variant-numeric: tabular-nums;
        }

        .gap-sentence {
            font-size: 0.92rem;
            color: #182026;
            background: #F7F6F2;
            border-radius: 6px;
            padding: 0.55rem 0.8rem;
            margin: 0;
            line-height: 1.65;
        }

        .sidebar-box {
            direction: rtl;
            text-align: right;
            background: #FFFFFF;
            border: 1px solid #E2DFD7;
            border-radius: 8px;
            padding: 0.75rem 0.9rem;
            margin-top: 0.75rem;
            font-size: 0.82rem;
            color: #5C676D;
            line-height: 1.65;
        }

        .champion-card {
            direction: rtl;
            text-align: right;
            background: #FFFFFF;
            border: 1px solid #E2DFD7;
            border-top: 4px solid #0F6B5C;
            border-radius: 10px;
            padding: 1.15rem 1.35rem;
            margin-bottom: 1rem;
        }

        .champion-head {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.6rem;
            margin-bottom: 0.85rem;
        }

        .champion-name {
            font-size: 1.35rem;
            font-weight: 700;
            color: #182026;
        }

        .champion-badge {
            background: #EFF7F5;
            border: 1px solid #C6E2DB;
            color: #0F6B5C;
            border-radius: 999px;
            padding: 0.2rem 0.8rem;
            font-size: 0.82rem;
            font-weight: 700;
        }

        .champion-metrics {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.75rem;
            margin-bottom: 0.9rem;
        }

        @media (max-width: 900px) {
            .champion-metrics {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }

        .champion-metric-box {
            background: #F7F6F2;
            border: 1px solid #E2DFD7;
            border-radius: 8px;
            padding: 0.65rem 0.85rem;
        }

        .champion-metric-label {
            font-size: 0.78rem;
            color: #5C676D;
            margin-bottom: 0.2rem;
        }

        .champion-metric-val {
            font-size: 1.15rem;
            font-weight: 700;
            color: #182026;
            font-variant-numeric: tabular-nums;
        }

        .champion-summary {
            font-size: 0.94rem;
            color: #182026;
            background: #EFF7F5;
            border: 1px solid #C6E2DB;
            border-radius: 8px;
            padding: 0.75rem 1rem;
            margin-bottom: 0.9rem;
            line-height: 1.65;
        }

        .strengths-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.75rem;
        }

        @media (max-width: 900px) {
            .strengths-grid {
                grid-template-columns: 1fr;
            }
        }

        .strength-item {
            background: #FFFFFF;
            border: 1px solid #E2DFD7;
            border-inline-start: 3px solid #0F6B5C;
            border-radius: 8px;
            padding: 0.75rem 0.9rem;
        }

        .strength-title {
            font-size: 0.92rem;
            font-weight: 700;
            color: #182026;
            margin-bottom: 0.25rem;
        }

        .strength-meta {
            font-size: 0.81rem;
            color: #5C676D;
            font-variant-numeric: tabular-nums;
        }

        .strength-net-pill {
            display: inline-block;
            margin-top: 0.45rem;
            padding: 0.18rem 0.6rem;
            border-radius: 6px;
            background: #EFF7F5;
            border: 1px solid #C6E2DB;
            color: #0F6B5C;
            font-size: 0.84rem;
            font-weight: 700;
            font-variant-numeric: tabular-nums;
        }

        .scale-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.65rem;
            margin-bottom: 0.9rem;
            direction: rtl;
        }

        @media (max-width: 900px) {
            .scale-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }

        .scale-pill {
            border-radius: 8px;
            padding: 0.55rem 0.8rem;
            text-align: right;
            font-size: 0.82rem;
            line-height: 1.5;
        }

        .assess-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
            gap: 0.8rem;
            margin-bottom: 0.8rem;
            direction: rtl;
        }

        .assess-card {
            background: #FFFFFF;
            border: 1px solid #E2DFD7;
            border-radius: 10px;
            padding: 0.95rem 1.05rem;
            text-align: right;
        }

        .assess-card.selected-app {
            border: 1.5px solid #2D4F8A;
        }

        .assess-head {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.4rem;
            margin-bottom: 0.45rem;
        }

        .assess-app {
            font-size: 1.02rem;
            font-weight: 700;
            color: #182026;
        }

        .assess-badge {
            border-radius: 999px;
            padding: 0.15rem 0.65rem;
            font-size: 0.77rem;
            font-weight: 700;
        }

        .assess-score {
            font-size: 1.5rem;
            font-weight: 700;
            font-variant-numeric: tabular-nums;
            margin-bottom: 0.25rem;
        }

        .assess-meta {
            font-size: 0.8rem;
            color: #5C676D;
            margin-bottom: 0.45rem;
            font-variant-numeric: tabular-nums;
        }

        .assess-advice {
            font-size: 0.83rem;
            color: #182026;
            background: #F7F6F2;
            border-radius: 6px;
            padding: 0.45rem 0.65rem;
            line-height: 1.55;
        }

        .peers-card {
            direction: rtl;
            text-align: right;
            background: #FFFFFF;
            border: 1px solid #E2DFD7;
            border-top: 4px solid #2D4F8A;
            border-radius: 10px;
            padding: 1.15rem 1.35rem;
            margin-bottom: 1rem;
        }

        .peers-head {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.5rem;
            margin-bottom: 0.9rem;
            padding-bottom: 0.55rem;
            border-bottom: 1px solid #EFECE4;
        }

        .peers-title {
            font-size: 1.12rem;
            font-weight: 700;
            color: #182026;
        }

        .peers-sub {
            font-size: 0.82rem;
            color: #5C676D;
        }

        .peer-row {
            background: #F7F6F2;
            border: 1px solid #E2DFD7;
            border-radius: 8px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.7rem;
        }

        .peer-row:last-child {
            margin-bottom: 0;
        }

        .peer-row-top {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.5rem;
            margin-bottom: 0.6rem;
        }

        .peer-name {
            display: inline-flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.65rem;
            font-size: 1.05rem;
            font-weight: 700;
            color: #182026;
        }

        .peer-rank-badge {
            background: #EAEFF7;
            border: 1px solid #D3DCEB;
            color: #2D4F8A;
            border-radius: 999px;
            padding: 0.14rem 0.7rem;
            font-size: 0.8rem;
            font-weight: 700;
        }

        .peer-metrics {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.6rem;
        }

        @media (max-width: 900px) {
            .peer-metrics {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }

        .peer-metric-box {
            background: #FFFFFF;
            border: 1px solid #E2DFD7;
            border-radius: 7px;
            padding: 0.5rem 0.75rem;
        }

        .peer-metric-label {
            font-size: 0.76rem;
            color: #5C676D;
            margin-bottom: 0.15rem;
        }

        .peer-metric-val {
            font-size: 1.02rem;
            font-weight: 700;
            color: #182026;
            font-variant-numeric: tabular-nums;
        }

        .sw-card {
            direction: rtl;
            text-align: right;
            background: #FFFFFF;
            border: 1px solid #E2DFD7;
            border-radius: 10px;
            padding: 1.05rem 1.25rem;
            margin: 0.75rem 0 1rem 0;
        }

        .sw-head {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.6rem;
            padding-bottom: 0.65rem;
            margin-bottom: 0.85rem;
            border-bottom: 1px solid #EFECE4;
        }

        .sw-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: #182026;
        }

        .sw-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 1rem;
        }

        @media (max-width: 900px) {
            .sw-grid {
                grid-template-columns: 1fr;
            }
        }

        .sw-col-title {
            font-size: 0.92rem;
            font-weight: 700;
            margin-bottom: 0.55rem;
        }

        .sw-item {
            background: #F7F6F2;
            border: 1px solid #E2DFD7;
            border-radius: 8px;
            padding: 0.65rem 0.85rem;
            margin-bottom: 0.55rem;
        }

        .sw-item:last-child {
            margin-bottom: 0;
        }

        .sw-item-top {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.4rem;
            margin-bottom: 0.25rem;
        }

        .sw-item-name {
            font-size: 0.9rem;
            font-weight: 700;
            color: #182026;
        }

        .sw-item-meta {
            font-size: 0.79rem;
            color: #5C676D;
            font-variant-numeric: tabular-nums;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
