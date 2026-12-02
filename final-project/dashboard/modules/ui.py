"""Streamlit UI orchestration for the competitive review intelligence dashboard."""

from datetime import date, timedelta
import pandas as pd
import streamlit as st

from .charts import (
    build_app_vs_sector_chart,
    build_gaps_chart,
    build_heatmap_chart,
    build_monthly_trend_chart,
    build_top_problems_chart,
)
from .config import (
    DATE_PRESET_OPTIONS,
    DOMAIN_LABELS_AR,
    MIN_GAP_POINTS,
    MIN_N_GAP,
    MIN_N_HEATMAP,
)
from .data import load_reviews
from .metrics import (
    classify_net_sentiment,
    compute_app_kpis,
    compute_app_strengths_and_weaknesses,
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
    format_net_sentiment,
    format_period_duration_ar,
    render_net_action_badge_html,
    safe_escape,
)
from .report_export import build_standalone_html_report
from .styles import inject_custom_css


@st.cache_data(show_spinner=False)
def get_cached_reviews() -> pd.DataFrame:
    """Load and cache the prepared reviews dataset."""
    return load_reviews(prefer_parquet=True)


@st.cache_data(show_spinner=False)
def get_cached_sector_metrics(
    _df: pd.DataFrame,
    domain: str,
    start_d: date,
    end_d: date,
) -> pd.DataFrame:
    """Cache sector-level aggregation keyed by active filter state."""
    start_ts = pd.Timestamp(start_d)
    end_ts = pd.Timestamp(f"{end_d} 23:59:59")
    mask = (_df["domain"] == domain) & (_df["date"] >= start_ts) & (_df["date"] <= end_ts)
    return compute_sector_metrics(_df.loc[mask])


def resolve_date_range(
    preset: str,
    min_date: date,
    max_date: date,
    common_start: date,
    common_end: date,
) -> tuple[date, date]:
    """Resolve preset label into (start_date, end_date)."""
    if preset == "الفترة المشتركة بين شركات القطاع":
        return common_start, common_end
    if preset == "آخر 7 أيام":
        return max(min_date, max_date - timedelta(days=6)), max_date
    if preset == "آخر 30 يوم":
        return max(min_date, max_date - timedelta(days=29)), max_date
    if preset == "آخر 90 يوم":
        return max(min_date, max_date - timedelta(days=89)), max_date
    if preset == "آخر سنة":
        return max(min_date, max_date - timedelta(days=364)), max_date
    return min_date, max_date


def run_app() -> None:
    """Main Streamlit application entrypoint."""
    st.set_page_config(
        page_title="Competitive Analysis | تحليل تقييمات التطبيقات المصرية",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    try:
        full_df = get_cached_reviews()
    except FileNotFoundError as exc:
        st.error(str(exc))
        return

    min_date = full_df["date"].min().date()
    max_date = full_df["date"].max().date()
    n_domains = int(full_df["domain"].nunique())
    n_apps = int(full_df["app_name"].nunique())

    # ---------------- Sidebar Filters ----------------
    st.sidebar.markdown(
        """
        <div class="rtl-block" style="margin-bottom:0.6rem;">
            <h2 style="margin:0; font-size:1.15rem; color:#182026;">فلاتر التحليل</h2>
            <p style="margin:0.2rem 0 0 0; font-size:0.83rem; color:#5C676D;">
                أي تغيير في الفلاتر يحدّث الأقسام الثلاثة مباشرة.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    domains = sorted(full_df["domain"].astype(str).unique().tolist())
    selected_domain = st.sidebar.selectbox(
        "القطاع (Domain)",
        options=domains,
        format_func=lambda d: DOMAIN_LABELS_AR.get(d, d),
    )

    domain_apps = sorted(
        full_df.loc[full_df["domain"] == selected_domain, "app_name"]
        .astype(str)
        .unique()
        .tolist()
    )
    selected_app = st.sidebar.selectbox(
        "الشركة / التطبيق (App)",
        options=domain_apps,
    )

    common_start, common_end = compute_common_window(full_df, selected_domain)

    date_preset = st.sidebar.selectbox(
        f"الفترة الزمنية (حتى {max_date})",
        options=DATE_PRESET_OPTIONS,
        index=0,
    )

    if date_preset == "فترة مخصصة":
        date_selection = st.sidebar.date_input(
            "حدد تاريخ البداية والنهاية",
            value=(common_start, common_end),
            min_value=min_date,
            max_value=max_date,
        )
        if isinstance(date_selection, (list, tuple)):
            if len(date_selection) == 2:
                start_date_raw, end_date_raw = date_selection
            elif len(date_selection) == 1:
                start_date_raw = end_date_raw = date_selection[0]
            else:
                start_date_raw, end_date_raw = common_start, common_end
        else:
            start_date_raw = end_date_raw = date_selection
    else:
        start_date_raw, end_date_raw = resolve_date_range(
            date_preset, min_date, max_date, common_start, common_end
        )

    if start_date_raw > end_date_raw:
        start_date_raw, end_date_raw = end_date_raw, start_date_raw

    start_ts = pd.Timestamp(start_date_raw)
    end_ts = pd.Timestamp(f"{end_date_raw} 23:59:59")

    active_window_df = full_df.loc[(full_df["date"] >= start_ts) & (full_df["date"] <= end_ts)]
    domain_filtered = active_window_df.loc[active_window_df["domain"] == selected_domain]
    app_filtered = domain_filtered.loc[domain_filtered["app_name"] == selected_app]

    cov_df, is_common_covered = compute_domain_coverage(
        full_df, selected_domain, start_date_raw, end_date_raw
    )

    st.sidebar.markdown(
        f"""
        <div class="sidebar-box">
            <strong>الفترة المطبّقة حاليًا:</strong><br>
            من {safe_escape(start_date_raw)} إلى {safe_escape(end_date_raw)}<br>
            <strong>عدد شركات القطاع:</strong> {len(domain_apps)} شركات
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.markdown("---")
    export_container = st.sidebar.container()

    # Track figures and states for lazy export
    fig_top = None
    fig_trend = None
    fig_heat = None
    fig_gaps = None
    heatmap_guide = ""
    empty_app_msg = ""
    empty_sector_msg = ""
    empty_gaps_msg = ""
    insights: dict[str, object] = {}
    value_col = "complaint_pct"
    displayed_gaps = pd.DataFrame()
    exclude_generic = True
    sw_info: dict[str, object] | None = None
    assessment_items: list[dict[str, object]] = []
    champion_info: dict[str, object] = {}

    if "active_section" not in st.session_state:
        st.session_state["active_section"] = 1

    def _select_section(sec_idx: int) -> None:
        st.session_state["active_section"] = sec_idx

    # ---------------- Header ----------------
    window_review_count = int(len(active_window_df))
    period_duration_ar = format_period_duration_ar(start_date_raw, end_date_raw)
    st.markdown(
        f"""
        <div class="hero-header">
            <div class="hero-kicker">Competitive Analysis · {safe_escape(DOMAIN_LABELS_AR.get(selected_domain, selected_domain))}</div>
            <h1 class="hero-title">{safe_escape(selected_app)}</h1>
            <p class="hero-sub">
                عرض تحليلي لـ <strong>{window_review_count:,}</strong> تقييم في النطاق المختار عبر {n_domains} قطاعات و{n_apps} تطبيقًا،
                للفترة من <strong>{safe_escape(start_date_raw)}</strong> إلى <strong>{safe_escape(end_date_raw)}</strong> ({safe_escape(period_duration_ar)}).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---------------- KPI Strip ----------------
    kpis = compute_app_kpis(app_filtered)
    small_badge = (
        '<span class="small-sample-badge">عينة صغيرة</span>'
        if kpis["is_small_sample"]
        else ""
    )
    kpi_net_val = float(kpis["net_sentiment"])
    kpi_tier = classify_net_sentiment(kpi_net_val)
    kpi_net_badge = render_net_action_badge_html(kpi_net_val)

    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi-card kpi-accent-navy">
                <div class="kpi-label"><span>إجمالي تقييمات العينة ({safe_escape(selected_app)})</span>{small_badge}</div>
                <div class="kpi-value">{kpis['total_reviews']:,}</div>
                <div class="kpi-highlight-pill kpi-pill-navy">متوسط التقييم: {kpis['avg_rating']:.2f} / 5.00</div>
            </div>
            <div class="kpi-card" style="border-top: 3px solid {kpi_tier['color']};">
                <div class="kpi-label"><span>صافي الانطباع وحالة الشركة</span></div>
                <div class="kpi-value" style="color:{kpi_tier['color']};" dir="ltr">{kpi_tier['signed']}</div>
                <div style="margin-top:0.35rem;">{kpi_net_badge}</div>
                <div class="kpi-note">{safe_escape(kpi_tier['advice'])}</div>
            </div>
            <div class="kpi-card kpi-accent-terracotta">
                <div class="kpi-label"><span>نسبة الشكاوى</span></div>
                <div class="kpi-value">{kpis['complaint_pct']:.1f}%</div>
                <div class="kpi-note">{kpis['neg_count']:,} تقييم سلبي</div>
            </div>
            <div class="kpi-card kpi-accent-teal">
                <div class="kpi-label"><span>نسبة المديح</span></div>
                <div class="kpi-value">{kpis['praise_pct']:.1f}%</div>
                <div class="kpi-note">{kpis['pos_count']:,} تقييم إيجابي</div>
            </div>
            <div class="kpi-card kpi-accent-amber">
                <div class="kpi-label"><span>الشكاوى عالية الخطورة (High)</span></div>
                <div class="kpi-value">{kpis['high_sev_count']:,}</div>
                <div class="kpi-highlight-pill kpi-pill-alert">{kpis['high_sev_pct']:.1f}% من إجمالي الشكاوى</div>
            </div>
        </div>
        <div class="sample-footnote">
            ملاحظة: أعداد التقييمات تعكس العينة المجمّعة (بحد أقصى ~4,000 تقييم لكل تطبيق) ولا تمثل إجمالي حجم السوق الفعلي.
            كما أن مجموع نسبة الشكاوى ونسبة المديح لا يساوي 100% لوجود {kpis['neu_count']:,} تقييم محايد (Neutral).
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---------------- 5-Button Section Navigation ----------------
    section_buttons = [
        (1, "1 · تحليل شركة لوحدها"),
        (2, "2 · المقارنة داخل القطاع"),
        (3, "3 · الفجوات التنافسية"),
        (4, "4 · الحالة الحالية لمؤسسات القطاع"),
        (5, "5 · الشركة المتصدرة في القطاع"),
    ]
    nav_cols = st.columns(5, gap="small")
    for col, (sec_idx, sec_label) in zip(nav_cols, reversed(section_buttons)):
        is_active = st.session_state["active_section"] == sec_idx
        with col:
            st.button(
                sec_label,
                key=f"nav_sec_{sec_idx}",
                type="primary" if is_active else "secondary",
                width="stretch",
                on_click=_select_section,
                args=(sec_idx,),
            )

    active_section = int(st.session_state["active_section"])

    # =======================================================================
    # SECTION 1: Single Company Analysis
    # =======================================================================
    if active_section == 1:
        st.markdown(
            f"""
            <div class="section-header">
                <span class="section-tag">القسم الأول</span>
                <h2 class="section-title">تحليل شركة لوحدها — {safe_escape(selected_app)}</h2>
                <p class="section-desc">أهم 5 مشاكل تواجه المستخدمين وتطور الشكاوى شهريًا خلال الفترة المحددة.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if app_filtered.empty:
            empty_app_msg = (
                f"لا توجد تقييمات متاحة لتطبيق {selected_app} في الفترة من {start_date_raw} إلى {end_date_raw}. "
                "جرّب اختيار فترة زمنية أوسع من الشريط الجانبي."
            )
            st.warning(empty_app_msg)
        else:
            col_top, col_trend = st.columns([1.05, 1.15], gap="medium")

            with col_top:
                st.markdown(
                    """
                    <div class="chart-card">
                        <div class="chart-title">أهم 5 مشاكل في الشكاوى</div>
                        <div class="chart-sub">نسبة كل موضوع من شكاوى الشركة ومقسمة حسب مستوى الخطورة</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                c_t1, c_t2 = st.columns([1.2, 1.0])
                with c_t1:
                    exclude_generic = st.checkbox(
                        "استبعاد التصنيفات العامة",
                        value=True,
                        key="exclude_generic_chk",
                    )
                with c_t2:
                    top_view_label = st.radio(
                        "العرض:",
                        options=["نسبة (%)", "عدد الشكاوى"],
                        horizontal=True,
                        key="top_view_radio",
                    )

                sev_breakdown, total_neg, generic_neg = compute_top_problems(
                    app_filtered, exclude_generic=exclude_generic, top_n=5
                )
                if total_neg > 0:
                    generic_pct = (generic_neg / total_neg) * 100.0
                    st.caption(
                        f"تقع {generic_neg:,} شكوى ({generic_pct:.1f}% من إجمالي شكاوى {selected_app}) ضمن تصنيفات عامة."
                    )

                if sev_breakdown.empty:
                    st.info(
                        f"لا توجد شكاوى مصنفة خارج التصنيفات العامة لتطبيق {selected_app} في الفترة المحددة."
                        if exclude_generic and total_neg > 0
                        else f"لا توجد شكاوى مسجلة لتطبيق {selected_app} في الفترة المحددة."
                    )
                else:
                    view_mode = "share" if top_view_label == "نسبة (%)" else "count"
                    fig_top = build_top_problems_chart(sev_breakdown, view_mode=view_mode)
                    st.plotly_chart(fig_top, width="stretch", config={"displayModeBar": False})

            with col_trend:
                st.markdown(
                    """
                    <div class="chart-card">
                        <div class="chart-title">الاتجاه الزمني للشكاوى على مدار الشهور</div>
                        <div class="chart-sub">تتبع شهري متصل مع تمييز الأشهر الجزئية أو ذات العينة الصغيرة</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                trend_metric = st.radio(
                    "عرض الاتجاه الزمني حسب:",
                    options=["نسبة الشكاوى (%)", "عدد الشكاوى"],
                    horizontal=True,
                    key="trend_metric_radio",
                )
                monthly_df = compute_monthly_trend(app_filtered, start_date_raw, end_date_raw)
                if monthly_df.empty or int(monthly_df["total"].sum()) == 0:
                    st.info("لا توجد بيانات شهرية كافية لرسم الاتجاه الزمني.")
                else:
                    metric_mode = "pct" if trend_metric == "نسبة الشكاوى (%)" else "count"
                    fig_trend = build_monthly_trend_chart(monthly_df, metric_mode=metric_mode)
                    st.plotly_chart(fig_trend, width="stretch", config={"displayModeBar": False})

            sw_info = compute_app_strengths_and_weaknesses(app_filtered, min_n=MIN_N_HEATMAP, top_n=4)
            if sw_info:
                ov_tier = sw_info["overall_tier"]
                ov_badge = render_net_action_badge_html(float(sw_info["overall_kpis"]["net_sentiment"]))

                def _sw_items_html(items_list: list[dict[str, object]]) -> str:
                    out = []
                    for it in items_list:
                        b_html = render_net_action_badge_html(float(it["net_sentiment"]))
                        out.append(
                            f'<div class="sw-item" style="border-inline-start:3px solid {it["color"]};">'
                            f'<div class="sw-item-top">'
                            f'<span class="sw-item-name">{safe_escape(it["topic_label"])}</span>'
                            f'<span><strong style="color:{it["color"]};font-variant-numeric:tabular-nums;" dir="ltr">{it["signed"]}</strong> {b_html}</span>'
                            f'</div>'
                            f'<div class="sw-item-meta">المديح: {it["praise_pct"]:.1f}% · الشكاوى: {it["complaint_pct"]:.1f}% · العينة: {it["total_reviews"]:,}</div>'
                            f'</div>'
                        )
                    return "".join(out)

                strengths_html = _sw_items_html(sw_info["strengths"])
                weaknesses_html = _sw_items_html(sw_info["weaknesses"])
                st.markdown(
                    f'<div class="sw-card">'
                    f'<div class="sw-head">'
                    f'<div class="sw-title">تشخيص صافي الانطباع ومميزات ونقاط ضعف {safe_escape(selected_app)}</div>'
                    f'<div>صافي الانطباع العام: <strong style="color:{ov_tier["color"]};font-size:1.05rem;" dir="ltr">{ov_tier["signed"]}</strong> {ov_badge}</div>'
                    f'</div>'
                    f'<div style="font-size:0.86rem;color:#182026;background:{ov_tier["bg"]};border:1px solid {ov_tier["border"]};border-radius:7px;padding:0.5rem 0.8rem;margin-bottom:0.85rem;">'
                    f'<strong>حالة الشركة:</strong> {safe_escape(ov_tier["advice"])}</div>'
                    f'<div class="sw-grid">'
                    f'<div><div class="sw-col-title" style="color:#0F6B5C;">أبرز المميزات ونقاط القوة</div>{strengths_html}</div>'
                    f'<div><div class="sw-col-title" style="color:#B4491F;">أبرز نقاط الضعف ومجالات التدخل</div>{weaknesses_html}</div>'
                    f'</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            neg_app_df = app_filtered[app_filtered["is_neg"]]
            if not neg_app_df.empty:
                with st.expander(f"أحدث الشكاوى عالية الخطورة لتطبيق {selected_app}"):
                    f_col1, f_col2 = st.columns([1.4, 1.0])
                    with f_col1:
                        search_query = st.text_input(
                            "بحث في نص الشكوى",
                            value="",
                            placeholder="اكتب كلمة للبحث داخل التعليقات...",
                            key="complaint_search",
                        )
                    with f_col2:
                        sev_choice = st.selectbox(
                            "تصفية حسب الخطورة",
                            options=["الكل", "High", "Medium", "Low"],
                            key="complaint_sev_filter",
                        )

                    sample_df = neg_app_df.copy()
                    if sev_choice != "الكل":
                        sample_df = sample_df[sample_df["severity"].astype(str) == sev_choice]
                    if search_query.strip():
                        sample_df = sample_df[
                            sample_df["review_text"]
                            .astype(str)
                            .str.contains(search_query.strip(), case=False, na=False, regex=False)
                        ]

                    if sample_df.empty:
                        st.info("لا توجد شكاوى مطابقة لمعايير البحث الحالية.")
                    else:
                        severity_order = {"High": 0, "Medium": 1, "Low": 2, "غير محدد": 3}
                        sample_df["_sev_rank"] = (
                            sample_df["severity"].astype(str).map(severity_order).fillna(3)
                        )
                        sample_df = (
                            sample_df.sort_values(["_sev_rank", "date"], ascending=[True, False])
                            .head(20)[["date", "topic_label", "severity", "rating", "review_text"]]
                            .rename(
                                columns={
                                    "date": "التاريخ",
                                    "topic_label": "الموضوع",
                                    "severity": "الخطورة",
                                    "rating": "التقييم",
                                    "review_text": "نص التعليق",
                                }
                            )
                        )
                        sample_df["التاريخ"] = sample_df["التاريخ"].dt.strftime("%Y-%m-%d")
                        st.dataframe(sample_df, width="stretch", hide_index=True)

    # =======================================================================
    # SECTION 2: Sector Competitive Heatmap
    # =======================================================================
    sector_df = get_cached_sector_metrics(
        full_df, selected_domain, start_date_raw, end_date_raw
    )

    if active_section == 2:
        st.markdown(
            f"""
            <div class="section-header">
                <span class="section-tag">القسم الثاني</span>
                <h2 class="section-title">المقارنة داخل القطاع — {safe_escape(DOMAIN_LABELS_AR.get(selected_domain, selected_domain))}</h2>
                <p class="section-desc">مقارنة مباشرة لنسبة الشكاوى أو المديح بين جميع شركات القطاع ({len(domain_apps)} شركات) في كل موضوع.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if sector_df.empty:
            empty_sector_msg = (
                f"لا توجد بيانات مقارنة متاحة لقطاع {selected_domain} في الفترة من {start_date_raw} إلى {end_date_raw}."
            )
            st.warning(empty_sector_msg)
        else:
            heatmap_mode = st.radio(
                "المؤشر المعروض في مصفوفة المقارنة:",
                options=["نسبة الشكاوى (%)", "نسبة المديح (%)"],
                horizontal=True,
                key="heatmap_mode_radio",
            )
            value_col = "complaint_pct" if heatmap_mode == "نسبة الشكاوى (%)" else "praise_pct"

            pivots = compute_heatmap_pivots(sector_df, domain_apps, value_col, min_n=MIN_N_HEATMAP)
            insights = compute_sector_insights(
                domain_filtered, sector_df, value_col=value_col, min_n=MIN_N_HEATMAP
            )

            if insights:
                metric_word = "متوسط الشكاوى" if value_col == "complaint_pct" else "متوسط المديح"
                st.markdown(
                    f"""
                    <div class="insight-strip">
                        <div class="insight-pill">
                            <div class="insight-pill-label">أعلى موضوع في {safe_escape(metric_word)}</div>
                            <div class="insight-pill-val">{safe_escape(insights['hottest_topic'])} ({insights['hottest_val']:.1f}%)</div>
                        </div>
                        <div class="insight-pill">
                            <div class="insight-pill-label">الشركة الأفضل أداءً</div>
                            <div class="insight-pill-val">{safe_escape(insights['best_app'])} ({insights['best_app_val']:.1f}%)</div>
                        </div>
                        <div class="insight-pill">
                            <div class="insight-pill-label">نقطة التنافس (أكبر تفاوت بين الشركات)</div>
                            <div class="insight-pill-val">{safe_escape(insights['widest_topic'])} (فارق {insights['widest_spread']:.1f} نقطة)</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            if value_col == "complaint_pct":
                heatmap_guide = (
                    "دليل القراءة: نسبة الشكوى تمثل حصة التقييمات السلبية من إجمالي التعليقات المصنفة تحت هذا الموضوع. "
                    f"الخلايا الأقل من {MIN_N_HEATMAP} تقييمًا تُعرض كـ «—» لعدم كفاية العينة، ومجموع الشكوى والمديح لا يساوي 100% لوجود تقييمات محايدة."
                )
            else:
                heatmap_guide = (
                    "دليل القراءة: نسبة المديح تمثل حصة التقييمات الإيجابية من إجمالي التعليقات المصنفة تحت هذا الموضوع. "
                    f"الخلايا الأقل من {MIN_N_HEATMAP} تقييمًا تُعرض كـ «—» لعدم كفاية العينة."
                )

            st.markdown(
                f'<div class="heatmap-guide">{safe_escape(heatmap_guide)}</div>',
                unsafe_allow_html=True,
            )

            fig_heat = build_heatmap_chart(
                pivots=pivots,
                value_col=value_col,
                metric_label=heatmap_mode,
                min_n=MIN_N_HEATMAP,
            )
            st.plotly_chart(fig_heat, width="stretch", config={"displayModeBar": False})

    # =======================================================================
    # SECTION 3: Dynamic Competitive Gaps
    # =======================================================================
    if active_section == 3:
        st.markdown(
            f"""
            <div class="section-header">
                <span class="section-tag">القسم الثالث</span>
                <h2 class="section-title">الفجوات التنافسية — {safe_escape(DOMAIN_LABELS_AR.get(selected_domain, selected_domain))}</h2>
                <p class="section-desc">
                    مقارنة صافي الانطباع (نسبة المديح − نسبة الشكاوى) لكل موضوع بعينة ≥ {MIN_N_GAP} تقييم.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        gap_mode = st.radio(
            "نطاق المقارنة:",
            options=[
                f"مقارنة {selected_app} بجميع شركات القطاع",
                "أوسع فجوات السوق (الأقوى مقابل الأضعف)",
            ],
            horizontal=True,
            key="gap_mode_radio",
        )

        if gap_mode.startswith("مقارنة"):
            vs_df = compute_app_vs_sector_gaps(sector_df, selected_app, min_n_gap=MIN_N_GAP)
            if vs_df.empty:
                st.info(
                    f"لا توجد مواضيع بعينة كافية (≥ {MIN_N_GAP} تقييم) لمقارنة {selected_app} بباقي شركات القطاع في الفترة المحددة."
                )
            else:
                fig_vs = build_app_vs_sector_chart(vs_df, selected_app)
                st.plotly_chart(fig_vs, width="stretch", config={"displayModeBar": False})

                for _, row in vs_df.iterrows():
                    app_net_val = float(row["app_net"])
                    peers_net_val = float(row["peers_net"])
                    best_net_val = float(row["best_peer_net"])
                    app_tier = classify_net_sentiment(app_net_val)
                    peers_tier = classify_net_sentiment(peers_net_val)
                    best_tier = classify_net_sentiment(best_net_val)
                    app_badge = render_net_action_badge_html(app_net_val)
                    peers_badge = render_net_action_badge_html(peers_net_val)
                    best_badge = render_net_action_badge_html(best_net_val)

                    gap_p = float(row["gap_vs_peers"])
                    gap_pill_bg = "#FBECE6" if gap_p < 0 else "#EFF7F5"
                    gap_pill_bd = "#F0C7B8" if gap_p < 0 else "#C6E2DB"
                    gap_pill_col = "#B4491F" if gap_p < 0 else "#0F6B5C"
                    gap_pill_txt = (
                        f"متأخر عن باقي القطاع: {gap_p:.1f} نقطة"
                        if gap_p < 0
                        else f"متفوق على باقي القطاع: +{gap_p:.1f} نقطة"
                    )

                    is_app_best = float(row["gap_vs_best"]) <= 0
                    app_card_style = (
                        "background:#EFF7F5;border:1.5px solid #0F6B5C;"
                        if is_app_best
                        else "background:#FCFBF8;border:1.5px solid #2D4F8A;"
                    )
                    best_card_style = (
                        "background:#EFF7F5;border:1.5px solid #0F6B5C;"
                        if not is_app_best
                        else "background:#F7F6F2;border:1px solid #E2DFD7;"
                    )
                    pill_base = "display:inline-block;padding:2px 10px;border-radius:999px;font-size:0.78rem;font-weight:700;margin-bottom:6px;"
                    app_title_pill = f"background:#EAEFF7;border:1px solid #C9D7EC;color:#2D4F8A;{pill_base}"
                    peers_title_pill = f"background:#FDF7EC;border:1px solid #F0DFBE;color:#8A5A12;{pill_base}"
                    best_title_pill = f"background:#EFF7F5;border:1px solid #C6E2DB;color:#0F6B5C;{pill_base}"

                    st.markdown(
                        f'<div class="gap-card">'
                        f'<div class="gap-card-head">'
                        f'<span class="gap-topic">{safe_escape(row["topic_label"])}</span>'
                        f'<span class="gap-diff-pill" style="background:{gap_pill_bg};border-color:{gap_pill_bd};color:{gap_pill_col};" dir="ltr">{gap_pill_txt}</span>'
                        f'</div>'
                        f'<div class="gap-compare-grid-3">'
                        f'<div class="gap-side" style="{app_card_style}">'
                        f'<div><span style="{app_title_pill}">الشركة المختارة: {safe_escape(selected_app)} ({int(row["app_n"]):,} تقييم)</span></div>'
                        f'<div class="gap-side-value">{row["app_complaint_pct"]:.1f}% شكاوى · {row["app_praise_pct"]:.1f}% مديح</div>'
                        f'<div style="font-size:0.82rem;margin-top:4px;">صافي الانطباع: <strong style="color:{app_tier["color"]};" dir="ltr">{app_tier["signed"]}</strong> {app_badge}</div>'
                        f'</div>'
                        f'<div class="gap-side" style="background:#F7F6F2;border:1px solid #E2DFD7;">'
                        f'<div><span style="{peers_title_pill}">متوسط باقي القطاع ({int(row["peers_count"])} شركات · {int(row["peers_n"]):,} تقييم)</span></div>'
                        f'<div class="gap-side-value">{row["peers_complaint_pct"]:.1f}% شكاوى · {row["peers_praise_pct"]:.1f}% مديح</div>'
                        f'<div style="font-size:0.82rem;margin-top:4px;">صافي الانطباع: <strong style="color:{peers_tier["color"]};" dir="ltr">{peers_tier["signed"]}</strong> {peers_badge}</div>'
                        f'</div>'
                        f'<div class="gap-side" style="{best_card_style}">'
                        f'<div><span style="{best_title_pill}">أقوى منافس: {safe_escape(row["best_peer_app"])} ({int(row["best_peer_n"]):,} تقييم)</span></div>'
                        f'<div class="gap-side-value" style="color:#0F6B5C;">{row["best_peer_complaint_pct"]:.1f}% شكاوى · {row["best_peer_praise_pct"]:.1f}% مديح</div>'
                        f'<div style="font-size:0.82rem;margin-top:4px;">صافي الانطباع: <strong style="color:{best_tier["color"]};" dir="ltr">{best_tier["signed"]}</strong> {best_badge}</div>'
                        f'</div>'
                        f'</div>'
                        f'<p class="gap-sentence"><strong>الخلاصة:</strong> {safe_escape(row["sentence"])}</p>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
        else:
            domain_gaps = compute_dynamic_gaps(
                sector_df, min_n_gap=MIN_N_GAP, min_gap_points=MIN_GAP_POINTS
            )

            if domain_gaps.empty:
                empty_gaps_msg = (
                    f"لا توجد فجوات تنافسية تتجاوز {MIN_GAP_POINTS:.0f} نقطة (بعينة ≥ {MIN_N_GAP} تقييم لكل شركة) "
                    f"في قطاع {DOMAIN_LABELS_AR.get(selected_domain, selected_domain)} خلال الفترة المحددة."
                )
                st.info(empty_gaps_msg)
            else:
                only_selected_app = st.checkbox(
                    f"إظهار الفجوات المرتبطة بتطبيق {selected_app} فقط",
                    value=False,
                    key="gaps_only_selected_app",
                )
                displayed_gaps = (
                    domain_gaps[
                        (domain_gaps["worst_app"] == selected_app)
                        | (domain_gaps["best_app"] == selected_app)
                    ]
                    if only_selected_app
                    else domain_gaps
                )

                if displayed_gaps.empty:
                    empty_gaps_msg = (
                        f"لا توجد فجوات تنافسية في قطاع {selected_domain} يظهر فيها تطبيق {selected_app} طرفًا أضعف أو أقوى."
                    )
                    st.info(empty_gaps_msg)
                else:
                    fig_gaps = build_gaps_chart(displayed_gaps)
                    st.plotly_chart(fig_gaps, width="stretch", config={"displayModeBar": False})

                    for _, row in displayed_gaps.iterrows():
                        is_related = row["worst_app"] == selected_app or row["best_app"] == selected_app
                        card_cls = "gap-card highlight-app" if is_related else "gap-card"
                        worst_net_val = float(row["worst_net"])
                        best_net_val = float(row["best_net"])
                        worst_net_str, _ = format_net_sentiment(worst_net_val)
                        best_net_str, _ = format_net_sentiment(best_net_val)
                        worst_tier = classify_net_sentiment(worst_net_val)
                        best_tier = classify_net_sentiment(best_net_val)
                        worst_badge = render_net_action_badge_html(worst_net_val)
                        best_badge = render_net_action_badge_html(best_net_val)
                        st.markdown(
                            f"""
                            <div class="{card_cls}">
                                <div class="gap-card-head">
                                    <span class="gap-topic">{safe_escape(row['topic_label'])}</span>
                                    <span class="gap-diff-pill">الفجوة بين الشركتين: {row['gap_size']:.1f} نقطة</span>
                                </div>
                                <div class="gap-compare-grid">
                                    <div class="gap-side gap-side-weak">
                                        <div class="gap-side-title">الأضعف في الموضوع ({int(row['worst_n']):,} تقييم)</div>
                                        <div class="gap-side-value" style="color:#B4491F;">
                                            {safe_escape(row['worst_app'])} — {row['worst_complaint_pct']:.1f}% شكاوى · {row['worst_praise_pct']:.1f}% مديح
                                        </div>
                                        <div style="font-size:0.83rem;margin-top:0.35rem;color:#182026;font-variant-numeric:tabular-nums;">
                                            صافي الانطباع (المديح − الشكاوى): <strong style="color:{worst_tier['color']};" dir="ltr">{worst_net_str}</strong> {worst_badge}
                                        </div>
                                    </div>
                                    <div class="gap-side gap-side-strong">
                                        <div class="gap-side-title">الأقوى في الموضوع ({int(row['best_n']):,} تقييم)</div>
                                        <div class="gap-side-value" style="color:#0F6B5C;">
                                            {safe_escape(row['best_app'])} — {row['best_complaint_pct']:.1f}% شكاوى · {row['best_praise_pct']:.1f}% مديح
                                        </div>
                                        <div style="font-size:0.83rem;margin-top:0.35rem;color:#182026;font-variant-numeric:tabular-nums;">
                                            صافي الانطباع (المديح − الشكاوى): <strong style="color:{best_tier['color']};" dir="ltr">{best_net_str}</strong> {best_badge}
                                        </div>
                                    </div>
                                </div>
                                <p class="gap-sentence">
                                    <strong>الخلاصة:</strong> {safe_escape(row['sentence'])}
                                </p>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                    with st.expander("عرض الجدول التفصيلي للفجوات التنافسية"):
                        table_df = displayed_gaps[
                            [
                                "topic_label",
                                "worst_app",
                                "worst_complaint_pct",
                                "worst_praise_pct",
                                "worst_net",
                                "worst_n",
                                "best_app",
                                "best_complaint_pct",
                                "best_praise_pct",
                                "best_net",
                                "best_n",
                                "gap_size",
                                "sentence",
                            ]
                        ].rename(
                            columns={
                                "topic_label": "الموضوع",
                                "worst_app": "الشركة الأضعف",
                                "worst_complaint_pct": "شكاوى الأضعف (%)",
                                "worst_praise_pct": "مديح الأضعف (%)",
                                "worst_net": "صافي انطباع الأضعف",
                                "worst_n": "عينة الأضعف",
                                "best_app": "الشركة الأقوى",
                                "best_complaint_pct": "شكاوى الأقوى (%)",
                                "best_praise_pct": "مديح الأقوى (%)",
                                "best_net": "صافي انطباع الأقوى",
                                "best_n": "عينة الأقوى",
                                "gap_size": "الفجوة (نقطة)",
                                "sentence": "الملخص التفسيري",
                            }
                        )
                        st.dataframe(table_df, width="stretch", hide_index=True)

    # =======================================================================
    # SECTION 4: Net Sentiment Assessment (Standalone Section)
    # =======================================================================
    if active_section == 4:
        st.markdown(
            f"""
            <div class="section-header">
                <span class="section-tag">القسم الرابع</span>
                <h2 class="section-title">الحالة الحالية لمؤسسات القطاع — {safe_escape(DOMAIN_LABELS_AR.get(selected_domain, selected_domain))}</h2>
                <p class="section-desc">مستوى كل شركة لاتخاذ الإجراءات اللازمة (أثناء الفترة الزمنية المحددة من {safe_escape(start_date_raw)} إلى {safe_escape(end_date_raw)})</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="scale-grid">'
            '<div class="scale-pill" style="background:#EFF7F5;border:1px solid #C6E2DB;color:#0F6B5C;">'
            '<strong>ممتاز (من +50 فأعلى)</strong><br>رضا عالي<br>شكاوى محدودة</div>'
            '<div class="scale-pill" style="background:#EAEFF7;border:1px solid #D3DCEB;color:#2D4F8A;">'
            '<strong>جيد (+20 إلى +49.9)</strong><br>رضا غالب<br>شكاوى متوسطة</div>'
            '<div class="scale-pill" style="background:#FDF7EC;border:1px solid #F0DFBE;color:#9E6312;">'
            '<strong>ضعيف — يحتاج تدخل (0 إلى +19.9)</strong><br>رضا قليل<br>شكاوى مرتفعة</div>'
            '<div class="scale-pill" style="background:#FDF4F0;border:1px solid #F2D2C6;color:#B4491F;">'
            '<strong>حرج / سيء (أقل من 0)</strong><br>رضا قليل جدًا<br>شكاوى مرتفعة جدًا</div>'
            '</div>',
            unsafe_allow_html=True,
        )

        assessment_items = compute_sector_sentiment_assessment(domain_filtered)
        if not assessment_items:
            st.info(
                f"لا توجد بيانات كافية لتقييم صافي الانطباع في قطاع {DOMAIN_LABELS_AR.get(selected_domain, selected_domain)} خلال الفترة المحددة."
            )
        else:
            assess_cards = []
            for item in assessment_items:
                sel_cls = "assess-card selected-app" if item["app_name"] == selected_app else "assess-card"
                assess_cards.append(
                    f'<div class="{sel_cls}" style="border-top:3px solid {item["color"]};">'
                    f'<div class="assess-head">'
                    f'<span class="assess-app">{safe_escape(item["app_name"])}</span>'
                    f'<span class="assess-badge" style="background:{item["bg"]};border:1px solid {item["border"]};color:{item["color"]};">{safe_escape(item["label"])}</span>'
                    f'</div>'
                    f'<div class="assess-score" style="color:{item["color"]};" dir="ltr">{item["signed"]}</div>'
                    f'<div class="assess-meta">المديح: {item["praise_pct"]:.1f}% · الشكاوى: {item["complaint_pct"]:.1f}% · العينة: {item["total_reviews"]:,}</div>'
                    f'<div class="assess-advice">{safe_escape(item["advice"])}</div>'
                    f'</div>'
                )
            st.markdown(f'<div class="assess-grid">{"".join(assess_cards)}</div>', unsafe_allow_html=True)

    # =======================================================================
    # SECTION 5: Leading Company in Sector & Key Strengths
    # =======================================================================
    if active_section == 5:
        st.markdown(
            f"""
            <div class="section-header">
                <span class="section-tag">القسم الخامس</span>
                <h2 class="section-title">الشركة المتصدرة في القطاع — {safe_escape(DOMAIN_LABELS_AR.get(selected_domain, selected_domain))}</h2>
                <p class="section-desc">
                    استنتاج مبني على مقارنة صافي الانطباع (المديح − الشكاوى) ومتوسط التقييم ونقاط التفوق عبر جميع شركات القطاع في الفترة المحددة.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        champion_info = compute_sector_champion(domain_filtered, sector_df, min_n=MIN_N_HEATMAP)
        if not champion_info:
            st.info(
                f"لا توجد بيانات كافية لتحديد أقوى شركة في قطاع {DOMAIN_LABELS_AR.get(selected_domain, selected_domain)} خلال الفترة المحددة."
            )
        else:
            champ = champion_info["champion"]
            runner_up = champion_info["runner_up"]
            lead_margin = champion_info["lead_margin"]
            strengths = champion_info["strengths"]
            champ_net_val = float(champ["net_sentiment"])
            champ_net_str, _ = format_net_sentiment(champ_net_val)
            champ_tier = classify_net_sentiment(champ_net_val)
            champ_badge = render_net_action_badge_html(champ_net_val)

            if runner_up is not None:
                summary_line = (
                    f"تتصدر شركة <strong>{safe_escape(champ['app_name'])}</strong> قطاع {safe_escape(selected_domain)} "
                    f"بأعلى صافي انطباع (<span dir='ltr'><strong>{champ_net_str}</strong></span> {champ_badge}) "
                    f"ومتوسط تقييم <strong>{champ['avg_rating']:.2f} / 5.00</strong>، متفوقةً على أقرب منافس "
                    f"(<strong>{safe_escape(runner_up['app_name'])}</strong>) بفارق <strong>{lead_margin:.1f} نقطة</strong>."
                )
            else:
                summary_line = (
                    f"تتصدر شركة <strong>{safe_escape(champ['app_name'])}</strong> قطاع {safe_escape(selected_domain)} "
                    f"بصافي انطباع (<span dir='ltr'><strong>{champ_net_str}</strong></span> {champ_badge}) ومتوسط تقييم <strong>{champ['avg_rating']:.2f} / 5.00</strong>."
                )

            strengths_cards_html = ""
            if strengths:
                cards = []
                for st_item in strengths:
                    leader_tag = (
                        ' · <span style="color:#0F6B5C;font-weight:700;">الأفضل في القطاع</span>'
                        if st_item["is_sector_leader"]
                        else ""
                    )
                    st_net_val = float(st_item["net_sentiment"])
                    st_net_str, st_net_desc = format_net_sentiment(st_net_val)
                    st_tier = classify_net_sentiment(st_net_val)
                    cards.append(
                        f'<div class="strength-item" style="border-inline-start:3px solid {st_tier["color"]};">'
                        f'<div class="strength-title">{safe_escape(st_item["topic_label"])}</div>'
                        f'<div class="strength-meta">'
                        f'نسبة المديح: <strong style="color:#0F6B5C;">{st_item["praise_pct"]:.1f}%</strong>'
                        f' · الشكاوى: {st_item["complaint_pct"]:.1f}%'
                        f' · العينة: {st_item["total_reviews"]:,}{leader_tag}'
                        f'</div>'
                        f'<div class="strength-net-pill" style="background:{st_tier["bg"]};border-color:{st_tier["border"]};color:{st_tier["color"]};">'
                        f'صافي الانطباع: <span dir="ltr">{st_net_str}</span> · {safe_escape(st_net_desc)}</div>'
                        f'</div>'
                    )
                strengths_cards_html = (
                    '<div style="font-size:0.9rem;font-weight:700;margin-bottom:0.5rem;color:#182026;">أبرز مميزاتها ونقاط قوتها:</div>'
                    f'<div class="strengths-grid">{"".join(cards)}</div>'
                )

            st.markdown(
                f"""
                <div class="champion-card">
                    <div class="champion-head">
                        <div class="champion-name">{safe_escape(champ['app_name'])}</div>
                        <span class="champion-badge">المركز #1 — أقوى شركة في القطاع</span>
                    </div>
                    <div class="champion-metrics">
                        <div class="champion-metric-box">
                            <div class="champion-metric-label">صافي الانطباع</div>
                            <div class="champion-metric-val" style="color:{champ_tier['color']};" dir="ltr">{champ_net_str}</div>
                            <div style="margin-top:0.25rem;">{champ_badge}</div>
                        </div>
                        <div class="champion-metric-box">
                            <div class="champion-metric-label">نسبة المديح</div>
                            <div class="champion-metric-val" style="color:#0F6B5C;">{champ['praise_pct']:.1f}%</div>
                        </div>
                        <div class="champion-metric-box">
                            <div class="champion-metric-label">نسبة الشكاوى</div>
                            <div class="champion-metric-val" style="color:#B4491F;">{champ['complaint_pct']:.1f}%</div>
                        </div>
                        <div class="champion-metric-box">
                            <div class="champion-metric-label">متوسط التقييم</div>
                            <div class="champion-metric-val" style="color:#2D4F8A;">{champ['avg_rating']:.2f} / 5.00</div>
                        </div>
                    </div>
                    <div class="champion-summary">{summary_line}</div>
                    {strengths_cards_html}
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ---------------- Lazy Standalone HTML Export ----------------
    with export_container:
        if st.button("تجهيز تقرير HTML للتنزيل", width="stretch"):
            # Populate all 5 sections lazily if user exported from a single tab
            if fig_top is None and not app_filtered.empty:
                sb_exp, _, _ = compute_top_problems(app_filtered, exclude_generic=True, top_n=5)
                if not sb_exp.empty:
                    fig_top = build_top_problems_chart(sb_exp, view_mode="share")
            if fig_trend is None and not app_filtered.empty:
                m_exp = compute_monthly_trend(app_filtered, start_date_raw, end_date_raw)
                if not m_exp.empty and int(m_exp["total"].sum()) > 0:
                    fig_trend = build_monthly_trend_chart(m_exp, metric_mode="pct")
            if sw_info is None and not app_filtered.empty:
                sw_info = compute_app_strengths_and_weaknesses(app_filtered, min_n=MIN_N_HEATMAP, top_n=4)
            if fig_heat is None and not sector_df.empty:
                piv_exp = compute_heatmap_pivots(sector_df, domain_apps, "complaint_pct", min_n=MIN_N_HEATMAP)
                insights = compute_sector_insights(domain_filtered, sector_df, value_col="complaint_pct", min_n=MIN_N_HEATMAP)
                heatmap_guide = (
                    "دليل القراءة: نسبة الشكوى تمثل حصة التقييمات السلبية من إجمالي التعليقات المصنفة تحت هذا الموضوع. "
                    f"الخلايا الأقل من {MIN_N_HEATMAP} تقييمًا تُعرض كـ «—» لعدم كفاية العينة، ومجموع الشكوى والمديح لا يساوي 100% لوجود تقييمات محايدة."
                )
                fig_heat = build_heatmap_chart(piv_exp, "complaint_pct", "نسبة الشكاوى (%)", min_n=MIN_N_HEATMAP)
            if displayed_gaps.empty and not sector_df.empty:
                displayed_gaps = compute_dynamic_gaps(sector_df, min_n_gap=MIN_N_GAP, min_gap_points=MIN_GAP_POINTS)
                if not displayed_gaps.empty and fig_gaps is None:
                    fig_gaps = build_gaps_chart(displayed_gaps)
            if not assessment_items:
                assessment_items = compute_sector_sentiment_assessment(domain_filtered)
            if not champion_info:
                champion_info = compute_sector_champion(domain_filtered, sector_df, min_n=MIN_N_HEATMAP)
            report_html = build_standalone_html_report(
                domain_label=DOMAIN_LABELS_AR.get(selected_domain, selected_domain),
                selected_app=selected_app,
                date_preset=period_duration_ar,
                start_date=str(start_date_raw),
                end_date=str(end_date_raw),
                window_review_count=window_review_count,
                n_domains=n_domains,
                n_apps=n_apps,
                kpis=kpis,
                fig_top=fig_top,
                fig_trend=fig_trend,
                sw_info=sw_info if not app_filtered.empty else None,
                fig_heat=fig_heat,
                insights=insights,
                value_col=value_col,
                heatmap_guide=heatmap_guide,
                fig_gaps=fig_gaps,
                gaps_df=displayed_gaps,
                assessment_items=assessment_items,
                champion_info=champion_info,
                is_common_covered=is_common_covered,
                generic_excluded=exclude_generic,
                data_last_date=str(max_date),
                empty_app_msg=empty_app_msg,
                empty_sector_msg=empty_sector_msg,
                empty_gaps_msg=empty_gaps_msg,
            )
            safe_app = selected_app.replace(" ", "_")
            safe_domain = selected_domain.replace(" ", "_")
            st.download_button(
                label="تنزيل ملف التقرير (HTML)",
                data=report_html.encode("utf-8"),
                file_name=f"report_{safe_domain}_{safe_app}_{start_date_raw}_{end_date_raw}.html",
                mime="text/html",
                width="stretch",
            )
