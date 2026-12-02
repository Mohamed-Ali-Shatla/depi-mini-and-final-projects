"""Standalone, offline-ready RTL HTML report builder with strict HTML escaping."""

from datetime import datetime
from typing import Optional
import pandas as pd
import plotly.graph_objects as go

from .config import MIN_GAP_POINTS, MIN_N_GAP, MIN_N_HEATMAP
from .metrics import (
    classify_net_sentiment,
    format_net_sentiment,
    render_net_action_badge_html,
    safe_escape,
)


def _fig_to_div(fig: Optional[go.Figure], include_plotlyjs: str | bool) -> str:
    if fig is None:
        return ""
    return fig.to_html(
        full_html=False,
        include_plotlyjs=include_plotlyjs,
        config={"displayModeBar": False, "responsive": True},
    )


def build_standalone_html_report(
    *,
    domain_label: str,
    selected_app: str,
    date_preset: str,
    start_date: str,
    end_date: str,
    window_review_count: int,
    n_domains: int,
    n_apps: int,
    kpis: dict[str, object],
    fig_top: Optional[go.Figure],
    fig_trend: Optional[go.Figure],
    sw_info: Optional[dict[str, object]] = None,
    fig_heat: Optional[go.Figure],
    insights: dict[str, object],
    value_col: str,
    heatmap_guide: str,
    fig_gaps: Optional[go.Figure],
    gaps_df: pd.DataFrame,
    assessment_items: Optional[list[dict[str, object]]] = None,
    champion_info: Optional[dict[str, object]] = None,
    is_common_covered: bool,
    generic_excluded: bool,
    data_last_date: str,
    empty_app_msg: str = "",
    empty_sector_msg: str = "",
    empty_gaps_msg: str = "",
) -> str:
    """Build a self-contained, offline-ready RTL HTML report matching on-screen state."""
    plotlyjs_embedded = False
    charts_html: dict[str, str] = {}
    for key, fig in [
        ("top", fig_top),
        ("trend", fig_trend),
        ("heat", fig_heat),
        ("gaps", fig_gaps),
    ]:
        if fig is not None:
            mode: str | bool = "inline" if not plotlyjs_embedded else False
            charts_html[key] = _fig_to_div(fig, include_plotlyjs=mode)
            plotlyjs_embedded = True
        else:
            charts_html[key] = ""

    # Section 1
    if empty_app_msg:
        sec1_body = f'<div class="notice warn">{safe_escape(empty_app_msg)}</div>'
    else:
        top_block = (
            f'<div class="card"><div class="card-title">أهم 5 مشاكل في الشكاوى</div>'
            f'<div class="card-sub">نسبة كل موضوع من شكاوى الشركة ومستوى الخطورة</div>'
            f'{charts_html["top"]}</div>'
            if charts_html["top"]
            else '<div class="notice info">لا توجد شكاوى مسجلة في الفترة المحددة.</div>'
        )
        trend_block = (
            f'<div class="card"><div class="card-title">الاتجاه الزمني للشكاوى على مدار الشهور</div>'
            f'<div class="card-sub">تتبع شهري مع تمييز الأشهر الجزئية أو ذات العينة الصغيرة</div>'
            f'{charts_html["trend"]}</div>'
            if charts_html["trend"]
            else '<div class="notice info">لا توجد بيانات شهرية كافية لرسم الاتجاه الزمني.</div>'
        )
        sw_html = ""
        if sw_info:
            ov_tier = sw_info["overall_tier"]
            ov_badge = render_net_action_badge_html(float(sw_info["overall_kpis"]["net_sentiment"]))

            def _sw_items(items_list: list[dict[str, object]]) -> str:
                out = []
                for it in items_list:
                    b_html = render_net_action_badge_html(float(it["net_sentiment"]))
                    out.append(
                        f'<div class="sw-item" style="border-inline-start:3px solid {it["color"]};">'
                        f'<div class="sw-item-top"><span class="sw-item-name">{safe_escape(it["topic_label"])}</span>'
                        f'<span><strong style="color:{it["color"]};" dir="ltr">{it["signed"]}</strong> {b_html}</span></div>'
                        f'<div class="sw-item-meta">المديح: {it["praise_pct"]:.1f}% · الشكاوى: {it["complaint_pct"]:.1f}% · العينة: {it["total_reviews"]:,}</div>'
                        f'</div>'
                    )
                return "".join(out)

            sw_html = (
                f'<div class="sw-card">'
                f'<div class="sw-head"><div class="sw-title">تشخيص صافي الانطباع ومميزات ونقاط ضعف {safe_escape(selected_app)}</div>'
                f'<div>صافي الانطباع العام: <strong style="color:{ov_tier["color"]};" dir="ltr">{ov_tier["signed"]}</strong> {ov_badge}</div></div>'
                f'<div style="font-size:0.86rem;background:{ov_tier["bg"]};border:1px solid {ov_tier["border"]};border-radius:7px;padding:7px 11px;margin-bottom:11px;">'
                f'<strong>حالة الشركة:</strong> {safe_escape(ov_tier["advice"])}</div>'
                f'<div class="sw-grid">'
                f'<div><div class="sw-col-title" style="color:#0F6B5C;">أبرز المميزات ونقاط القوة</div>{_sw_items(sw_info["strengths"])}</div>'
                f'<div><div class="sw-col-title" style="color:#B4491F;">أبرز نقاط الضعف ومجالات التدخل</div>{_sw_items(sw_info["weaknesses"])}</div>'
                f'</div></div>'
            )

        sec1_body = f'<div class="two-col">{top_block}{trend_block}</div>{sw_html}'

    # Section 2
    if empty_sector_msg:
        sec2_body = f'<div class="notice warn">{safe_escape(empty_sector_msg)}</div>'
    else:
        insights_html = ""
        if insights:
            metric_word = "متوسط الشكاوى" if value_col == "complaint_pct" else "متوسط المديح"
            insights_html = f"""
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
            """
        guide_block = (
            f'<div class="guide">{safe_escape(heatmap_guide)}</div>' if heatmap_guide else ""
        )
        sec2_body = (
            insights_html
            + guide_block
            + f'<div class="card">{charts_html["heat"]}</div>'
        )

    # Section 3
    if empty_gaps_msg:
        sec3_body = f'<div class="notice info">{safe_escape(empty_gaps_msg)}</div>'
    else:
        gap_cards = []
        for _, row in gaps_df.iterrows():
            is_related = row["worst_app"] == selected_app or row["best_app"] == selected_app
            cls = "gap-card highlight-app" if is_related else "gap-card"
            w_val = float(row["worst_net"])
            b_val = float(row["best_net"])
            worst_net_str, _ = format_net_sentiment(w_val)
            best_net_str, _ = format_net_sentiment(b_val)
            w_tier = classify_net_sentiment(w_val)
            b_tier = classify_net_sentiment(b_val)
            w_badge = render_net_action_badge_html(w_val)
            b_badge = render_net_action_badge_html(b_val)
            gap_cards.append(
                f"""
                <div class="{cls}">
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
                            <div style="font-size:0.83rem;margin-top:5px;color:#182026;font-variant-numeric:tabular-nums;">
                                صافي الانطباع (المديح − الشكاوى): <strong style="color:{w_tier['color']};" dir="ltr">{worst_net_str}</strong> {w_badge}
                            </div>
                        </div>
                        <div class="gap-side gap-side-strong">
                            <div class="gap-side-title">الأقوى في الموضوع ({int(row['best_n']):,} تقييم)</div>
                            <div class="gap-side-value" style="color:#0F6B5C;">
                                {safe_escape(row['best_app'])} — {row['best_complaint_pct']:.1f}% شكاوى · {row['best_praise_pct']:.1f}% مديح
                            </div>
                            <div style="font-size:0.83rem;margin-top:5px;color:#182026;font-variant-numeric:tabular-nums;">
                                صافي الانطباع (المديح − الشكاوى): <strong style="color:{b_tier['color']};" dir="ltr">{best_net_str}</strong> {b_badge}
                            </div>
                        </div>
                    </div>
                    <p class="gap-sentence"><strong>الخلاصة:</strong> {safe_escape(row['sentence'])}</p>
                </div>
                """
            )
        sec3_body = (
            f'<div class="card">{charts_html["gaps"]}</div>'
            + "\n".join(gap_cards)
        )

    # Section 4: Net Sentiment Assessment
    scale_html = (
        '<div class="scale-grid">'
        '<div class="scale-pill" style="background:#EFF7F5;border:1px solid #C6E2DB;color:#0F6B5C;"><strong>ممتاز (من +50 فأعلى)</strong><br>رضا عالي<br>شكاوى محدودة</div>'
        '<div class="scale-pill" style="background:#EAEFF7;border:1px solid #D3DCEB;color:#2D4F8A;"><strong>جيد (+20 إلى +49.9)</strong><br>رضا غالب<br>شكاوى متوسطة</div>'
        '<div class="scale-pill" style="background:#FDF7EC;border:1px solid #F0DFBE;color:#9E6312;"><strong>ضعيف — يحتاج تدخل (0 إلى +19.9)</strong><br>رضا قليل<br>شكاوى مرتفعة</div>'
        '<div class="scale-pill" style="background:#FDF4F0;border:1px solid #F2D2C6;color:#B4491F;"><strong>حرج / سيء (أقل من 0)</strong><br>رضا قليل جدًا<br>شكاوى مرتفعة جدًا</div>'
        '</div>'
    )
    if not assessment_items:
        sec4_assess_body = scale_html + '<div class="notice info">لا توجد بيانات كافية لتقييم صافي الانطباع في هذا القطاع.</div>'
    else:
        a_cards = []
        for item in assessment_items:
            sel_cls = "assess-card selected-app" if item["app_name"] == selected_app else "assess-card"
            a_cards.append(
                f'<div class="{sel_cls}" style="border-top:3px solid {item["color"]};">'
                f'<div class="assess-head"><span class="assess-app">{safe_escape(item["app_name"])}</span>'
                f'<span class="assess-badge" style="background:{item["bg"]};border:1px solid {item["border"]};color:{item["color"]};">{safe_escape(item["label"])}</span></div>'
                f'<div class="assess-score" style="color:{item["color"]};" dir="ltr">{item["signed"]}</div>'
                f'<div class="assess-meta">المديح: {item["praise_pct"]:.1f}% · الشكاوى: {item["complaint_pct"]:.1f}% · العينة: {item["total_reviews"]:,}</div>'
                f'<div class="assess-advice">{safe_escape(item["advice"])}</div>'
                f'</div>'
            )
        sec4_assess_body = scale_html + f'<div class="assess-grid">{"".join(a_cards)}</div>'

    # Section 5: Leading Company in Sector
    if not champion_info:
        sec4_body = '<div class="notice info">لا توجد بيانات كافية لتحديد أقوى شركة في هذا القطاع.</div>'
    else:
        champ = champion_info["champion"]
        runner_up = champion_info.get("runner_up")
        lead_margin = champion_info.get("lead_margin", 0.0)
        strengths = champion_info.get("strengths", [])
        c_net_val = float(champ["net_sentiment"])
        c_net_str, _ = format_net_sentiment(c_net_val)
        c_tier = classify_net_sentiment(c_net_val)
        c_badge = render_net_action_badge_html(c_net_val)
        summary_line = (
            f"تتصدر شركة <strong>{safe_escape(champ['app_name'])}</strong> بأعلى صافي انطباع "
            f"(<span dir='ltr'><strong>{c_net_str}</strong></span> {c_badge}) "
            f"ومتوسط تقييم <strong>{champ['avg_rating']:.2f} / 5.00</strong>"
            + (
                f"، متفوقةً على أقرب منافس (<strong>{safe_escape(runner_up['app_name'])}</strong>) بفارق <strong>{lead_margin:.1f} نقطة</strong>."
                if runner_up is not None
                else "."
            )
        )
        s_cards = []
        for st_item in strengths:
            leader_tag = (
                ' · <span style="color:#0F6B5C;font-weight:700;">الأفضل في القطاع</span>'
                if st_item.get("is_sector_leader")
                else ""
            )
            st_net_val = float(st_item["net_sentiment"])
            st_net_str, st_net_desc = format_net_sentiment(st_net_val)
            st_tier = classify_net_sentiment(st_net_val)
            s_cards.append(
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
        s_html = (
            '<div style="font-size:0.9rem;font-weight:700;margin-bottom:8px;">أبرز مميزاتها ونقاط قوتها:</div>'
            f'<div class="strengths-grid">{"".join(s_cards)}</div>'
            if s_cards
            else ""
        )
        sec4_body = f"""
        <div class="champion-card">
            <div class="champion-head">
                <div class="champion-name">{safe_escape(champ['app_name'])}</div>
                <span class="champion-badge">المركز #1 — أقوى شركة في القطاع</span>
            </div>
            <div class="champion-metrics">
                <div class="champion-metric-box"><div class="champion-metric-label">صافي الانطباع</div><div class="champion-metric-val" style="color:{c_tier['color']};" dir="ltr">{c_net_str}</div><div style="margin-top:3px;">{c_badge}</div></div>
                <div class="champion-metric-box"><div class="champion-metric-label">نسبة المديح</div><div class="champion-metric-val" style="color:#0F6B5C;">{champ['praise_pct']:.1f}%</div></div>
                <div class="champion-metric-box"><div class="champion-metric-label">نسبة الشكاوى</div><div class="champion-metric-val" style="color:#B4491F;">{champ['complaint_pct']:.1f}%</div></div>
                <div class="champion-metric-box"><div class="champion-metric-label">متوسط التقييم</div><div class="champion-metric-val" style="color:#2D4F8A;">{champ['avg_rating']:.2f} / 5.00</div></div>
            </div>
            <div class="champion-summary">{summary_line}</div>
            {s_html}
        </div>
        """

    small_badge = (
        '<span class="small-sample-badge">عينة صغيرة</span>'
        if kpis.get("is_small_sample")
        else ""
    )
    kpi_net_val = float(kpis["net_sentiment"])
    kpi_tier = classify_net_sentiment(kpi_net_val)
    kpi_net_badge = render_net_action_badge_html(kpi_net_val)
    generic_note = "مفعّل" if generic_excluded else "غير مفعّل"
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")

    return f"""<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Competitive Analysis — {safe_escape(selected_app)} | {safe_escape(domain_label)}</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: #F7F6F2;
    color: #182026;
    font-family: 'IBM Plex Sans Arabic', 'Segoe UI', Tahoma, Arial, sans-serif;
    line-height: 1.65;
  }}
  main {{ max-width: 1280px; margin: 0 auto; padding: 28px 20px 56px; }}
  .hero-header {{
    background: #FFFFFF; border: 1px solid #E2DFD7; border-top: 4px solid #0F6B5C;
    border-radius: 10px; padding: 20px 24px; margin-bottom: 18px;
  }}
  .hero-kicker {{ font-size: 0.84rem; font-weight: 600; color: #0F6B5C; margin-bottom: 4px; }}
  .hero-title {{ font-size: 1.6rem; font-weight: 700; margin: 0 0 6px; }}
  .hero-sub {{ font-size: 0.92rem; color: #5C676D; margin: 0; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 12px; margin-bottom: 10px; }}
  @media (max-width: 1150px) {{ .kpi-grid {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }} }}
  @media (max-width: 750px) {{ .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
  .kpi-card {{ background: #FFFFFF; border: 1px solid #E2DFD7; border-radius: 10px; padding: 16px 18px; }}
  .kpi-label {{ font-size: 0.84rem; color: #5C676D; margin-bottom: 6px; display:flex; justify-content:space-between; align-items:center; }}
  .kpi-value {{ font-size: 1.65rem; font-weight: 700; font-variant-numeric: tabular-nums; line-height: 1.2; }}
  .kpi-note {{ font-size: 0.8rem; color: #5C676D; margin-top: 5px; font-variant-numeric: tabular-nums; }}
  .kpi-highlight-pill {{ display:inline-flex; align-items:center; margin-top:7px; padding:3px 10px; border-radius:7px; font-size:0.9rem; font-weight:700; font-variant-numeric:tabular-nums; }}
  .kpi-pill-navy {{ background:#EAEFF7; border:1px solid #C9D7EC; color:#2D4F8A; }}
  .kpi-pill-alert {{ background:#FDF4F0; border:1px solid #F0C7B8; color:#B4491F; }}
  .small-sample-badge {{ background:#FDF4F0; border:1px solid #F0C7B8; color:#B4491F; border-radius:999px; padding:1px 8px; font-size:0.72rem; font-weight:700; }}
  .sample-footnote {{ font-size: 0.8rem; color: #5C676D; margin-bottom: 20px; }}
  .kpi-accent-teal {{ border-top: 3px solid #0F6B5C; }}
  .kpi-accent-terracotta {{ border-top: 3px solid #B4491F; }}
  .kpi-accent-navy {{ border-top: 3px solid #2D4F8A; }}
  .kpi-accent-amber {{ border-top: 3px solid #C98322; }}
  .section-header {{ margin: 38px 0 16px; padding-bottom: 9px; border-top: 2px solid #C2BCB0; border-bottom: 1px solid #E2DFD7; }}
  .section-header::before {{ content: ""; display: block; width: 56px; height: 3px; background: #0F6B5C; margin-top: -2px; margin-bottom: 14px; }}
  .section-tag {{ display:inline-block; font-size:0.76rem; font-weight:600; color:#2D4F8A; background:#EAEFF7; border:1px solid #D3DCEB; border-radius:999px; padding:2px 10px; margin-bottom:6px; }}
  .section-title {{ font-size: 1.22rem; font-weight: 700; margin: 0; }}
  .section-desc {{ font-size: 0.88rem; color: #5C676D; margin: 4px 0 0; }}
  .two-col {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }}
  @media (max-width: 960px) {{ .two-col {{ grid-template-columns: 1fr; }} }}
  .card {{ background: #FFFFFF; border: 1px solid #E2DFD7; border-radius: 10px; padding: 16px 18px; margin-bottom: 14px; }}
  .card-title {{ font-size: 1rem; font-weight: 700; margin-bottom: 2px; }}
  .card-sub {{ font-size: 0.82rem; color: #5C676D; margin-bottom: 10px; }}
  .insight-strip {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin-bottom: 12px; }}
  @media (max-width: 900px) {{ .insight-strip {{ grid-template-columns: 1fr; }} }}
  .insight-pill {{ background: #FFFFFF; border: 1px solid #E2DFD7; border-radius: 8px; padding: 11px 14px; }}
  .insight-pill-label {{ font-size: 0.78rem; color: #5C676D; margin-bottom: 3px; }}
  .insight-pill-val {{ font-size: 0.94rem; font-weight: 700; }}
  .guide {{ background: #FFFFFF; border: 1px solid #E2DFD7; border-radius: 8px; padding: 9px 14px; font-size: 0.84rem; color: #5C676D; margin-bottom: 12px; }}
  .gap-card {{ background: #FFFFFF; border: 1px solid #E2DFD7; border-radius: 10px; padding: 16px 18px; margin-bottom: 12px; }}
  .gap-card.highlight-app {{ border: 1.5px solid #2D4F8A; background: #FCFBF8; }}
  .gap-card-head {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px; margin-bottom:12px; padding-bottom:8px; border-bottom:1px solid #EFECE4; }}
  .gap-topic {{ font-size: 1.02rem; font-weight: 700; }}
  .gap-diff-pill {{ background:#FBECE6; border:1px solid #F0C7B8; color:#B4491F; border-radius:999px; padding:3px 12px; font-size:0.83rem; font-weight:700; }}
  .gap-compare-grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; margin-bottom: 12px; }}
  @media (max-width: 750px) {{ .gap-compare-grid {{ grid-template-columns: 1fr; }} }}
  .gap-side {{ border-radius: 8px; padding: 10px 14px; }}
  .gap-side-weak {{ background: #FDF4F0; border: 1px solid #F2D2C6; }}
  .gap-side-strong {{ background: #EFF7F5; border: 1px solid #C6E2DB; }}
  .gap-side-title {{ font-size: 0.78rem; color: #5C676D; margin-bottom: 3px; }}
  .gap-side-value {{ font-size: 0.95rem; font-weight: 700; }}
  .gap-sentence {{ font-size: 0.92rem; background: #F7F6F2; border-radius: 6px; padding: 9px 12px; margin: 0; }}
  .notice {{ border-radius: 8px; padding: 12px 16px; font-size: 0.92rem; margin-bottom: 12px; }}
  .notice.info {{ background: #EAEFF7; border: 1px solid #D3DCEB; color: #2D4F8A; }}
  .notice.warn {{ background: #FDF4F0; border: 1px solid #F2D2C6; color: #B4491F; }}
  .methodology {{
    margin-top: 32px; background: #FFFFFF; border: 1px solid #E2DFD7;
    border-radius: 10px; padding: 16px 20px; font-size: 0.84rem; color: #5C676D;
  }}
  .champion-card {{ background:#FFFFFF; border:1px solid #E2DFD7; border-top:4px solid #0F6B5C; border-radius:10px; padding:18px 20px; margin-bottom:16px; }}
  .champion-head {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px; margin-bottom:12px; }}
  .champion-name {{ font-size:1.35rem; font-weight:700; }}
  .champion-badge {{ background:#EFF7F5; border:1px solid #C6E2DB; color:#0F6B5C; border-radius:999px; padding:3px 12px; font-size:0.82rem; font-weight:700; }}
  .champion-metrics {{ display:grid; grid-template-columns:repeat(4, minmax(0, 1fr)); gap:10px; margin-bottom:12px; }}
  @media (max-width: 900px) {{ .champion-metrics {{ grid-template-columns:repeat(2, minmax(0, 1fr)); }} }}
  .champion-metric-box {{ background:#F7F6F2; border:1px solid #E2DFD7; border-radius:8px; padding:10px 12px; }}
  .champion-metric-label {{ font-size:0.78rem; color:#5C676D; margin-bottom:3px; }}
  .champion-metric-val {{ font-size:1.15rem; font-weight:700; font-variant-numeric:tabular-nums; }}
  .champion-summary {{ font-size:0.94rem; background:#EFF7F5; border:1px solid #C6E2DB; border-radius:8px; padding:11px 14px; margin-bottom:12px; }}
  .strengths-grid {{ display:grid; grid-template-columns:repeat(3, minmax(0, 1fr)); gap:10px; }}
  @media (max-width: 900px) {{ .strengths-grid {{ grid-template-columns:1fr; }} }}
  .strength-item {{ background:#FFFFFF; border:1px solid #E2DFD7; border-inline-start:3px solid #0F6B5C; border-radius:8px; padding:10px 12px; }}
  .strength-title {{ font-size:0.92rem; font-weight:700; margin-bottom:3px; }}
  .strength-meta {{ font-size:0.81rem; color:#5C676D; font-variant-numeric:tabular-nums; }}
  .strength-net-pill {{ display:inline-block; margin-top:6px; padding:2px 9px; border-radius:6px; background:#EFF7F5; border:1px solid #C6E2DB; color:#0F6B5C; font-size:0.84rem; font-weight:700; font-variant-numeric:tabular-nums; }}
  table.rank-table {{ width:100%; border-collapse:collapse; margin-top:10px; font-size:0.86rem; background:#FFFFFF; }}
  table.rank-table th, table.rank-table td {{ border:1px solid #E2DFD7; padding:8px 10px; text-align:right; }}
  table.rank-table th {{ background:#F7F6F2; font-weight:700; }}
  .scale-grid {{ display:grid; grid-template-columns:repeat(4, minmax(0, 1fr)); gap:10px; margin-bottom:12px; }}
  @media (max-width: 900px) {{ .scale-grid {{ grid-template-columns:repeat(2, minmax(0, 1fr)); }} }}
  .scale-pill {{ border-radius:8px; padding:9px 12px; font-size:0.82rem; line-height:1.5; }}
  .assess-grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(230px, 1fr)); gap:12px; margin-bottom:14px; }}
  .assess-card {{ background:#FFFFFF; border:1px solid #E2DFD7; border-radius:10px; padding:14px 16px; }}
  .assess-card.selected-app {{ border:1.5px solid #2D4F8A; }}
  .assess-head {{ display:flex; justify-content:space-between; align-items:center; gap:6px; margin-bottom:6px; }}
  .assess-app {{ font-size:1.02rem; font-weight:700; }}
  .assess-badge {{ border-radius:999px; padding:2px 10px; font-size:0.77rem; font-weight:700; }}
  .assess-score {{ font-size:1.5rem; font-weight:700; font-variant-numeric:tabular-nums; margin-bottom:4px; }}
  .assess-meta {{ font-size:0.8rem; color:#5C676D; margin-bottom:6px; font-variant-numeric:tabular-nums; }}
  .assess-advice {{ font-size:0.83rem; background:#F7F6F2; border-radius:6px; padding:6px 10px; line-height:1.55; }}
  .peers-card {{ background:#FFFFFF; border:1px solid #E2DFD7; border-top:4px solid #2D4F8A; border-radius:10px; padding:18px 20px; margin-bottom:16px; }}
  .peers-head {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px; margin-bottom:12px; padding-bottom:8px; border-bottom:1px solid #EFECE4; }}
  .peers-title {{ font-size:1.12rem; font-weight:700; }}
  .peers-sub {{ font-size:0.82rem; color:#5C676D; }}
  .peer-row {{ background:#F7F6F2; border:1px solid #E2DFD7; border-radius:8px; padding:12px 14px; margin-bottom:10px; }}
  .peer-row:last-child {{ margin-bottom:0; }}
  .peer-row-top {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px; margin-bottom:8px; }}
  .peer-name {{ display:inline-flex; align-items:center; flex-wrap:wrap; gap:10px; font-size:1.05rem; font-weight:700; }}
  .peer-rank-badge {{ background:#EAEFF7; border:1px solid #D3DCEB; color:#2D4F8A; border-radius:999px; padding:2px 10px; font-size:0.8rem; font-weight:700; }}
  .peer-metrics {{ display:grid; grid-template-columns:repeat(4, minmax(0, 1fr)); gap:8px; }}
  @media (max-width: 900px) {{ .peer-metrics {{ grid-template-columns:repeat(2, minmax(0, 1fr)); }} }}
  .peer-metric-box {{ background:#FFFFFF; border:1px solid #E2DFD7; border-radius:7px; padding:8px 10px; }}
  .peer-metric-label {{ font-size:0.76rem; color:#5C676D; margin-bottom:2px; }}
  .peer-metric-val {{ font-size:1.02rem; font-weight:700; font-variant-numeric:tabular-nums; }}
  .sw-card {{ background:#FFFFFF; border:1px solid #E2DFD7; border-radius:10px; padding:16px 18px; margin:12px 0 16px; }}
  .sw-head {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px; padding-bottom:10px; margin-bottom:12px; border-bottom:1px solid #EFECE4; }}
  .sw-title {{ font-size:1.05rem; font-weight:700; }}
  .sw-grid {{ display:grid; grid-template-columns:repeat(2, minmax(0, 1fr)); gap:14px; }}
  @media (max-width: 900px) {{ .sw-grid {{ grid-template-columns:1fr; }} }}
  .sw-col-title {{ font-size:0.92rem; font-weight:700; margin-bottom:8px; }}
  .sw-item {{ background:#F7F6F2; border:1px solid #E2DFD7; border-radius:8px; padding:9px 12px; margin-bottom:8px; }}
  .sw-item:last-child {{ margin-bottom:0; }}
  .sw-item-top {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:6px; margin-bottom:3px; }}
  .sw-item-name {{ font-size:0.9rem; font-weight:700; }}
  .sw-item-meta {{ font-size:0.79rem; color:#5C676D; font-variant-numeric:tabular-nums; }}
  .methodology h3 {{ margin: 0 0 8px; font-size: 0.98rem; color: #182026; }}
  .methodology ul {{ margin: 0; padding-inline-start: 18px; }}
</style>
</head>
<body>
<main>
  <div class="hero-header">
    <div class="hero-kicker">Competitive Analysis · {safe_escape(domain_label)}</div>
    <h1 class="hero-title">{safe_escape(selected_app)}</h1>
    <p class="hero-sub">
      عرض تحليلي لـ <strong>{window_review_count:,}</strong> تقييم في النطاق المختار عبر {n_domains} قطاعات و{n_apps} تطبيقًا،
      للفترة من <strong>{safe_escape(start_date)}</strong> إلى <strong>{safe_escape(end_date)}</strong> ({safe_escape(date_preset)}).
    </p>
  </div>

  <div class="kpi-grid">
    <div class="kpi-card kpi-accent-navy">
      <div class="kpi-label"><span>إجمالي تقييمات العينة ({safe_escape(selected_app)})</span>{small_badge}</div>
      <div class="kpi-value">{kpis['total_reviews']:,}</div>
      <div class="kpi-highlight-pill kpi-pill-navy">متوسط التقييم: {kpis['avg_rating']:.2f} / 5.00</div>
    </div>
    <div class="kpi-card" style="border-top: 3px solid {kpi_tier['color']};">
      <div class="kpi-label"><span>صافي الانطباع وحالة الشركة</span></div>
      <div class="kpi-value" style="color:{kpi_tier['color']};" dir="ltr">{kpi_tier['signed']}</div>
      <div style="margin-top:5px;">{kpi_net_badge}</div>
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
    كما أن مجموع نسبة الشكاوى ونسبة المديح قد لا يساوي 100% لوجود تقييمات محايدة (Neutral).
  </div>

  <div class="section-header">
    <span class="section-tag">القسم الأول</span>
    <h2 class="section-title">تحليل شركة لوحدها — {safe_escape(selected_app)}</h2>
    <p class="section-desc">أهم 5 مشاكل تواجه المستخدمين وتطور الشكاوى شهريًا خلال الفترة المحددة.</p>
  </div>
  {sec1_body}

  <div class="section-header">
    <span class="section-tag">القسم الثاني</span>
    <h2 class="section-title">المقارنة داخل القطاع — {safe_escape(domain_label)}</h2>
    <p class="section-desc">مقارنة مباشرة بين جميع شركات القطاع في كل موضوع.</p>
  </div>
  {sec2_body}

  <div class="section-header">
    <span class="section-tag">القسم الثالث</span>
    <h2 class="section-title">الفجوات التنافسية — {safe_escape(domain_label)}</h2>
    <p class="section-desc">مقارنة صافي الانطباع (المديح − الشكاوى) بين أفضل وأضعف شركة في كل موضوع.</p>
  </div>
  {sec3_body}

  <div class="section-header">
    <span class="section-tag">القسم الرابع</span>
    <h2 class="section-title">الحالة الحالية لمؤسسات القطاع — {safe_escape(domain_label)}</h2>
    <p class="section-desc">مستوى كل شركة لاتخاذ الإجراءات اللازمة (أثناء الفترة الزمنية المحددة من {safe_escape(start_date)} إلى {safe_escape(end_date)})</p>
  </div>
  {sec4_assess_body}

  <div class="section-header">
    <span class="section-tag">القسم الخامس</span>
    <h2 class="section-title">الشركة المتصدرة في القطاع — {safe_escape(domain_label)}</h2>
    <p class="section-desc">استنتاج مبني على مقارنة صافي الانطباع ومتوسط التقييم ونقاط التفوق عبر شركات القطاع.</p>
  </div>
  {sec4_body}

  <div class="methodology">
    <h3>ملاحظات المنهجية</h3>
    <ul>
      <li>الفترة المستخدمة: من {safe_escape(start_date)} إلى {safe_escape(end_date)} ({safe_escape(date_preset)}) — أحدث تاريخ في البيانات: {safe_escape(data_last_date)}.</li>
      <li>استبعاد التصنيفات العامة في أهم 5 مشاكل: {safe_escape(generic_note)}.</li>
      <li>حدود العينة الدنيا: إخفاء خلايا الخريطة الحرارية الأقل من {MIN_N_HEATMAP} تقييمًا، وحساب الفجوات فقط عند توفر ≥ {MIN_N_GAP} تقييمًا وبفارق ≥ {MIN_GAP_POINTS:.0f} نقطة في صافي الانطباع.</li>
      <li>مجموع نسبة الشكاوى ونسبة المديح لا يساوي 100% دائمًا بسبب وجود التقييمات المحايدة (تقييم 3 نجوم).</li>
      <li>تم توليد هذا التقرير في {generated_at} ويعمل بالكامل دون اتصال بالإنترنت.</li>
    </ul>
  </div>
</main>
</body>
</html>
"""
