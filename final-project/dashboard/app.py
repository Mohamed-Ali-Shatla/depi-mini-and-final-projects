from datetime import timedelta
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Competitive Analysis Dashboard", page_icon="📊", layout="wide")

DOMAINS_APPS = {
    "Telecom": ["Vodafone Egypt", "Orange Egypt", "WE"],
    "Payments": ["Etisalat Cash", "Instapay", "Fawry"],
    "Banking": ["NBE", "CIB", "Banque Misr"],
    "E-commerce": ["Amazon", "Jumia", "Noon"],
    "Transport Services": ["Uber", "inDrive", "Careem", "DiDi"],
}

TOPICS_BY_DOMAIN = {
    "Telecom": ["العروض والخصومات ومصداقية الأسعار", "الباقات واستهلاك الرصيد والإنترنت", "جودة الشبكة والتغطية", "خدمة العملاء والدعم الفني"],
    "Payments": ["فشل التحويل وتعليق الأموال", "تسجيل الدخول وكلمة المرور وOTP", "استقرار التطبيق وتوافق الأجهزة", "خدمة العملاء والدعم الفني"],
    "Banking": ["ماكينات الصراف الآلي والبطاقات", "تسجيل الدخول بالبصمة", "تسجيل الدخول وكلمة المرور وOTP", "استقرار التطبيق وتوافق الأجهزة"],
    "E-commerce": ["الشحن ومواعيد التوصيل والتأخير", "سياسة الاسترجاع واسترداد الأموال", "جودة المنتجات ومطابقتها للمواصفات", "خيارات الدفع وتأكيد الطلب"],
    "Transport Services": ["إلغاء الرحلات وتأخر الكباتن", "التسعير ومطالبات الأجرة وزيادة التكلفة", "سلوك السائقين والتعامل مع العملاء", "استقرار التطبيق وتوافق الأجهزة"],
}


def resolve_csv_path(filename):
    cur = Path.cwd()
    candidates = [cur / "data" / "processed" / filename, cur.parent / "data" / "processed" / filename, cur / filename]
    for p in [cur, *cur.parents]:
        candidates.extend([p / "data" / "processed" / filename, p / filename])
    seen = set()
    for path in candidates:
        r = path.resolve()
        if r not in seen:
            seen.add(r)
            if r.exists() and r.is_file():
                return r
    return None


def make_mock_data():
    rng = np.random.default_rng(42)
    dates = pd.date_range("2026-01-01", "2026-09-30", freq="7D")
    rows = []
    idx = 1
    for dom, apps in DOMAINS_APPS.items():
        for app in apps:
            for topic in TOPICS_BY_DOMAIN[dom]:
                for d in dates:
                    for _ in range(int(rng.integers(12, 30))):
                        rt = rng.choice(["Negative", "Neutral", "Positive"], p=[0.42, 0.13, 0.45])
                        rating = int(rng.integers(1, 3)) if rt == "Negative" else (3 if rt == "Neutral" else int(rng.integers(4, 6)))
                        sev = rng.choice(["High", "Medium", "Low"], p=[0.25, 0.45, 0.30]) if rt == "Negative" else np.nan
                        rows.append({"review_id": f"m_{idx}", "app_name": app, "domain": dom, "rating": rating, "date": d.strftime("%Y-%m-%d"), "review_text": "sample", "review_type": rt, "topic_label": topic, "severity": sev})
                        idx += 1
    model_df = pd.DataFrame(rows)
    grp = model_df.groupby(["domain", "app_name", "topic_label", "review_type"]).size().unstack(fill_value=0)
    grp["total_reviews"] = grp.get("Negative", 0) + grp.get("Neutral", 0) + grp.get("Positive", 0)
    grp["complaint_pct"] = (grp.get("Negative", 0) / grp["total_reviews"] * 100).round(1)
    grp["praise_pct"] = (grp.get("Positive", 0) / grp["total_reviews"] * 100).round(1)
    comp_df = grp.reset_index()[["domain", "app_name", "topic_label", "total_reviews", "complaint_pct", "praise_pct"]]

    gaps_rows = []
    for dom, sub in comp_df.groupby("domain"):
        for topic, tsub in sub.groupby("topic_label"):
            weak = tsub.sort_values("complaint_pct", ascending=False).iloc[0]
            strong = tsub.sort_values("praise_pct", ascending=False).iloc[0]
            if weak["app_name"] != strong["app_name"]:
                gaps_rows.append({"domain": dom, "topic_label": topic, "weak_app": weak["app_name"], "weak_pct": weak["complaint_pct"], "strong_app": strong["app_name"], "strong_pct": strong["praise_pct"], "gap_size": round(abs(weak["complaint_pct"] - strong["praise_pct"]), 1), "sentence": f"{weak['app_name']} بتعاني من مشكلة في {topic} ({weak['complaint_pct']:.0f}%)، بينما {strong['app_name']} بتتمدح في نفس النقطة ({strong['praise_pct']:.0f}%)."})
    gaps_df = pd.DataFrame(gaps_rows).sort_values("gap_size", ascending=False)
    return model_df, comp_df, gaps_df, True


@st.cache_data
def load_all_data():
    m_path = resolve_csv_path("model_output.csv")
    c_path = resolve_csv_path("competitive_output.csv")
    g_path = resolve_csv_path("gaps_summary.csv")
    if m_path and c_path and g_path:
        return pd.read_csv(m_path, encoding="utf-8-sig"), pd.read_csv(c_path, encoding="utf-8-sig"), pd.read_csv(g_path, encoding="utf-8-sig"), False
    return make_mock_data()


model_df, comp_df, gaps_df, is_mock = load_all_data()
st.title("📊 Competitive Analysis & App Reviews Dashboard")
if is_mock:
    st.warning("لم يتم العثور على ملفات CSV الحقيقية، يتم عرض بيانات تجريبية.")

model_df = model_df.copy()
model_df["date_dt"] = pd.to_datetime(model_df["date"], errors="coerce")
model_df = model_df.dropna(subset=["domain", "app_name"])

st.sidebar.header("الفلاتر")
domains = sorted(model_df["domain"].unique())
selected_domain = st.sidebar.selectbox("القطاع (Domain)", options=domains)
apps_in_domain = sorted(model_df[model_df["domain"] == selected_domain]["app_name"].unique())
selected_app = st.sidebar.selectbox("الشركة / التطبيق", options=apps_in_domain)

valid_dates = model_df["date_dt"].dropna()
if not valid_dates.empty and valid_dates.min().date() < valid_dates.max().date():
    min_d, max_d = valid_dates.min().date(), valid_dates.max().date()
    st.sidebar.markdown("**الفترة الزمنية (الأيام)**")
    preset_options = ["الكل", "آخر 7 أيام", "آخر 30 يوم", "آخر 90 يوم", "مخصص"]
    if hasattr(st.sidebar, "pills"):
        preset = st.sidebar.pills("اختيار سريع", options=preset_options, default="الكل", label_visibility="collapsed")
    else:
        preset = st.sidebar.radio("اختيار سريع", options=preset_options, index=0, horizontal=True, label_visibility="collapsed")
    preset = preset or "الكل"

    if preset == "آخر 7 أيام":
        start_dt, end_dt = max(min_d, max_d - timedelta(days=6)), max_d
    elif preset == "آخر 30 يوم":
        start_dt, end_dt = max(min_d, max_d - timedelta(days=29)), max_d
    elif preset == "آخر 90 يوم":
        start_dt, end_dt = max(min_d, max_d - timedelta(days=89)), max_d
    elif preset == "مخصص":
        dr = st.sidebar.date_input("حدد المدى الزمني", value=(min_d, max_d), min_value=min_d, max_value=max_d)
        if isinstance(dr, (list, tuple)) and len(dr) == 2:
            start_dt, end_dt = dr[0], dr[1]
        elif isinstance(dr, (list, tuple)) and len(dr) == 1:
            start_dt = end_dt = dr[0]
        else:
            start_dt, end_dt = min_d, max_d
    else:
        start_dt, end_dt = min_d, max_d

    if start_dt > end_dt:
        start_dt, end_dt = end_dt, start_dt
    st.sidebar.caption(f"من {start_dt} إلى {end_dt} ({(end_dt - start_dt).days + 1} يوم)")
    filtered_model = model_df[(model_df["domain"] == selected_domain) & (model_df["date_dt"].isna() | ((model_df["date_dt"].dt.date >= start_dt) & (model_df["date_dt"].dt.date <= end_dt)))]
else:
    filtered_model = model_df[model_df["domain"] == selected_domain]

app_df = filtered_model[filtered_model["app_name"] == selected_app]

st.header(f"1) تحليل شركة لوحدها — {selected_app}")
if app_df.empty:
    st.info("لا توجد بيانات لهذه الشركة ضمن الفلاتر المحددة.")
else:
    k1, k2, k3 = st.columns(3)
    total_app = len(app_df)
    neg_count = int((app_df["review_type"] == "Negative").sum()) if "review_type" in app_df.columns else 0
    avg_rt = app_df["rating"].mean() if "rating" in app_df.columns else np.nan
    k1.metric("إجمالي المراجعات", f"{total_app:,}")
    k2.metric("نسبة الشكاوى", f"{(neg_count / total_app * 100):.1f}%" if total_app else "0.0%")
    k3.metric("متوسط التقييم", f"{avg_rt:.2f}★" if pd.notna(avg_rt) else "N/A")

    col_a, col_b = st.columns([1, 1.3])
    with col_a:
        st.subheader("أهم 5 مشاكل (شكاوى)")
        neg_df = app_df[app_df["review_type"] == "Negative"].dropna(subset=["topic_label"]) if "review_type" in app_df.columns else pd.DataFrame()
        if neg_df.empty:
            st.info("لا توجد شكاوى مسجلة في هذه الفترة.")
        else:
            top5 = neg_df.groupby("topic_label").size().reset_index(name="complaints_count").sort_values("complaints_count", ascending=False).head(5)
            st.dataframe(top5, use_container_width=True, hide_index=True)

    with col_b:
        st.subheader("اتجاه الشكاوى عبر الشهور")
        trend_src = app_df.dropna(subset=["date_dt"])
        if trend_src.empty or "review_type" not in trend_src.columns:
            st.info("لا توجد بيانات زمنية للشكاوى.")
        else:
            neg_trend = trend_src[trend_src["review_type"] == "Negative"].assign(month=trend_src["date_dt"].dt.to_period("M").astype(str)).groupby("month").size().reset_index(name="complaints_count").sort_values("month")
            if neg_trend.empty:
                st.info("لا توجد شكاوى ضمن الفترة الزمنية المختارة.")
            else:
                st.plotly_chart(px.line(neg_trend, x="month", y="complaints_count", markers=True, labels={"month": "الشهر", "complaints_count": "عدد الشكاوى"}), use_container_width=True)

st.divider()
st.header(f"2) مقارنة داخل القطاع — {selected_domain}")
metric_choice = st.radio("المؤشر المعروض في Heatmap", options=["complaint_pct", "praise_pct"], format_func=lambda x: "نسبة الشكاوى (%)" if x == "complaint_pct" else "نسبة المديح (%)", horizontal=True)
dom_comp = comp_df[comp_df["domain"] == selected_domain].dropna(subset=["topic_label", "app_name"])
if dom_comp.empty or metric_choice not in dom_comp.columns:
    st.info("لا توجد بيانات مقارنة متاحة لهذا القطاع.")
else:
    pivot_hm = dom_comp.pivot_table(index="topic_label", columns="app_name", values=metric_choice, aggfunc="mean")
    st.plotly_chart(px.imshow(pivot_hm, text_auto=".1f", aspect="auto", color_continuous_scale="RdYlGn_r" if metric_choice == "complaint_pct" else "RdYlGn", labels={"x": "الشركة", "y": "الموضوع", "color": "%"}), use_container_width=True)

st.divider()
st.header("3) الفجوات التنافسية (Gaps Summary)")
if gaps_df.empty:
    st.info("لا توجد فجوات مسجلة حالياً.")
else:
    show_all_domains = st.checkbox("عرض كل القطاعات", value=False)
    view_gaps = gaps_df if show_all_domains else gaps_df[gaps_df["domain"] == selected_domain]
    if view_gaps.empty:
        st.info("لا توجد فجوات في هذا القطاع بالشروط الحالية.")
    else:
        cols_to_show = [c for c in ["domain", "topic_label", "weak_app", "weak_pct", "strong_app", "strong_pct", "gap_size", "sentence"] if c in view_gaps.columns]
        st.dataframe(view_gaps[cols_to_show], use_container_width=True, hide_index=True)
