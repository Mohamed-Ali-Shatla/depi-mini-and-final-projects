"""Single source of truth for all analytical metrics, coverage, insights, and gaps."""

import html
import math
from datetime import date
import numpy as np
import pandas as pd

from .config import (
    GENERIC_TOPICS,
    MIN_GAP_POINTS,
    MIN_N_GAP,
    MIN_N_HEATMAP,
    MIN_N_KPI_BADGE,
    MIN_N_TREND_MONTH,
    NET_SENTIMENT_EXCELLENT,
    NET_SENTIMENT_GOOD,
    NET_SENTIMENT_WEAK,
)


def safe_escape(value: object) -> str:
    """Escape any data-derived string before embedding into HTML."""
    return html.escape(str(value), quote=True)


def classify_net_sentiment(net: float) -> dict[str, str]:
    """Classify Net Sentiment into 4 actionable performance tiers."""
    signed = f"+{net:.1f}" if net > 0 else f"{net:.1f}"
    if net >= NET_SENTIMENT_EXCELLENT:
        return {
            "signed": signed,
            "label": "ممتاز",
            "short_action": "ممتاز · الحفاظ على الجودة",
            "color": "#0F6B5C",
            "bg": "#EFF7F5",
            "border": "#C6E2DB",
            "advice": "وضع مستقر وآمن — الحفاظ على جودة الخدمة الحالية.",
        }
    if net >= NET_SENTIMENT_GOOD:
        return {
            "signed": signed,
            "label": "جيد",
            "short_action": "جيد · متابعة ومعالجة الشكاوى",
            "color": "#2D4F8A",
            "bg": "#EAEFF7",
            "border": "#D3DCEB",
            "advice": "وضع جيد ومستقر نسبيًا — معالجة الشكاوى تمنع تراجع الأداء.",
        }
    if net >= NET_SENTIMENT_WEAK:
        return {
            "signed": signed,
            "label": "ضعيف — يحتاج تدخل",
            "short_action": "ضعيف · يحتاج تدخل تحسيني",
            "color": "#9E6312",
            "bg": "#FDF7EC",
            "border": "#F0DFBE",
            "advice": "وضع حذر وقابل للتراجع — يحتاج تدخلًا تحسينيًا لتقليل الشكاوى.",
        }
    return {
        "signed": signed,
        "label": "حرج / سيء",
        "short_action": "حرج · تدخل عاجل",
        "color": "#B4491F",
        "bg": "#FDF4F0",
        "border": "#F2D2C6",
        "advice": "وضع حرج على حافة التراجع — يتطلب تدخلًا عاجلًا لإصلاح المشاكل.",
    }


def format_net_sentiment(net: float) -> tuple[str, str]:
    """Return signed net-sentiment string and actionable tier summary."""
    tier = classify_net_sentiment(net)
    return tier["signed"], tier["short_action"]


def render_net_action_badge_html(net: float) -> str:
    """Return a semantic color-coded HTML pill badge for Net Sentiment action."""
    tier = classify_net_sentiment(net)
    return (
        f'<span style="display:inline-block;padding:1px 8px;border-radius:999px;'
        f'background:{tier["bg"]};border:1px solid {tier["border"]};'
        f'color:{tier["color"]};font-size:0.78rem;font-weight:700;margin-inline-start:4px;">'
        f'{safe_escape(tier["short_action"])}</span>'
    )


def format_period_duration_ar(start_date: date, end_date: date) -> str:
    """Format inclusive date span in Arabic months (or days if under one month)."""
    total_days = max(1, (end_date - start_date).days + 1)
    if total_days < 28:
        if total_days == 1:
            return "يوم واحد"
        if total_days == 2:
            return "يومان"
        if total_days <= 10:
            return f"{total_days} أيام"
        return f"{total_days} يومًا"

    months = max(1, round(total_days / 30.4375))
    if months == 1:
        return "شهر واحد"
    if months == 2:
        return "شهران"
    if months <= 10:
        return f"{months} أشهر"
    return f"{months} شهرًا"


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Return 95% Wilson score confidence interval (in %) for k successes out of n."""
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = p + (z * z) / (2.0 * n)
    margin = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)
    low = max(0.0, (center - margin) / denom) * 100.0
    high = min(1.0, (center + margin) / denom) * 100.0
    return round(low, 1), round(high, 1)


def compute_common_window(df: pd.DataFrame, domain: str) -> tuple[date, date]:
    """Compute the common overlapping date window across all apps in a domain:
    max(min_date per app) -> min(max_date per app)."""
    dom_df = df[df["domain"] == domain]
    if dom_df.empty:
        d_min = df["date"].min().date()
        d_max = df["date"].max().date()
        return d_min, d_max

    app_bounds = dom_df.groupby("app_name", observed=True)["date"].agg(["min", "max"])
    common_start = app_bounds["min"].max().date()
    common_end = app_bounds["max"].min().date()
    if common_start > common_end:
        common_end = app_bounds["max"].max().date()
    return common_start, common_end


def compute_domain_coverage(
    df: pd.DataFrame,
    domain: str,
    start_date: date,
    end_date: date,
) -> tuple[pd.DataFrame, bool]:
    """Return per-app date coverage table and whether the selected window is fully covered."""
    dom_df = df[df["domain"] == domain]
    if dom_df.empty:
        return pd.DataFrame(), True

    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(f"{end_date} 23:59:59")

    rows = []
    for app_name, grp in dom_df.groupby("app_name", observed=True):
        first_d = grp["date"].min().date()
        last_d = grp["date"].max().date()
        win_cnt = int(((grp["date"] >= start_ts) & (grp["date"] <= end_ts)).sum())
        covered = (first_d <= start_date) and (last_d >= end_date)
        rows.append(
            {
                "app_name": str(app_name),
                "first_date": first_d,
                "last_date": last_d,
                "total_rows": len(grp),
                "window_rows": win_cnt,
                "is_fully_covered": covered,
            }
        )

    cov_df = pd.DataFrame(rows).sort_values("app_name").reset_index(drop=True)
    all_covered = bool(cov_df["is_fully_covered"].all()) if not cov_df.empty else True
    return cov_df, all_covered


def compute_app_kpis(app_df: pd.DataFrame) -> dict[str, object]:
    """Compute canonical KPIs for a filtered single-app slice."""
    total_reviews = int(len(app_df))
    if total_reviews == 0:
        return {
            "total_reviews": 0,
            "neg_count": 0,
            "pos_count": 0,
            "neu_count": 0,
            "complaint_pct": 0.0,
            "praise_pct": 0.0,
            "net_sentiment": 0.0,
            "avg_rating": 0.0,
            "high_sev_count": 0,
            "high_sev_pct": 0.0,
            "is_small_sample": True,
        }

    neg_count = int(app_df["is_neg"].sum())
    pos_count = int(app_df["is_pos"].sum())
    neu_count = int(app_df["is_neu"].sum())
    complaint_pct = round((neg_count / total_reviews) * 100.0, 1)
    praise_pct = round((pos_count / total_reviews) * 100.0, 1)
    net_sentiment = round(praise_pct - complaint_pct, 1)
    avg_rating = float(app_df["rating"].mean())
    high_sev_count = int(
        (app_df["is_neg"] & (app_df["severity"].astype(str) == "High")).sum()
    )
    high_sev_pct = round((high_sev_count / neg_count) * 100.0, 1) if neg_count > 0 else 0.0

    return {
        "total_reviews": total_reviews,
        "neg_count": neg_count,
        "pos_count": pos_count,
        "neu_count": neu_count,
        "complaint_pct": complaint_pct,
        "praise_pct": praise_pct,
        "net_sentiment": net_sentiment,
        "avg_rating": avg_rating,
        "high_sev_count": high_sev_count,
        "high_sev_pct": high_sev_pct,
        "is_small_sample": total_reviews < MIN_N_KPI_BADGE,
    }


def compute_top_problems(
    app_df: pd.DataFrame,
    exclude_generic: bool = True,
    top_n: int = 5,
) -> tuple[pd.DataFrame, int, int]:
    """Compute top-N complaint topics with severity breakdown and share of app complaints."""
    neg_df = app_df[app_df["is_neg"]]
    total_neg = int(len(neg_df))
    if total_neg == 0:
        return pd.DataFrame(), 0, 0

    generic_mask = neg_df["topic_label"].astype(str).isin(GENERIC_TOPICS)
    generic_neg = int(generic_mask.sum())

    target_df = neg_df[~generic_mask] if exclude_generic else neg_df
    if target_df.empty:
        return pd.DataFrame(), total_neg, generic_neg

    topic_totals = (
        target_df.groupby("topic_label", observed=True)
        .size()
        .sort_values(ascending=False)
        .head(top_n)
    )
    top_topics = topic_totals.index.tolist()

    sev_breakdown = (
        target_df[target_df["topic_label"].isin(top_topics)]
        .groupby(["topic_label", "severity"], observed=True)
        .size()
        .reset_index(name="count")
    )
    sev_breakdown = sev_breakdown[sev_breakdown["count"] > 0].copy()
    sev_breakdown["topic_label"] = sev_breakdown["topic_label"].astype(str)
    sev_breakdown["severity"] = sev_breakdown["severity"].astype(str)
    sev_breakdown["share_pct"] = (sev_breakdown["count"] / total_neg * 100.0).round(1)
    sev_breakdown["topic_total_count"] = sev_breakdown["topic_label"].map(
        {str(k): int(v) for k, v in topic_totals.items()}
    )
    sev_breakdown["topic_share_pct"] = (
        sev_breakdown["topic_total_count"] / total_neg * 100.0
    ).round(1)

    return sev_breakdown, total_neg, generic_neg


def compute_monthly_trend(
    app_df: pd.DataFrame,
    start_date: date,
    end_date: date,
) -> pd.DataFrame:
    """Compute monthly complaint trend reindexed to a continuous month-start grid.

    Months with zero reviews retain NaN complaint_pct so Plotly leaves a gap rather than
    interpolating across missing months. First/last partial months and low-n months are flagged.
    """
    if app_df.empty:
        return pd.DataFrame()

    start_ms = pd.Timestamp(start_date).to_period("M").to_timestamp()
    end_ms = pd.Timestamp(end_date).to_period("M").to_timestamp()
    full_months = pd.date_range(start_ms, end_ms, freq="MS")

    grouped = (
        app_df.groupby(app_df["date"].dt.to_period("M").dt.to_timestamp())
        .agg(
            total=("review_id", "count"),
            complaints=("is_neg", "sum"),
        )
        .reindex(full_months)
    )
    grouped.index.name = "month"
    grouped["total"] = grouped["total"].fillna(0).astype(int)
    grouped["complaints"] = grouped["complaints"].fillna(0).astype(int)

    grouped["complaint_pct"] = np.where(
        grouped["total"] > 0,
        np.round((grouped["complaints"] / grouped["total"].replace(0, np.nan)) * 100.0, 1),
        np.nan,
    )
    grouped["complaints_plot"] = np.where(grouped["total"] > 0, grouped["complaints"], np.nan)
    grouped["is_low_n"] = (grouped["total"] > 0) & (grouped["total"] < MIN_N_TREND_MONTH)

    # Flag partial months at start/end of selected window or app data
    app_min_d = app_df["date"].min().date()
    app_max_d = app_df["date"].max().date()
    eff_start = max(start_date, app_min_d)
    eff_end = min(end_date, app_max_d)

    out = grouped.reset_index()
    out["month_label"] = out["month"].dt.strftime("%Y-%m")
    month_ends = out["month"] + pd.offsets.MonthEnd(0)
    out["is_partial"] = (
        (out["month"].dt.date < eff_start) & (month_ends.dt.date >= eff_start)
    ) | ((out["month"].dt.date <= eff_end) & (month_ends.dt.date > eff_end))

    return out


def compute_sector_metrics(domain_df: pd.DataFrame) -> pd.DataFrame:
    """Compute vectorized app x topic metrics from row-level domain DataFrame."""
    if domain_df.empty:
        return pd.DataFrame(
            columns=[
                "domain",
                "app_name",
                "topic_label",
                "total_reviews",
                "neg_count",
                "pos_count",
                "complaint_pct",
                "praise_pct",
                "net_sentiment",
            ]
        )

    agg = (
        domain_df.groupby(["domain", "app_name", "topic_label"], observed=True, as_index=False)
        .agg(
            total_reviews=("review_id", "count"),
            neg_count=("is_neg", "sum"),
            pos_count=("is_pos", "sum"),
        )
    )
    agg = agg[agg["total_reviews"] > 0].copy()
    agg["domain"] = agg["domain"].astype(str)
    agg["app_name"] = agg["app_name"].astype(str)
    agg["topic_label"] = agg["topic_label"].astype(str)
    agg["neg_count"] = agg["neg_count"].astype(int)
    agg["pos_count"] = agg["pos_count"].astype(int)
    agg["complaint_pct"] = (agg["neg_count"] / agg["total_reviews"] * 100.0).round(1)
    agg["praise_pct"] = (agg["pos_count"] / agg["total_reviews"] * 100.0).round(1)
    agg["net_sentiment"] = (agg["praise_pct"] - agg["complaint_pct"]).round(1)
    return agg


def compute_heatmap_pivots(
    sector_df: pd.DataFrame,
    domain_apps: list[str],
    value_col: str,
    min_n: int = MIN_N_HEATMAP,
) -> dict[str, pd.DataFrame]:
    """Build masked heatmap value pivot, raw pivot, count pivot, and Wilson 95% CI pivots."""
    pivot_raw = sector_df.pivot(index="topic_label", columns="app_name", values=value_col)
    pivot_cnt = sector_df.pivot(index="topic_label", columns="app_name", values="total_reviews")
    count_src_col = "neg_count" if value_col == "complaint_pct" else "pos_count"
    pivot_k = sector_df.pivot(index="topic_label", columns="app_name", values=count_src_col)

    ordered_cols = [c for c in domain_apps if c in pivot_raw.columns]
    pivot_raw = pivot_raw.reindex(columns=ordered_cols)
    pivot_cnt = pivot_cnt.reindex(columns=ordered_cols)
    pivot_k = pivot_k.reindex(columns=ordered_cols)

    pivot_masked = pivot_raw.where(pivot_cnt >= min_n)

    # Sort topics by weighted mean across valid cells (fallback to raw mean if all masked)
    valid_k = pivot_k.where(pivot_cnt >= min_n).sum(axis=1)
    valid_n = pivot_cnt.where(pivot_cnt >= min_n).sum(axis=1)
    weighted_topic_pct = (valid_k / valid_n.replace(0, np.nan)) * 100.0
    fallback_topic_pct = (pivot_k.sum(axis=1) / pivot_cnt.sum(axis=1).replace(0, np.nan)) * 100.0
    sort_key = weighted_topic_pct.fillna(fallback_topic_pct).fillna(0.0)
    topic_order = sort_key.sort_values(ascending=False).index.tolist()

    pivot_raw = pivot_raw.loc[topic_order]
    pivot_masked = pivot_masked.loc[topic_order]
    pivot_cnt = pivot_cnt.loc[topic_order]
    pivot_k = pivot_k.loc[topic_order]

    # Wilson 95% CI strings for tooltips
    ci_df = pd.DataFrame(index=pivot_raw.index, columns=pivot_raw.columns, dtype=object)
    for r in pivot_raw.index:
        for c in pivot_raw.columns:
            n_val = pivot_cnt.loc[r, c]
            k_val = pivot_k.loc[r, c]
            if pd.isna(n_val) or int(n_val) <= 0:
                ci_df.loc[r, c] = "—"
            else:
                lo, hi = wilson_ci(int(k_val), int(n_val))
                ci_df.loc[r, c] = f"[{lo:.1f}% – {hi:.1f}%]"

    return {
        "masked": pivot_masked,
        "raw": pivot_raw,
        "counts": pivot_cnt,
        "ci_text": ci_df,
    }


def compute_sector_insights(
    domain_df: pd.DataFrame,
    sector_df: pd.DataFrame,
    value_col: str,
    min_n: int = MIN_N_HEATMAP,
) -> dict[str, object]:
    """Compute weighted sector-level insights consistent with per-app KPIs."""
    # App-level weighted aggregates directly from row-level domain_df
    app_stats = []
    for app_name, grp in domain_df.groupby("app_name", observed=True):
        kpis = compute_app_kpis(grp)
        if kpis["total_reviews"] > 0:
            app_stats.append(
                {
                    "app_name": str(app_name),
                    "total_reviews": kpis["total_reviews"],
                    "complaint_pct": kpis["complaint_pct"],
                    "praise_pct": kpis["praise_pct"],
                }
            )
    app_stats_df = pd.DataFrame(app_stats)
    if app_stats_df.empty:
        return {}

    if value_col == "complaint_pct":
        best_row = app_stats_df.loc[app_stats_df["complaint_pct"].idxmin()]
    else:
        best_row = app_stats_df.loc[app_stats_df["praise_pct"].idxmax()]

    # Topic-level weighted aggregates excluding small-sample cells (n < min_n)
    valid_cells = sector_df[sector_df["total_reviews"] >= min_n]
    if valid_cells.empty:
        valid_cells = sector_df

    count_col = "neg_count" if value_col == "complaint_pct" else "pos_count"
    topic_agg = valid_cells.groupby("topic_label", as_index=False).agg(
        total_reviews=("total_reviews", "sum"),
        target_count=(count_col, "sum"),
        min_cell_pct=(value_col, "min"),
        max_cell_pct=(value_col, "max"),
        n_apps=("app_name", "nunique"),
    )
    topic_agg["weighted_pct"] = (
        topic_agg["target_count"] / topic_agg["total_reviews"] * 100.0
    ).round(1)
    topic_agg["spread"] = (topic_agg["max_cell_pct"] - topic_agg["min_cell_pct"]).round(1)

    hottest_row = topic_agg.loc[topic_agg["weighted_pct"].idxmax()]
    multi_app_topics = topic_agg[topic_agg["n_apps"] >= 2]
    widest_row = (
        multi_app_topics.loc[multi_app_topics["spread"].idxmax()]
        if not multi_app_topics.empty
        else hottest_row
    )

    return {
        "best_app": str(best_row["app_name"]),
        "best_app_val": float(best_row[value_col]),
        "best_app_n": int(best_row["total_reviews"]),
        "hottest_topic": str(hottest_row["topic_label"]),
        "hottest_val": float(hottest_row["weighted_pct"]),
        "widest_topic": str(widest_row["topic_label"]),
        "widest_spread": float(widest_row["spread"]),
        "app_stats": app_stats_df,
    }


def compute_dynamic_gaps(
    sector_df: pd.DataFrame,
    min_n_gap: int = MIN_N_GAP,
    min_gap_points: float = MIN_GAP_POINTS,
) -> pd.DataFrame:
    """Compute dynamic competitive gaps using Net Sentiment (praise% - complaint%)
    across apps meeting `min_n_gap` within each topic.
    """
    cols = [
        "domain",
        "topic_label",
        "best_app",
        "worst_app",
        "best_net",
        "worst_net",
        "best_complaint_pct",
        "best_praise_pct",
        "best_n",
        "worst_complaint_pct",
        "worst_praise_pct",
        "worst_n",
        "gap_size",
        "sentence",
    ]
    if sector_df.empty:
        return pd.DataFrame(columns=cols)

    eligible = sector_df[sector_df["total_reviews"] >= min_n_gap].copy()
    if eligible.empty:
        return pd.DataFrame(columns=cols)

    rows = []
    for (domain, topic), grp in eligible.groupby(["domain", "topic_label"]):
        if grp["app_name"].nunique() < 2:
            continue
        best_row = grp.loc[grp["net_sentiment"].idxmax()]
        worst_row = grp.loc[grp["net_sentiment"].idxmin()]
        if best_row["app_name"] == worst_row["app_name"]:
            continue

        gap = round(float(best_row["net_sentiment"] - worst_row["net_sentiment"]), 1)
        if gap < min_gap_points:
            continue

        sentence = (
            f"تفوّق {best_row['app_name']} على {worst_row['app_name']} "
            f"بفارق {gap:.1f} نقطة في «{topic}»."
        )
        rows.append(
            {
                "domain": str(domain),
                "topic_label": str(topic),
                "best_app": str(best_row["app_name"]),
                "worst_app": str(worst_row["app_name"]),
                "best_net": float(best_row["net_sentiment"]),
                "worst_net": float(worst_row["net_sentiment"]),
                "best_complaint_pct": float(best_row["complaint_pct"]),
                "best_praise_pct": float(best_row["praise_pct"]),
                "best_n": int(best_row["total_reviews"]),
                "worst_complaint_pct": float(worst_row["complaint_pct"]),
                "worst_praise_pct": float(worst_row["praise_pct"]),
                "worst_n": int(worst_row["total_reviews"]),
                "gap_size": gap,
                "sentence": sentence,
            }
        )

    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows).sort_values("gap_size", ascending=False).reset_index(drop=True)


def compute_app_vs_sector_gaps(
    sector_df: pd.DataFrame,
    selected_app: str,
    min_n_gap: int = MIN_N_GAP,
) -> pd.DataFrame:
    """Compare `selected_app` against the weighted average of all other sector peers
    and the best peer per topic (for topics where both sides meet `min_n_gap`).
    """
    cols = [
        "topic_label",
        "app_n",
        "app_complaint_pct",
        "app_praise_pct",
        "app_net",
        "peers_count",
        "peers_n",
        "peers_complaint_pct",
        "peers_praise_pct",
        "peers_net",
        "best_peer_app",
        "best_peer_n",
        "best_peer_complaint_pct",
        "best_peer_praise_pct",
        "best_peer_net",
        "gap_vs_peers",
        "gap_vs_best",
        "sentence",
    ]
    if sector_df.empty:
        return pd.DataFrame(columns=cols)

    eligible = sector_df[sector_df["total_reviews"] >= min_n_gap].copy()
    if eligible.empty:
        return pd.DataFrame(columns=cols)

    rows = []
    for topic, grp in eligible.groupby("topic_label"):
        app_rows = grp[grp["app_name"] == selected_app]
        peer_rows = grp[grp["app_name"] != selected_app]
        if app_rows.empty or peer_rows.empty:
            continue

        app_r = app_rows.iloc[0]
        app_n = int(app_r["total_reviews"])
        app_comp = float(app_r["complaint_pct"])
        app_praise = float(app_r["praise_pct"])
        app_net = float(app_r["net_sentiment"])

        peers_n = int(peer_rows["total_reviews"].sum())
        peers_comp = round(float(peer_rows["neg_count"].sum()) / peers_n * 100.0, 1)
        peers_praise = round(float(peer_rows["pos_count"].sum()) / peers_n * 100.0, 1)
        peers_net = round(peers_praise - peers_comp, 1)

        best_p = peer_rows.loc[peer_rows["net_sentiment"].idxmax()]
        best_app = str(best_p["app_name"])
        best_n = int(best_p["total_reviews"])
        best_comp = float(best_p["complaint_pct"])
        best_praise = float(best_p["praise_pct"])
        best_net = float(best_p["net_sentiment"])

        gap_vs_peers = round(app_net - peers_net, 1)
        gap_vs_best = round(best_net - app_net, 1)

        if gap_vs_peers < 0:
            sentence = (
                f"تتأخر {selected_app} عن متوسط باقي القطاع بفارق {abs(gap_vs_peers):.1f} نقطة في «{topic}»، "
                f"ويتصدر {best_app} بفارق {gap_vs_best:.1f} نقطة عن {selected_app}."
            )
        elif gap_vs_best > 0:
            sentence = (
                f"تتفوق {selected_app} على متوسط باقي القطاع بفارق +{gap_vs_peers:.1f} نقطة في «{topic}»، "
                f"لكنها لا تزال خلف المتصدر {best_app} بفارق {gap_vs_best:.1f} نقطة."
            )
        else:
            sentence = (
                f"تتصدر {selected_app} هذا الموضوع متفوقةً على متوسط باقي القطاع بفارق +{gap_vs_peers:.1f} نقطة في «{topic}»."
            )

        rows.append(
            {
                "topic_label": str(topic),
                "app_n": app_n,
                "app_complaint_pct": app_comp,
                "app_praise_pct": app_praise,
                "app_net": app_net,
                "peers_count": int(peer_rows["app_name"].nunique()),
                "peers_n": peers_n,
                "peers_complaint_pct": peers_comp,
                "peers_praise_pct": peers_praise,
                "peers_net": peers_net,
                "best_peer_app": best_app,
                "best_peer_n": best_n,
                "best_peer_complaint_pct": best_comp,
                "best_peer_praise_pct": best_praise,
                "best_peer_net": best_net,
                "gap_vs_peers": gap_vs_peers,
                "gap_vs_best": gap_vs_best,
                "sentence": sentence,
            }
        )

    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows).sort_values("gap_vs_peers", ascending=True).reset_index(drop=True)


def compute_sector_champion(
    domain_df: pd.DataFrame,
    sector_df: pd.DataFrame,
    min_n: int = MIN_N_HEATMAP,
) -> dict[str, object]:
    """Identify the strongest company in the sector and its key strengths.

    Ranks all apps in `domain_df` by Net Sentiment (`praise_pct - complaint_pct`),
    breaking ties with `avg_rating` and `total_reviews`. Extracts top strengths
    from `sector_df` (preferring topics with `total_reviews >= min_n`).
    """
    if domain_df.empty:
        return {}

    ranking_rows = []
    for app_name, grp in domain_df.groupby("app_name", observed=True):
        kpis = compute_app_kpis(grp)
        if kpis["total_reviews"] == 0:
            continue
        ranking_rows.append(
            {
                "app_name": str(app_name),
                "total_reviews": kpis["total_reviews"],
                "avg_rating": round(float(kpis["avg_rating"]), 2),
                "praise_pct": kpis["praise_pct"],
                "complaint_pct": kpis["complaint_pct"],
                "net_sentiment": kpis["net_sentiment"],
                "action_label": classify_net_sentiment(float(kpis["net_sentiment"]))["short_action"],
            }
        )

    if not ranking_rows:
        return {}

    ranking_df = (
        pd.DataFrame(ranking_rows)
        .sort_values(
            ["net_sentiment", "avg_rating", "total_reviews"],
            ascending=[False, False, False],
        )
        .reset_index(drop=True)
    )
    ranking_df.insert(0, "rank", range(1, len(ranking_df) + 1))

    champ = ranking_df.iloc[0].to_dict()
    champ_name = str(champ["app_name"])
    runner_up = ranking_df.iloc[1].to_dict() if len(ranking_df) > 1 else None
    lead_margin = (
        round(float(champ["net_sentiment"]) - float(runner_up["net_sentiment"]), 1)
        if runner_up is not None
        else 0.0
    )

    # Identify champion's top strengths from sector_df
    strengths: list[dict[str, object]] = []
    if not sector_df.empty:
        valid_sec = sector_df[sector_df["total_reviews"] >= min_n]
        if valid_sec.empty:
            valid_sec = sector_df

        # Topics where champion leads the sector
        topic_leaders = (
            valid_sec.sort_values(["net_sentiment", "praise_pct"], ascending=[False, False])
            .groupby("topic_label", as_index=False)
            .first()
        )
        led_topics = set(
            topic_leaders.loc[topic_leaders["app_name"] == champ_name, "topic_label"].tolist()
        )

        champ_topics = valid_sec[valid_sec["app_name"] == champ_name].copy()
        champ_topics["is_sector_leader"] = champ_topics["topic_label"].isin(led_topics)
        champ_topics = champ_topics.sort_values(
            ["is_sector_leader", "praise_pct", "net_sentiment"],
            ascending=[False, False, False],
        ).head(3)

        for _, t_row in champ_topics.iterrows():
            strengths.append(
                {
                    "topic_label": str(t_row["topic_label"]),
                    "praise_pct": float(t_row["praise_pct"]),
                    "complaint_pct": float(t_row["complaint_pct"]),
                    "net_sentiment": float(t_row["net_sentiment"]),
                    "total_reviews": int(t_row["total_reviews"]),
                    "is_sector_leader": bool(t_row["is_sector_leader"]),
                }
            )

    return {
        "champion": champ,
        "runner_up": runner_up,
        "lead_margin": lead_margin,
        "strengths": strengths,
        "ranking": ranking_df,
    }


def compute_sector_sentiment_assessment(domain_df: pd.DataFrame) -> list[dict[str, object]]:
    """Return per-app Net Sentiment assessment cards sorted from highest to lowest."""
    if domain_df.empty:
        return []
    items = []
    for app_name, grp in domain_df.groupby("app_name", observed=True):
        kpis = compute_app_kpis(grp)
        if kpis["total_reviews"] == 0:
            continue
        tier = classify_net_sentiment(float(kpis["net_sentiment"]))
        items.append(
            {
                "app_name": str(app_name),
                "total_reviews": kpis["total_reviews"],
                "praise_pct": kpis["praise_pct"],
                "complaint_pct": kpis["complaint_pct"],
                "net_sentiment": kpis["net_sentiment"],
                **tier,
            }
        )
    items.sort(key=lambda x: float(x["net_sentiment"]), reverse=True)
    return items


def compute_app_strengths_and_weaknesses(
    app_df: pd.DataFrame,
    min_n: int = MIN_N_HEATMAP,
    top_n: int = 4,
) -> dict[str, object]:
    """Compute per-topic Net Sentiment breakdown into strengths and weaknesses for one app."""
    if app_df.empty:
        return {}

    overall_kpis = compute_app_kpis(app_df)
    overall_tier = classify_net_sentiment(float(overall_kpis["net_sentiment"]))

    topic_df = (
        app_df.groupby("topic_label", observed=True, as_index=False)
        .agg(
            total_reviews=("review_id", "count"),
            neg_count=("is_neg", "sum"),
            pos_count=("is_pos", "sum"),
        )
    )
    topic_df = topic_df[topic_df["total_reviews"] > 0].copy()
    if topic_df.empty:
        return {}

    valid = topic_df[topic_df["total_reviews"] >= min_n].copy()
    if valid.empty:
        valid = topic_df.copy()

    valid["topic_label"] = valid["topic_label"].astype(str)
    valid["complaint_pct"] = (valid["neg_count"] / valid["total_reviews"] * 100.0).round(1)
    valid["praise_pct"] = (valid["pos_count"] / valid["total_reviews"] * 100.0).round(1)
    valid["net_sentiment"] = (valid["praise_pct"] - valid["complaint_pct"]).round(1)

    def _to_item(r: pd.Series) -> dict[str, object]:
        net_val = float(r["net_sentiment"])
        tier = classify_net_sentiment(net_val)
        return {
            "topic_label": str(r["topic_label"]),
            "total_reviews": int(r["total_reviews"]),
            "praise_pct": float(r["praise_pct"]),
            "complaint_pct": float(r["complaint_pct"]),
            "net_sentiment": net_val,
            **tier,
        }

    # Strengths: highest net sentiment topics (prefer >= 0, fallback to top 2 if none)
    pos_topics = valid[valid["net_sentiment"] >= 0].sort_values(
        ["net_sentiment", "praise_pct"], ascending=[False, False]
    )
    if pos_topics.empty:
        pos_topics = valid.sort_values(
            ["net_sentiment", "praise_pct"], ascending=[False, False]
        ).head(2)
    else:
        pos_topics = pos_topics.head(top_n)

    # Weaknesses: lowest net sentiment topics (prefer < 20, fallback to bottom 2 if all >= 20)
    neg_topics = valid[valid["net_sentiment"] < NET_SENTIMENT_GOOD].sort_values(
        ["net_sentiment", "complaint_pct"], ascending=[True, False]
    )
    if neg_topics.empty:
        neg_topics = valid.sort_values(
            ["net_sentiment", "complaint_pct"], ascending=[True, False]
        ).head(2)
    else:
        neg_topics = neg_topics.head(top_n)

    return {
        "overall_kpis": overall_kpis,
        "overall_tier": overall_tier,
        "strengths": [_to_item(r) for _, r in pos_topics.iterrows()],
        "weaknesses": [_to_item(r) for _, r in neg_topics.iterrows()],
    }
