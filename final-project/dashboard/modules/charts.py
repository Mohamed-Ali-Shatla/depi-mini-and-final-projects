"""Pure Plotly chart builders (no Streamlit dependencies)."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .config import MIN_N_HEATMAP, PALETTE


def apply_plotly_style(fig: go.Figure, height: int = 380) -> go.Figure:
    """Apply consistent, clean editorial Plotly layout."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="IBM Plex Sans Arabic, Segoe UI, Tahoma, sans-serif",
            color=PALETTE["ink"],
            size=12.5,
        ),
        margin=dict(l=16, r=16, t=28, b=24),
        hoverlabel=dict(
            bgcolor="#FFFFFF",
            bordercolor=PALETTE["line"],
            font=dict(
                family="IBM Plex Sans Arabic, Segoe UI, Tahoma, sans-serif",
                color=PALETTE["ink"],
            ),
        ),
    )
    return fig


def build_top_problems_chart(
    sev_breakdown: pd.DataFrame,
    view_mode: str = "share",
) -> go.Figure:
    """Build horizontal stacked bar chart for top complaint topics by share or count."""
    x_col = "share_pct" if view_mode == "share" else "count"
    x_title = (
        "النسبة من إجمالي شكاوى الشركة (%)" if view_mode == "share" else "عدد الشكاوى"
    )
    topic_order = (
        sev_breakdown.groupby("topic_label")["count"]
        .sum()
        .sort_values(ascending=True)
        .index.tolist()
    )

    fig = px.bar(
        sev_breakdown,
        x=x_col,
        y="topic_label",
        color="severity",
        orientation="h",
        barmode="stack",
        custom_data=["count", "share_pct", "topic_total_count", "topic_share_pct"],
        category_orders={
            "topic_label": topic_order,
            "severity": ["High", "Medium", "Low", "غير محدد"],
        },
        color_discrete_map={
            "High": PALETTE["terracotta"],
            "Medium": PALETTE["amber"],
            "Low": PALETTE["slate"],
            "غير محدد": "#C8C4BA",
        },
        labels={
            x_col: x_title,
            "topic_label": "الموضوع",
            "severity": "الخطورة",
        },
    )
    fig.update_traces(
        hovertemplate=(
            "<b>%{y}</b><br>"
            "الخطورة: %{fullData.name}<br>"
            "العدد: %{customdata[0]:,} (%{customdata[1]:.1f}% من شكاوى الشركة)<br>"
            "إجمالي الموضوع: %{customdata[2]:,} (%{customdata[3]:.1f}%)<extra></extra>"
        )
    )
    fig.update_xaxes(showgrid=True, gridcolor="#EBE8DF", zeroline=False, title_text=x_title)
    fig.update_yaxes(showgrid=False, title_text="")
    fig.update_layout(
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            title_text="",
        )
    )
    return apply_plotly_style(fig, height=370)


def build_monthly_trend_chart(
    monthly_df: pd.DataFrame,
    metric_mode: str = "pct",
) -> go.Figure:
    """Build monthly trend line chart with explicit gaps and partial/low-n markers."""
    y_col = "complaint_pct" if metric_mode == "pct" else "complaints_plot"
    y_title = "نسبة الشكاوى (%)" if metric_mode == "pct" else "عدد الشكاوى"

    notes = []
    for _, r in monthly_df.iterrows():
        flags = []
        if r["is_partial"]:
            flags.append("شهر جزئي")
        if r["is_low_n"]:
            flags.append("عينة صغيرة (n<10)")
        notes.append(" · ".join(flags) if flags else "شهر مكتمل")

    plot_df = monthly_df.copy()
    plot_df["status_note"] = notes

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=plot_df["month"],
            y=plot_df[y_col],
            mode="lines+markers",
            connectgaps=False,
            line=dict(color=PALETTE["terracotta"], width=2.6),
            marker=dict(
                size=7,
                color=PALETTE["terracotta"],
                line=dict(width=1.5, color="#FFFFFF"),
            ),
            fill="tozeroy",
            fillcolor="rgba(180, 73, 31, 0.08)",
            customdata=np.stack(
                [
                    plot_df["month_label"],
                    plot_df["total"],
                    plot_df["complaints"],
                    plot_df["complaint_pct"].fillna(0.0),
                    plot_df["status_note"],
                ],
                axis=-1,
            ),
            hovertemplate=(
                "<b>الشهر: %{customdata[0]}</b> (%{customdata[4]})<br>"
                "إجمالي التقييمات: %{customdata[1]:,}<br>"
                "عدد الشكاوى: %{customdata[2]:,}<br>"
                "نسبة الشكاوى: %{customdata[3]:.1f}%<extra></extra>"
            ),
            name="الاتجاه الشهري",
        )
    )

    # Highlight partial or low-n months with distinct hollow amber markers
    flagged = plot_df[(plot_df["is_partial"] | plot_df["is_low_n"]) & (plot_df["total"] > 0)]
    if not flagged.empty:
        fig.add_trace(
            go.Scatter(
                x=flagged["month"],
                y=flagged[y_col],
                mode="markers",
                marker=dict(
                    size=10,
                    symbol="diamond-open",
                    color=PALETTE["amber"],
                    line=dict(width=2.2, color=PALETTE["amber"]),
                ),
                hoverinfo="skip",
                name="شهر جزئي / عينة صغيرة",
            )
        )

    fig.update_xaxes(showgrid=False, title_text="الشهر", tickformat="%Y-%m")
    fig.update_yaxes(
        showgrid=True,
        gridcolor="#EBE8DF",
        zeroline=True,
        zerolinecolor="#E2DFD7",
        title_text=y_title,
    )
    if metric_mode == "pct":
        fig.update_yaxes(range=[0, 105])
    fig.update_layout(
        showlegend=not flagged.empty,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            title_text="",
        ),
    )
    return apply_plotly_style(fig, height=345)


def build_heatmap_chart(
    pivots: dict[str, pd.DataFrame],
    value_col: str,
    metric_label: str,
    min_n: int = MIN_N_HEATMAP,
) -> go.Figure:
    """Build competitive sector heatmap masking n < min_n cells in neutral grey."""
    pivot_masked = pivots["masked"]
    pivot_cnt = pivots["counts"]
    ci_df = pivots["ci_text"]

    if value_col == "complaint_pct":
        colorscale = [
            [0.0, "#EFF7F5"],
            [0.25, "#F9F3E6"],
            [0.55, "#E9A97E"],
            [0.8, "#C65A32"],
            [1.0, "#8A2411"],
        ]
    else:
        colorscale = [
            [0.0, "#FDF4F0"],
            [0.3, "#F5EFE4"],
            [0.6, "#88C5B8"],
            [0.85, "#238574"],
            [1.0, "#0B5347"],
        ]

    # Build text matrix & hover customdata
    text_mat = np.empty(pivot_masked.shape, dtype=object)
    hover_mat = np.empty(pivot_masked.shape, dtype=object)
    for i, r in enumerate(pivot_masked.index):
        for j, c in enumerate(pivot_masked.columns):
            val = pivot_masked.iloc[i, j]
            n_val = pivot_cnt.iloc[i, j]
            ci_str = ci_df.iloc[i, j]
            if pd.isna(n_val) or int(n_val) == 0:
                text_mat[i, j] = "—"
                hover_mat[i, j] = f"<b>{r}</b><br>الشركة: {c}<br>لا توجد بيانات"
            elif pd.isna(val):
                text_mat[i, j] = "—"
                hover_mat[i, j] = (
                    f"<b>{r}</b><br>الشركة: {c}<br>"
                    f"عينة غير كافية (n={int(n_val):,} < {min_n})"
                )
            else:
                text_mat[i, j] = f"{val:.1f}%"
                hover_mat[i, j] = (
                    f"<b>{r}</b><br>الشركة: {c}<br>"
                    f"{metric_label}: {val:.1f}%<br>"
                    f"عدد التقييمات: {int(n_val):,}<br>"
                    f"فاصل الثقة (95% Wilson): {ci_str}"
                )

    fig = px.imshow(
        pivot_masked,
        aspect="auto",
        color_continuous_scale=colorscale,
        zmin=0,
        zmax=100,
        labels=dict(x="الشركة", y="الموضوع", color=metric_label),
    )
    fig.update_traces(
        xgap=4,
        ygap=4,
        text=text_mat,
        texttemplate="%{text}",
        textfont=dict(size=13, family="IBM Plex Sans Arabic, Segoe UI, Tahoma, sans-serif"),
        customdata=hover_mat,
        hovertemplate="%{customdata}<extra></extra>",
    )
    fig.update_xaxes(side="top", title_text="", tickfont=dict(size=13, color=PALETTE["ink"]))
    fig.update_yaxes(title_text="", tickfont=dict(size=12.5, color=PALETTE["ink"]))
    fig.update_coloraxes(
        colorbar=dict(
            title=dict(text=metric_label, side="top"),
            thickness=14,
            len=0.85,
            ticksuffix="%",
        )
    )
    dynamic_height = max(360, 56 * len(pivot_masked) + 95)
    apply_plotly_style(fig, height=dynamic_height)
    # Neutral light grey behind masked NaN cells
    fig.update_layout(plot_bgcolor="#EAE8E1")
    return fig


def build_gaps_chart(gaps_df: pd.DataFrame) -> go.Figure:
    """Build horizontal bar chart ranking dynamic net-sentiment gaps."""
    chart_df = gaps_df.copy()
    chart_df["pair_label"] = (
        chart_df["topic_label"]
        + " ("
        + chart_df["worst_app"]
        + " مقابل "
        + chart_df["best_app"]
        + ")"
    )
    chart_df = chart_df.sort_values("gap_size", ascending=True)

    fig = px.bar(
        chart_df,
        x="gap_size",
        y="pair_label",
        orientation="h",
        text="gap_size",
        custom_data=[
            "worst_app",
            "worst_complaint_pct",
            "worst_praise_pct",
            "worst_n",
            "best_app",
            "best_complaint_pct",
            "best_praise_pct",
            "best_n",
        ],
    )
    fig.update_traces(
        marker_color=PALETTE["terracotta"],
        texttemplate="%{text:.1f} نقطة",
        textposition="outside",
        hovertemplate=(
            "<b>%{y}</b><br>"
            "الأضعف (%{customdata[0]}): %{customdata[1]:.1f}% شكاوى · %{customdata[2]:.1f}% مديح (n=%{customdata[3]:,})<br>"
            "الأقوى (%{customdata[4]}): %{customdata[5]:.1f}% شكاوى · %{customdata[6]:.1f}% مديح (n=%{customdata[7]:,})<br>"
            "فجوة صافي الانطباع: %{x:.1f} نقطة<extra></extra>"
        ),
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor="#EBE8DF",
        zeroline=False,
        title_text="فجوة صافي الانطباع (نقطة مئوية)",
        range=[0, max(float(chart_df["gap_size"].max()) * 1.24, 15.0)],
    )
    fig.update_yaxes(showgrid=False, title_text="")
    return apply_plotly_style(fig, height=max(230, 62 * len(chart_df) + 75))


def build_app_vs_sector_chart(
    vs_df: pd.DataFrame,
    selected_app: str,
) -> go.Figure:
    """Build diverging horizontal bar chart of selected_app Net Sentiment minus sector peers average."""
    plot_df = vs_df.sort_values("gap_vs_peers", ascending=True).copy()
    colors = [
        PALETTE["terracotta"] if v < 0 else PALETTE["teal"]
        for v in plot_df["gap_vs_peers"]
    ]
    text_labels = [
        f"+{v:.1f} نقطة" if v > 0 else f"{v:.1f} نقطة"
        for v in plot_df["gap_vs_peers"]
    ]

    fig = go.Figure(
        go.Bar(
            x=plot_df["gap_vs_peers"],
            y=plot_df["topic_label"],
            orientation="h",
            marker_color=colors,
            text=text_labels,
            textposition="outside",
            customdata=np.stack(
                [
                    plot_df["app_net"],
                    plot_df["peers_net"],
                    plot_df["best_peer_app"],
                    plot_df["best_peer_net"],
                ],
                axis=-1,
            ),
            hovertemplate=(
                "<b>%{y}</b><br>"
                f"صافي انطباع {selected_app}: %{{customdata[0]:.1f}}<br>"
                "متوسط باقي القطاع: %{customdata[1]:.1f}<br>"
                "أقوى منافس (%{customdata[2]}): %{customdata[3]:.1f}<br>"
                "الفارق عن متوسط القطاع: %{x:+.1f} نقطة<extra></extra>"
            ),
        )
    )
    max_abs = max(float(plot_df["gap_vs_peers"].abs().max()), 15.0)
    fig.add_vline(x=0, line_width=1.5, line_color="#8C9BA5")
    fig.update_xaxes(
        showgrid=True,
        gridcolor="#EBE8DF",
        zeroline=False,
        title_text=f"فارق صافي انطباع {selected_app} عن متوسط باقي القطاع (نقطة)",
        range=[-max_abs * 1.28, max_abs * 1.28],
    )
    fig.update_yaxes(showgrid=False, title_text="", automargin=True)
    return apply_plotly_style(fig, height=max(240, 58 * len(plot_df) + 75))
