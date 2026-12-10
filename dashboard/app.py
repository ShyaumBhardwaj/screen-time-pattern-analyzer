"""Streamlit dashboard: trends, live risk, model quality and pipeline health.

Run with ``screentime dashboard`` or ``streamlit run dashboard/app.py``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from screentime import dashboard_data as dd
from screentime.config import Settings
from screentime.insights import label

# Reference categorical order (blue, orange, aqua, yellow, magenta) + neutral for "other".
SERIES = {"productivity": "#257de0", "communication": "#f47230", "social": "#00b894",
          "video": "#f2a600", "other": "#9c9c9c"}
BLUE, RED, GRAY = "#257de0", "#ec4647", "#9c9c9c"
SEQ_BLUE = [[0, "#f4f8fe"], [0.25, "#b6d5f8"], [0.5, "#6aabf1"], [0.75, "#2370cd"], [1, "#0e3d7e"]]
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def _args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=None)
    return p.parse_known_args(sys.argv[1:])[0]


def _layout(fig: go.Figure, height: int = 320, **kw) -> go.Figure:
    kw.setdefault("hovermode", "x unified")
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", y=1.12, x=0, traceorder="normal"), **kw)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.15)", zeroline=False)
    return fig


st.set_page_config(page_title="Screen Time Pattern Analyzer", layout="wide")
args = _args()
settings = Settings(data_dir=Path(args.data_dir)) if args.data_dir else Settings()


@st.cache_data(ttl=60, show_spinner="Loading feature store…")
def load(data_dir: str) -> dd.DashboardData:
    return dd.load(Settings(data_dir=Path(data_dir)))


data = load(str(settings.data_dir))
st.title("Screen Time Pattern Analyzer")

if data.window_stats.empty:
    st.info("No data yet. Run `screentime demo` (synthetic) or drop exports into "
            f"`{settings.inbox_dir}` and run `screentime run`.")
    st.stop()

card = data.card
if card and card["data"]["synthetic_share"] > 0:
    st.warning(f"**Synthetic data.** {card['data']['note']}", icon="⚠️")

users = sorted(data.window_stats["user_id"].unique())
with st.sidebar:
    default = 0
    if not data.now.empty:  # open on whoever is most at risk right now
        default = users.index(data.now.sort_values("risk").iloc[-1]["user_id"])
    user = st.selectbox("Person / device", users, index=default)
    stats_u = data.window_stats[data.window_stats["user_id"] == user]
    first = stats_u["window_end"].min().date()
    last = stats_u["window_end"].max().date()
    rng = st.date_input("Date range", (max(first, last - pd.Timedelta(days=27)), last),
                        min_value=first, max_value=last)
    st.caption(f"Data dir: `{settings.data_dir}`")

lo, hi = (rng if isinstance(rng, tuple) and len(rng) == 2 else (first, last))
in_range = (stats_u["window_end"].dt.date >= lo) & (stats_u["window_end"].dt.date <= hi)
stats = stats_u[in_range]

tab_now, tab_trends, tab_forecast, tab_model, tab_pipe = st.tabs(
    ["Right now", "Trends", "Forecast timeline", "Model", "Pipeline"])

# --- Right now -------------------------------------------------------------------------
with tab_now:
    if data.now.empty:
        st.info("Train a model (`screentime train`) to see live risk.")
    else:
        row = data.now[data.now["user_id"] == user]
        if row.empty:
            st.info("No fresh features for this person in the online store.")
        else:
            r = row.iloc[0]
            c1, c2, c3 = st.columns(3)
            c1.metric("Risk of a low-focus stretch in the next hour", f"{r['risk']:.0%}")
            c2.metric("Nudge threshold", f"{card['threshold']:.0%}")
            c3.metric("Features as of (UTC)", f"{r['ts']:%d %b %H:%M}")
            if r["alert"]:
                st.error("**Heads up:** the pattern of the last hour usually comes right before "
                         "a scattered, low-focus stretch.")
            else:
                st.success("No nudge: recent usage doesn't look like the run-up to a low-focus stretch.")
            if r["drivers"]:
                st.subheader("What's driving it")
                for d in r["drivers"]:
                    st.markdown(f"- **{d['label'].capitalize()}** is {d['direction']} than usual "
                                f"({d['value']:.2f} vs. typical {d['typical']:.2f}).  \n"
                                f"  _Try:_ {d['suggestion']}")
            st.caption("Drivers are the model's most important precursors where this person's "
                       "current value is furthest from their own 7-day median.")

# --- Trends ----------------------------------------------------------------------------
with tab_trends:
    usage = dd.daily_usage(stats)
    beh = dd.daily_behaviour(stats)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Avg screen time / day", f"{beh['screen_hours'].mean():.1f} h")
    k2.metric("Avg low-focus screen time / day", f"{beh['low_focus_hours'].mean():.1f} h")
    k3.metric("App switches / active min", f"{beh['switches_per_active_min'].mean():.2f}")
    k4.metric("Pickups / day", f"{beh['pickups'].mean():.0f}")

    fig = go.Figure()
    for cat, color in SERIES.items():
        part = usage[usage["category"] == cat]
        fig.add_bar(x=part["day"], y=part["minutes"] / 60, name=cat, marker_color=color,
                    marker_line=dict(color="white", width=1),
                    hovertemplate="%{y:.1f} h")
    st.subheader("Screen time by category")
    st.plotly_chart(_layout(fig, barmode="stack", yaxis_title="hours"), use_container_width=True)

    a, b = st.columns(2)
    with a:
        st.subheader("Screen time in low-focus windows")
        fig = go.Figure(go.Scatter(x=beh["day"], y=beh["low_focus_hours"], mode="lines+markers",
                                   line=dict(color=RED, width=2), marker=dict(size=8),
                                   name="low-focus hours", hovertemplate="%{y:.2f} h"))
        fig.add_scatter(x=beh["day"], y=beh["low_focus_hours"].rolling(7, min_periods=1).mean(),
                        mode="lines", line=dict(color=GRAY, width=2, dash="dot"),
                        name="7-day average", hovertemplate="%{y:.2f} h")
        st.plotly_chart(_layout(fig, yaxis_title="hours"), use_container_width=True)
    with b:
        st.subheader("Typical session length")
        fig = go.Figure(go.Scatter(x=beh["day"], y=beh["median_session_s"], mode="lines+markers",
                                   line=dict(color=BLUE, width=2), marker=dict(size=8),
                                   name="median session", hovertemplate="%{y:.0f} s"))
        st.plotly_chart(_layout(fig, yaxis_title="seconds", showlegend=False),
                        use_container_width=True)

    st.subheader("When do low-focus stretches happen?")
    heat = dd.hourly_low_focus(stats)
    if not heat.empty:
        fig = go.Figure(go.Heatmap(
            z=heat.values, x=[f"{h:02d}:00" for h in heat.columns],
            y=[WEEKDAYS[i] for i in heat.index], colorscale=SEQ_BLUE, zmin=0, zmax=1,
            xgap=2, ygap=2, hoverongaps=False, colorbar=dict(title="share", tickformat=".0%"),
            hovertemplate="%{y} %{x}: %{z:.0%} of active windows low-focus<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(_layout(fig, height=300, hovermode="closest"), use_container_width=True)
        st.caption("Share of active 15-minute windows that were low-focus. Blank cells: no usage.")
    with st.expander("Daily table"):
        st.dataframe(beh.round(2), use_container_width=True, hide_index=True)

# --- Forecast timeline -----------------------------------------------------------------
with tab_forecast:
    preds_u = data.predictions[data.predictions["user_id"] == user]
    if preds_u.empty or card is None:
        st.info("No predictions yet: run the pipeline after training a model.")
    else:
        def _day(ts: pd.Series) -> pd.Series:  # a window ending at 00:00 belongs to the day before
            return (ts - pd.Timedelta(minutes=1)).dt.date

        counts = _day(preds_u["ts"]).value_counts().sort_index()
        days = list(counts.index)
        full_days = [d for d in days if counts[d] >= 48]
        day = st.select_slider("Day", options=days, value=(full_days or days)[-1])
        p = preds_u[_day(preds_u["ts"]) == day]
        w = stats_u[_day(stats_u["window_end"]) == day]
        n_u = data.nudges[data.nudges["user_id"] == user]
        nudges = n_u[_day(n_u["ts"]) == day]
        fig = go.Figure()
        for t in w.loc[w["low_focus"] == 1, "window_end"]:
            fig.add_vrect(x0=t - pd.Timedelta(minutes=15), x1=t, fillcolor=RED, opacity=0.12,
                          line_width=0)
        fig.add_scatter(x=p["ts"], y=p["risk"], mode="lines", name="predicted risk",
                        line=dict(color=BLUE, width=2), hovertemplate="%{y:.0%}")
        fig.add_hline(y=card["threshold"], line=dict(color=GRAY, dash="dash", width=1),
                      annotation_text="nudge threshold", annotation_position="top left")
        risk_at = p.set_index("ts")["risk"]
        fig.add_scatter(x=nudges["ts"], y=risk_at.reindex(nudges["ts"]).values, mode="markers",
                        name="nudge sent", marker=dict(size=11, color=BLUE, symbol="diamond",
                                                       line=dict(color="white", width=2)))
        fig.add_scatter(x=[None], y=[None], mode="markers", name="actual low-focus window",
                        marker=dict(size=11, color=RED, opacity=0.3, symbol="square"))
        st.plotly_chart(_layout(fig, height=380, yaxis=dict(range=[0, 1], tickformat=".0%")),
                        use_container_width=True)
        st.caption("Blue: risk that a low-focus stretch starts within the next hour, scored at the "
                   "end of each 15-minute window. Red bands: windows that turned out low-focus. "
                   "Nudges fire when risk crosses the threshold outside a low-focus window, then stay "
                   "quiet for an hour.")

# --- Model -----------------------------------------------------------------------------
with tab_model:
    if card is None:
        st.info("No model trained yet.")
    else:
        st.markdown(f"**Task.** {card['task']}  \n**Selected model:** `{card['model']}` "
                    f"(picked by walk-forward PR-AUC)  \n**Data:** {card['data']['rows']:,} labelled "
                    f"windows from {card['data']['users']} people, holdout from "
                    f"{card['data']['holdout_start'][:10]}.")
        m = pd.DataFrame(card["holdout"]).T[["roc_auc", "pr_auc", "brier", "precision", "recall"]]
        m.columns = ["ROC-AUC", "PR-AUC", "Brier (lower is better)", "Precision", "Recall"]
        st.subheader("Held-out period: model vs. baselines")
        st.dataframe(m.style.format("{:.3f}"), use_container_width=True)
        ep = card["holdout_episodes"]
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Episodes nudged in advance", f"{ep['episode_recall']:.0%}",
                  help=f"{ep['episodes_caught']} of {ep['episodes']} low-focus episodes")
        e2.metric("Median warning lead time", f"{ep['median_lead_minutes']:.0f} min")
        e3.metric("Nudges per person-day", f"{ep['alerts_per_user_day']:.1f}")
        e4.metric("Nudges followed by low focus", f"{ep['nudge_precision']:.0%}")

        a, b = st.columns(2)
        with a:
            st.subheader("Top precursors")
            imp = data.importance.head(12).iloc[::-1]
            fig = go.Figure(go.Bar(x=imp["importance"], y=[label(f) for f in imp["feature"]],
                                   orientation="h", marker_color=BLUE,
                                   error_x=dict(type="data", array=imp["std"], color=GRAY),
                                   hovertemplate="%{x:.3f}<extra></extra>"))
            st.plotly_chart(_layout(fig, height=420, hovermode="closest",
                                    xaxis_title="drop in PR-AUC when shuffled"),
                            use_container_width=True)
        with b:
            st.subheader("Calibration (holdout)")
            rel = dd.reliability(data.holdout)
            fig = go.Figure()
            fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="perfect",
                            line=dict(color=GRAY, dash="dot", width=1))
            fig.add_scatter(x=rel["predicted"], y=rel["observed"], mode="lines+markers",
                            name="model", line=dict(color=BLUE, width=2), marker=dict(size=8),
                            customdata=rel["n"],
                            hovertemplate="predicted %{x:.0%} → observed %{y:.0%} (n=%{customdata})")
            st.plotly_chart(_layout(fig, height=420, hovermode="closest",
                                    xaxis=dict(title="predicted risk", tickformat=".0%"),
                                    yaxis=dict(title="observed rate", tickformat=".0%")),
                            use_container_width=True)
        with st.expander("Model card (JSON)"):
            st.code(dd.card_json(card), language="json")

# --- Pipeline --------------------------------------------------------------------------
with tab_pipe:
    st.subheader("Scheduled runs")
    if data.runs.empty:
        st.info("No pipeline runs logged yet.")
    else:
        runs = data.runs.copy()
        runs["new_events"] = runs["ingest"].apply(lambda d: d.get("rows_new") if isinstance(d, dict) else None)
        cols = [c for c in ["started_at", "status", "new_events", "scored", "duration_s",
                            "trained_run", "error"] if c in runs.columns]
        st.dataframe(runs[cols].iloc[::-1], use_container_width=True, hide_index=True)
    st.subheader("Ingested files")
    files = pd.DataFrame(data.manifest.get("files", {}).values())
    st.dataframe(files, use_container_width=True, hide_index=True)
    st.subheader("Feature store watermarks")
    st.json(data.watermarks, expanded=False)
