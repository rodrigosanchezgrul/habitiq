import json
import os
import re
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from supabase import Client, create_client

# ==============================================================================
# 1. PAGE CONFIG & MOBILE-RESPONSIVE STYLING
# ==============================================================================
st.set_page_config(
    page_title="HabitIQ — Life OS Habit & Performance Analytics",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2.5rem;
        padding-left: 1rem;
        padding-right: 1rem;
        max-width: 1280px;
    }
    div.stButton > button {
        min-height: 44px;
        border-radius: 8px;
        font-weight: 600;
    }
    div[data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.18);
        padding: 12px 14px;
        border-radius: 10px;
    }
    button[data-baseweb="tab"] {
        font-size: 0.92rem;
        font-weight: 600;
        padding: 8px 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# 2. DOMAIN CONSTANTS & METADATA CODEC (MAPPED TO YOUR LIFE OS HABITS)
# ==============================================================================
HABIT_COLS: Dict[str, str] = {
    "make_up_bed": "Make up the bed",
    "teeth_morning": "Teeth Morning",
    "teeth_evening": "Teeth Evening",
    "tennis_skills": "Tennis skills",
    "english_30_min": "English - 30 min",
    "mass": "Mass",
    "punctual_1st_class": "Punctual 1st class",
    "coronilla": "Coronilla",
    "read": "Read",
    "sleep_11pm": "11:00 sleep",
}

LABEL_TO_KEY: Dict[str, str] = {v.lower().strip(): k for k, v in HABIT_COLS.items()}

DAY_CONTEXT_OPTIONS = [
    "Normal Workday",
    "Class / Study Day",
    "High-Stress / Deadline",
    "Weekend",
    "Travel / Off-Routine",
    "Recovery Day",
]

ENV_TAG_OPTIONS = [
    "Morning Routine Locked",
    "On Campus / Class",
    "Tennis Court",
    "Home Study",
    "Church / Parish",
    "No Phone Before 9 AM",
    "Weekend / Family",
    "Travel / Off-Routine",
]

FRICTION_OPTIONS = [
    "None — Smooth Execution",
    "Late Sleep (Past 11:00 PM)",
    "Overslept / Rushed Morning",
    "Overbooked Class / Study Schedule",
    "Phone Distraction",
    "Low Energy / Fatigue",
    "Travel / Schedule Disruption",
    "Social Event",
]

META_PATTERN = re.compile(r"\[META:(\{.*?\})\]\s*$", re.DOTALL)


def serialize_notes_with_meta(
    went_well: str,
    adjustment: str,
    meta: Dict[str, Any],
) -> str:
    """Combine human-readable reflections and structured [META:{...}] JSON safely."""
    parts: List[str] = []
    if went_well and went_well.strip():
        parts.append(f"Went Well: {went_well.strip()}")
    if adjustment and adjustment.strip():
        parts.append(f"Tomorrow: {adjustment.strip()}")

    clean_meta = {k: v for k, v in meta.items() if v is not None and str(v).strip() != ""}
    meta_json = json.dumps(clean_meta, separators=(",", ":"), ensure_ascii=False)
    parts.append(f"[META:{meta_json}]")
    return "\n".join(parts)


def parse_notes_and_meta(raw_notes: Optional[str]) -> Tuple[str, str, Dict[str, Any]]:
    """Extract Went Well, Tomorrow Adjustment, and [META:{...}] dict without exposing raw JSON."""
    if not raw_notes or str(raw_notes).strip().lower() in ("none", "nan", ""):
        return "", "", {}

    text = str(raw_notes)
    meta: Dict[str, Any] = {}
    match = META_PATTERN.search(text)
    if match:
        try:
            meta = json.loads(match.group(1))
        except json.JSONDecodeError:
            meta = {}
        text = text[: match.start()].strip()

    went_well = ""
    adjustment = ""
    for line in text.splitlines():
        if line.startswith("Went Well:"):
            went_well = line.replace("Went Well:", "", 1).strip()
        elif line.startswith("Tomorrow:"):
            adjustment = line.replace("Tomorrow:", "", 1).strip()
        elif line.strip():
            went_well = f"{went_well} {line.strip()}".strip()

    return went_well, adjustment, meta


def fmt_val(val: Any, decimals: int = 1) -> str:
    """Strict Null vs Zero display formatter: replace NaN/None/'nan' with '-'."""
    if val is None:
        return "-"
    if isinstance(val, str):
        cleaned = val.strip()
        if cleaned == "" or cleaned.lower() in ("nan", "none", "null", "<na>"):
            return "-"
        return cleaned
    try:
        if pd.isna(val) or np.isnan(float(val)):
            return "-"
        num = float(val)
        return f"{num:.{decimals}f}" if decimals > 0 else f"{int(round(num))}"
    except (ValueError, TypeError):
        return str(val)


# ==============================================================================
# 3. SUPABASE CONNECTION & DATA LAYER
# ==============================================================================
@st.cache_resource
def get_supabase_client() -> Tuple[Optional[Client], Optional[str]]:
    url = st.secrets.get("SUPABASE_URL") or os.environ.get("SUPABASE_URL")
    key = st.secrets.get("SUPABASE_KEY") or os.environ.get("SUPABASE_KEY")
    if not url or not key:
        return None, "Missing SUPABASE_URL or SUPABASE_KEY in Streamlit Secrets or environment."
    try:
        client = create_client(url, key)
        return client, None
    except Exception as exc:
        return None, f"Supabase Client Initialization Error: {exc}"


@st.cache_data(ttl=120, show_spinner=False)
def load_habit_logs() -> Tuple[pd.DataFrame, Optional[str]]:
    client, err = get_supabase_client()
    if err or client is None:
        return pd.DataFrame(), err

    try:
        res = (
            client.table("habit_logs")
            .select("*")
            .order("log_date", desc=True)
            .order("id", desc=True)
            .execute()
        )
        rows = res.data or []
        if not rows:
            return pd.DataFrame(), None

        df = pd.DataFrame(rows)
        df["id"] = pd.to_numeric(df["id"], errors="coerce").astype("Int64")
        df["log_date_dt"] = pd.to_datetime(df["log_date"], errors="coerce")
        df["log_date"] = df["log_date_dt"].dt.strftime("%Y-%m-%d")

        parsed = df["notes"].apply(parse_notes_and_meta)
        df["went_well"] = parsed.apply(lambda x: x[0])
        df["adjustment"] = parsed.apply(lambda x: x[1])
        meta_dicts = parsed.apply(lambda x: x[2])

        df["env_tag"] = meta_dicts.apply(lambda m: m.get("env_tag", ""))
        df["strongest_habit"] = meta_dicts.apply(lambda m: m.get("strongest_habit", ""))
        df["weakest_habit"] = meta_dicts.apply(lambda m: m.get("weakest_habit", ""))
        df["friction_cause"] = meta_dicts.apply(lambda m: m.get("friction_cause", ""))

        numeric_cols = ["overall_rating"] + list(HABIT_COLS.keys())
        for col in numeric_cols:
            if col not in df.columns:
                df[col] = meta_dicts.apply(lambda m: m.get(col, np.nan))
            df[col] = pd.to_numeric(df[col], errors="coerce")
            # Enforce strict Null vs Zero: 0 means NULL/untracked
            df.loc[df[col] <= 0, col] = np.nan

        df["tracked_habits_count"] = df[list(HABIT_COLS.keys())].notna().sum(axis=1)
        df["habit_avg_score"] = df[list(HABIT_COLS.keys())].mean(axis=1, skipna=True)
        df["execution_score"] = df["overall_rating"].fillna(df["habit_avg_score"])

        return df, None
    except Exception as exc:
        return pd.DataFrame(), f"Database Read Failed: {exc}"


# ==============================================================================
# 4. ANALYTICS & STREAK HELPERS
# ==============================================================================
def compute_habit_streaks(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    daily = (
        df.sort_values("log_date_dt")
        .groupby("log_date_dt", as_index=False)[list(HABIT_COLS.keys())]
        .max()
    )
    all_dates = pd.date_range(daily["log_date_dt"].min(), daily["log_date_dt"].max(), freq="D")
    daily_full = pd.DataFrame({"log_date_dt": all_dates}).merge(daily, on="log_date_dt", how="left")
    total_logged_days = len(daily)

    records = []
    for col, label in HABIT_COLS.items():
        series = daily_full[col]
        tracked_mask = daily[col].notna() & (daily[col] > 0)
        completed_mask = daily[col].notna() & (daily[col] >= 6.0)

        tracked_days = int(tracked_mask.sum())
        completed_days = int(completed_mask.sum())
        completion_pct = (completed_days / total_logged_days * 100.0) if total_logged_days > 0 else 0.0
        true_mean = daily.loc[tracked_mask, col].mean() if tracked_days > 0 else np.nan

        longest = 0
        running = 0
        for val in series:
            if pd.notna(val) and val >= 6.0:
                running += 1
                longest = max(longest, running)
            else:
                running = 0

        current = 0
        for val in reversed(series.tolist()):
            if pd.notna(val) and val >= 6.0:
                current += 1
            else:
                break

        records.append(
            {
                "habit_key": col,
                "Habit": label,
                "True Avg": fmt_val(true_mean, 1),
                "raw_mean": true_mean,
                "Tracked Days": tracked_days,
                "Executions (≥6)": completed_days,
                "Consistency %": f"{completion_pct:.0f}%",
                "Current Streak": f"{current}d",
                "Longest Streak": f"{longest}d",
            }
        )
    return pd.DataFrame(records)


def get_best_streak_week_means(df: pd.DataFrame) -> pd.Series:
    if df.empty:
        return pd.Series(index=list(HABIT_COLS.keys()), dtype=float)

    daily = (
        df.sort_values("log_date_dt")
        .groupby("log_date_dt", as_index=False)[list(HABIT_COLS.keys()) + ["execution_score"]]
        .mean()
    )
    if len(daily) <= 7:
        return daily[list(HABIT_COLS.keys())].mean(axis=0, skipna=True)

    best_score = -1.0
    best_slice = daily.iloc[-7:]
    for i in range(len(daily) - 6):
        window = daily.iloc[i : i + 7]
        win_score = window["execution_score"].mean(skipna=True)
        if pd.notna(win_score) and win_score > best_score:
            best_score = win_score
            best_slice = window

    return best_slice[list(HABIT_COLS.keys())].mean(axis=0, skipna=True)


# ==============================================================================
# 5. HEADER & SESSION STATE INITIALIZATION
# ==============================================================================
if "save_banner" not in st.session_state:
    st.session_state.save_banner = None
if "last_save_error" not in st.session_state:
    st.session_state.last_save_error = None
if "retry_trigger" not in st.session_state:
    st.session_state.retry_trigger = False

st.title("⚡ HabitIQ — Life OS")
st.caption("Personal Habit & Daily Performance Analytics • Strict Null-Safe Telemetry")

df, load_error = load_habit_logs()

if load_error:
    st.error(f"**Database Connection Issue:** {load_error}")

if not df.empty:
    latest_date = df["log_date"].max()
    last_7 = df[df["log_date_dt"] >= (df["log_date_dt"].max() - pd.Timedelta(days=6))]
    avg_7d = last_7["execution_score"].mean(skipna=True)
    avg_30d = df[df["log_date_dt"] >= (df["log_date_dt"].max() - pd.Timedelta(days=29))][
        "execution_score"
    ].mean(skipna=True)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Logs", f"{len(df)}")
    k2.metric("Latest Log", fmt_val(latest_date, 0))
    k3.metric("7-Day Exec Score", f"{fmt_val(avg_7d)} / 10")
    k4.metric("30-Day Exec Score", f"{fmt_val(avg_30d)} / 10")

# ==============================================================================
# 6. MAIN 5-TAB NAVIGATION
# ==============================================================================
tab_radar, tab_trends, tab_log, tab_inspect, tab_corr = st.tabs(
    [
        "🕸️ Habit Radar & Consistency",
        "📊 Trends & Root-Cause",
        "➕ Log Daily Habits",
        "🔍 Inspect, Edit & DB",
        "🎯 Correlations & Weekly Review",
    ]
)

# ------------------------------------------------------------------------------
# TAB 1: HABIT RADAR & CONSISTENCY LAB
# ------------------------------------------------------------------------------
with tab_radar:
    st.subheader("Habit Radar & Consistency Lab")
    if df.empty:
        st.info("No habit logs found yet. Import your Excel/CSV in Tab 4 or log today's habits in Tab 3.")
    else:
        max_dt = df["log_date_dt"].max()
        df_7d = df[df["log_date_dt"] >= (max_dt - pd.Timedelta(days=6))]
        df_30d = df[df["log_date_dt"] >= (max_dt - pd.Timedelta(days=29))]

        mean_7d = df_7d[list(HABIT_COLS.keys())].mean(axis=0, skipna=True)
        mean_30d = df_30d[list(HABIT_COLS.keys())].mean(axis=0, skipna=True)
        mean_best = get_best_streak_week_means(df)

        labels = list(HABIT_COLS.values())
        keys = list(HABIT_COLS.keys())

        fig_radar = go.Figure()
        for trace_name, series, color, fill_mode in [
            ("Best Streak Week", mean_best, "#10B981", "toself"),
            ("30-Day Average", mean_30d, "#6366F1", "none"),
            ("Last 7 Days", mean_7d, "#F59E0B", "toself"),
        ]:
            r_vals = [float(series[k]) if pd.notna(series[k]) else None for k in keys]
            if any(v is not None for v in r_vals):
                if all(v is not None for v in r_vals):
                    theta_plot = labels + [labels[0]]
                    r_plot = r_vals + [r_vals[0]]
                else:
                    theta_plot = labels
                    r_plot = r_vals
                    fill_mode = "none"

                fig_radar.add_trace(
                    go.Scatterpolar(
                        r=r_plot,
                        theta=theta_plot,
                        name=trace_name,
                        mode="lines+markers",
                        connectgaps=False,
                        fill=fill_mode,
                        opacity=0.82,
                        line=dict(color=color, width=2.5),
                        marker=dict(size=7),
                    )
                )

        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 10], tickvals=[2, 4, 6, 8, 10])),
            showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="center", x=0.5),
            margin=dict(l=40, r=40, t=55, b=35),
            height=440,
        )
        st.plotly_chart(fig_radar, use_container_width=True)

        st.markdown("#### Streak & Consistency Ledger (Execution Threshold: ≥ 6.0)")
        streak_df = compute_habit_streaks(df)
        if not streak_df.empty:
            st.dataframe(
                streak_df[
                    [
                        "Habit",
                        "True Avg",
                        "Tracked Days",
                        "Executions (≥6)",
                        "Consistency %",
                        "Current Streak",
                        "Longest Streak",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )

        st.markdown("#### Recent 14-Day Execution Heatmap")
        recent_14 = (
            df.sort_values("log_date_dt")
            .groupby("log_date", as_index=False)[list(HABIT_COLS.keys())]
            .max()
            .tail(14)
        )
        if not recent_14.empty:
            heat_matrix = recent_14.set_index("log_date")[list(HABIT_COLS.keys())].T
            heat_matrix.index = [HABIT_COLS[k] for k in heat_matrix.index]
            fig_heat = px.imshow(
                heat_matrix,
                labels=dict(x="Date", y="Habit", color="Score"),
                color_continuous_scale="RdYlGn",
                zmin=1,
                zmax=10,
                aspect="auto",
                text_auto=".0f",
            )
            fig_heat.update_layout(margin=dict(l=10, r=10, t=20, b=10), height=340)
            st.plotly_chart(fig_heat, use_container_width=True)

# ------------------------------------------------------------------------------
# TAB 2: TRENDS, STREAKS & FAILURE ROOT-CAUSE ANALYTICS
# ------------------------------------------------------------------------------
with tab_trends:
    st.subheader("Trends & Root-Cause Analytics")
    if df.empty:
        st.info("Log at least 2 days of habits to unlock rolling trend lines and friction diagnostics.")
    else:
        daily_ts = (
            df.sort_values("log_date_dt")
            .groupby("log_date_dt", as_index=False)[list(HABIT_COLS.keys()) + ["execution_score"]]
            .mean()
        )
        daily_ts["Rolling 7D Execution"] = (
            daily_ts["execution_score"].rolling(window=7, min_periods=1).mean()
        )

        selected_habits = st.multiselect(
            "Overlay Individual Habits on Trend Chart",
            options=list(HABIT_COLS.keys()),
            default=["tennis_skills", "english_30_min"],
            format_func=lambda k: HABIT_COLS[k],
        )

        fig_trend = go.Figure()
        fig_trend.add_trace(
            go.Scatter(
                x=daily_ts["log_date_dt"],
                y=daily_ts["execution_score"],
                mode="markers",
                name="Daily Execution Score",
                marker=dict(size=7, color="rgba(148, 163, 184, 0.7)"),
            )
        )
        fig_trend.add_trace(
            go.Scatter(
                x=daily_ts["log_date_dt"],
                y=daily_ts["Rolling 7D Execution"],
                mode="lines",
                name="7-Day Rolling Execution",
                line=dict(color="#10B981", width=3),
            )
        )

        palette = ["#6366F1", "#F59E0B", "#EC4899", "#06B6D4", "#8B5CF6", "#EF4444", "#14B8A6", "#84CC16"]
        for idx, h_key in enumerate(selected_habits):
            rolling_h = daily_ts[h_key].rolling(window=7, min_periods=1).mean()
            fig_trend.add_trace(
                go.Scatter(
                    x=daily_ts["log_date_dt"],
                    y=rolling_h,
                    mode="lines",
                    name=f"{HABIT_COLS[h_key]} (7D)",
                    line=dict(width=2, dash="dot", color=palette[idx % len(palette)]),
                    connectgaps=False,
                )
            )

        fig_trend.update_layout(
            yaxis=dict(range=[0, 10.5], title="Score (1–10)"),
            xaxis=dict(title="Date"),
            legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="left", x=0),
            margin=dict(l=15, r=15, t=40, b=20),
            height=380,
        )
        st.plotly_chart(fig_trend, use_container_width=True)

        col_f1, col_f2 = st.columns(2)
        with col_f1:
            st.markdown("#### Main Friction / Root Cause Breakdown")
            friction_df = df[
                (df["friction_cause"].str.strip() != "")
                & (df["friction_cause"] != "None — Smooth Execution")
            ].copy()
            if friction_df.empty:
                st.info("No friction root causes logged yet.")
            else:
                f_summary = (
                    friction_df.groupby("friction_cause", as_index=False)
                    .agg(Occurrences=("id", "count"), Avg_Exec_Score=("execution_score", "mean"))
                    .sort_values("Occurrences", ascending=False)
                )
                fig_fric = px.bar(
                    f_summary,
                    x="Occurrences",
                    y="friction_cause",
                    orientation="h",
                    color="Avg_Exec_Score",
                    color_continuous_scale="RdYlGn",
                    range_color=[1, 10],
                    labels={"friction_cause": "Root Cause", "Avg_Exec_Score": "Avg Score"},
                )
                fig_fric.update_layout(margin=dict(l=10, r=10, t=20, b=10), height=300)
                st.plotly_chart(fig_fric, use_container_width=True)

        with col_f2:
            st.markdown("#### Performance by Day Context")
            ctx_summary = (
                df.groupby("day_context", as_index=False)
                .agg(Days=("id", "count"), Avg_Score=("execution_score", "mean"))
                .sort_values("Avg_Score", ascending=False)
            )
            fig_ctx = px.bar(
                ctx_summary,
                x="day_context",
                y="Avg_Score",
                text=ctx_summary["Avg_Score"].apply(lambda v: fmt_val(v, 1)),
                color="Avg_Score",
                color_continuous_scale="Blues",
                range_color=[1, 10],
                labels={"day_context": "Context", "Avg_Score": "Avg Execution Score"},
            )
            fig_ctx.update_traces(textposition="outside")
            fig_ctx.update_layout(
                yaxis=dict(range=[0, 11]),
                margin=dict(l=10, r=10, t=20, b=10),
                height=300,
                showlegend=False,
            )
            st.plotly_chart(fig_ctx, use_container_width=True)

# ------------------------------------------------------------------------------
# TAB 3: LOG DAILY HABITS (FAST MOBILE-FIRST FORM)
# ------------------------------------------------------------------------------
with tab_log:
    st.subheader("Log Daily Habits")
    st.caption("Set a slider to `0` if untracked/N/A today (`NULL`). Completed binary habits default well at `10`.")

    if st.session_state.save_banner:
        st.success(st.session_state.save_banner)
        st.session_state.save_banner = None

    if st.session_state.last_save_error:
        st.error(f"Save Failed — Exact Reason: {st.session_state.last_save_error}")
        if st.button("🔄 Try Again", key="btn_retry_save"):
            st.session_state.retry_trigger = True

    with st.form("daily_habit_log_form", clear_on_submit=False):
        h1, h2, h3, h4 = st.columns([1.1, 1.3, 1.0, 1.3])
        with h1:
            log_date_input = st.date_input("Date", value=date.today(), key="form_log_date")
        with h2:
            day_context_input = st.selectbox(
                "Day Context", options=DAY_CONTEXT_OPTIONS, index=0, key="form_day_context"
            )
        with h3:
            overall_rating_input = st.slider(
                "Overall Day Rating", min_value=1, max_value=10, value=8, key="form_overall_rating"
            )
        with h4:
            env_tag_input = st.selectbox(
                "Key Environment Tag",
                options=ENV_TAG_OPTIONS,
                index=0,
                accept_new_options=True,
                key="form_env_tag",
            )

        st.markdown("---")
        st.markdown("**Life OS Habit Pillars** (`0 = Not Tracked Today`, `1–10 = Execution Quality`)")

        habit_scores_input: Dict[str, int] = {}
        habit_items = list(HABIT_COLS.items())
        for row_start in range(0, len(habit_items), 4):
            cols = st.columns(4)
            for idx, (col_key, col_label) in enumerate(habit_items[row_start : row_start + 4]):
                with cols[idx]:
                    habit_scores_input[col_key] = st.slider(
                        col_label, min_value=0, max_value=10, value=0, key=f"form_habit_{col_key}"
                    )

        st.markdown("---")
        s1, s2, s3 = st.columns(3)
        habit_label_list = ["None"] + list(HABIT_COLS.values())
        with s1:
            strongest_input = st.selectbox(
                "Strongest Habit Today",
                options=habit_label_list,
                index=0,
                accept_new_options=True,
                key="form_strongest",
            )
        with s2:
            weakest_input = st.selectbox(
                "Weakest / Missed Habit Today",
                options=habit_label_list,
                index=0,
                accept_new_options=True,
                key="form_weakest",
            )
        with s3:
            friction_input = st.selectbox(
                "Main Friction / Root Cause",
                options=FRICTION_OPTIONS,
                index=0,
                accept_new_options=True,
                key="form_friction",
            )

        r1, r2 = st.columns(2)
        with r1:
            went_well_input = st.text_area(
                "What Went Well Today",
                placeholder="e.g., Completed English 30 min and morning/evening routine...",
                height=90,
                key="form_went_well",
            )
        with r2:
            adjustment_input = st.text_area(
                "Adjustment for Tomorrow",
                placeholder="e.g., Lights out by 11:00 PM sharp...",
                height=90,
                key="form_adjustment",
            )

        submitted = st.form_submit_button("💾 Save Daily Habit Log", type="primary", use_container_width=True)

    if submitted or st.session_state.retry_trigger:
        st.session_state.retry_trigger = False
        client, client_err = get_supabase_client()
        if client_err or client is None:
            st.session_state.last_save_error = client_err or "Supabase client unavailable."
            st.rerun()
        else:
            meta_payload: Dict[str, Any] = {
                "env_tag": env_tag_input,
                "strongest_habit": "" if strongest_input == "None" else strongest_input,
                "weakest_habit": "" if weakest_input == "None" else weakest_input,
                "friction_cause": friction_input,
            }
            for col_key, score_val in habit_scores_input.items():
                if int(score_val) > 0:
                    meta_payload[col_key] = int(score_val)

            notes_packed = serialize_notes_with_meta(
                went_well=went_well_input,
                adjustment=adjustment_input,
                meta=meta_payload,
            )

            db_payload: Dict[str, Any] = {
                "log_date": log_date_input.strftime("%Y-%m-%d"),
                "day_context": day_context_input,
                "overall_rating": int(overall_rating_input),
                "notes": notes_packed,
            }
            for col_key, score_val in habit_scores_input.items():
                db_payload[col_key] = None if int(score_val) == 0 else int(score_val)

            try:
                res = client.table("habit_logs").insert(db_payload).execute()
                if res.data and len(res.data) > 0:
                    new_id = res.data[0].get("id")
                    st.cache_data.clear()
                    st.session_state.last_save_error = None
                    st.session_state.save_banner = (
                        f"Saved, row #{new_id}! ({db_payload['log_date']} — {day_context_input})"
                    )
                    st.rerun()
                else:
                    st.session_state.last_save_error = (
                        "Supabase insert returned an empty data payload (check RLS policies)."
                    )
                    st.rerun()
            except Exception as exc:
                st.session_state.last_save_error = str(exc)
                st.rerun()

# ------------------------------------------------------------------------------
# TAB 4: INSPECT, EDIT, DELETE & CLEAN DATABASE VIEW
# ------------------------------------------------------------------------------
with tab_inspect:
    st.subheader("Inspect, Edit, Delete & Clean Database View")

    if df.empty:
        st.info("No records in `habit_logs` yet. Use the Google Form / Excel Bulk Importer below to load your sheets.")
    else:
        row_options = df["id"].dropna().astype(int).tolist()

        def format_row_option(rid: int) -> str:
            r = df[df["id"] == rid].iloc[0]
            score_str = fmt_val(r["execution_score"], 1)
            return f"Row #{rid} — {r['log_date']} | {r['day_context']} (Score: {score_str})"

        sel_rid = st.selectbox(
            "Select Log Entry to Inspect / Edit",
            options=row_options,
            format_func=format_row_option,
            key="inspect_row_selector",
        )

        sel_row = df[df["id"] == sel_rid].iloc[0]

        with st.container(border=True):
            c_head1, c_head2 = st.columns([3, 1])
            with c_head1:
                st.markdown(f"### Row #{sel_rid} • {sel_row['log_date']} ({sel_row['day_context']})")
                st.markdown(
                    f"**Overall Rating:** `{fmt_val(sel_row['overall_rating'], 0)}/10` &nbsp;|&nbsp; "
                    f"**Environment:** `{fmt_val(sel_row['env_tag'])}` &nbsp;|&nbsp; "
                    f"**Friction:** `{fmt_val(sel_row['friction_cause'])}`"
                )
            with c_head2:
                if st.button(f"🗑️ Delete Row #{sel_rid}", type="secondary", use_container_width=True):
                    client, client_err = get_supabase_client()
                    if client_err or client is None:
                        st.error(f"Delete Failed — Exact Reason: {client_err}")
                    else:
                        try:
                            del_res = client.table("habit_logs").delete().eq("id", int(sel_rid)).execute()
                            if del_res.data is not None:
                                st.cache_data.clear()
                                st.success(f"Deleted Row #{sel_rid}!")
                                st.rerun()
                            else:
                                st.error("Delete Failed — Exact Reason: Empty response from Supabase.")
                        except Exception as exc:
                            st.error(f"Delete Failed — Exact Reason: {exc}")

            m_cols = st.columns(5)
            for idx, (col_key, col_label) in enumerate(HABIT_COLS.items()):
                with m_cols[idx % 5]:
                    st.metric(col_label, fmt_val(sel_row[col_key], 0))

            sp1, sp2 = st.columns(2)
            sp1.markdown(f"**Strongest Habit:** {fmt_val(sel_row['strongest_habit'])}")
            sp2.markdown(f"**Weakest / Missed Habit:** {fmt_val(sel_row['weakest_habit'])}")

            rf1, rf2 = st.columns(2)
            rf1.info(f"**What Went Well:**\n\n{fmt_val(sel_row['went_well'])}")
            rf2.warning(f"**Adjustment for Tomorrow:**\n\n{fmt_val(sel_row['adjustment'])}")

        with st.expander(f"✏️ Edit Row #{sel_rid} In-Place", expanded=False):
            with st.form(f"edit_form_{sel_rid}", clear_on_submit=False):
                ec1, ec2, ec3, ec4 = st.columns(4)
                with ec1:
                    edit_date = st.date_input("Date", value=pd.to_datetime(sel_row["log_date"]).date())
                with ec2:
                    ctx_idx = (
                        DAY_CONTEXT_OPTIONS.index(sel_row["day_context"])
                        if sel_row["day_context"] in DAY_CONTEXT_OPTIONS
                        else 0
                    )
                    edit_ctx = st.selectbox("Day Context", DAY_CONTEXT_OPTIONS, index=ctx_idx)
                with ec3:
                    cur_overall = (
                        int(round(float(sel_row["overall_rating"])))
                        if pd.notna(sel_row["overall_rating"])
                        else 8
                    )
                    edit_overall = st.slider("Overall Rating", 1, 10, value=cur_overall)
                with ec4:
                    edit_env = st.text_input("Environment Tag", value=str(sel_row["env_tag"] or ""))

                edit_habits: Dict[str, int] = {}
                h_items = list(HABIT_COLS.items())
                for r_start in range(0, len(h_items), 4):
                    cols = st.columns(4)
                    for idx, (col_key, col_label) in enumerate(h_items[r_start : r_start + 4]):
                        with cols[idx]:
                            cur_val = (
                                int(round(float(sel_row[col_key])))
                                if pd.notna(sel_row[col_key])
                                else 0
                            )
                            edit_habits[col_key] = st.slider(
                                f"{col_label} (0=N/A)",
                                0,
                                10,
                                value=cur_val,
                                key=f"edit_{sel_rid}_{col_key}",
                            )

                es1, es2, es3 = st.columns(3)
                edit_strongest = es1.text_input(
                    "Strongest Habit", value=str(sel_row["strongest_habit"] or "")
                )
                edit_weakest = es2.text_input(
                    "Weakest Habit", value=str(sel_row["weakest_habit"] or "")
                )
                edit_friction = es3.text_input(
                    "Main Friction / Root Cause", value=str(sel_row["friction_cause"] or "")
                )

                er1, er2 = st.columns(2)
                edit_went_well = er1.text_area(
                    "What Went Well", value=str(sel_row["went_well"] or ""), height=80
                )
                edit_adjustment = er2.text_area(
                    "Adjustment for Tomorrow", value=str(sel_row["adjustment"] or ""), height=80
                )

                update_submitted = st.form_submit_button(
                    f"💾 Update Row #{sel_rid}", type="primary", use_container_width=True
                )

            if update_submitted:
                client, client_err = get_supabase_client()
                if client_err or client is None:
                    st.error(f"Update Failed — Exact Reason: {client_err}")
                else:
                    upd_meta: Dict[str, Any] = {
                        "env_tag": edit_env,
                        "strongest_habit": edit_strongest,
                        "weakest_habit": edit_weakest,
                        "friction_cause": edit_friction,
                    }
                    for col_key, val in edit_habits.items():
                        if int(val) > 0:
                            upd_meta[col_key] = int(val)

                    upd_payload: Dict[str, Any] = {
                        "log_date": edit_date.strftime("%Y-%m-%d"),
                        "day_context": edit_ctx,
                        "overall_rating": int(edit_overall),
                        "notes": serialize_notes_with_meta(
                            edit_went_well, edit_adjustment, upd_meta
                        ),
                    }
                    for col_key, val in edit_habits.items():
                        upd_payload[col_key] = None if int(val) == 0 else int(val)

                    try:
                        upd_res = (
                            client.table("habit_logs")
                            .update(upd_payload)
                            .eq("id", int(sel_rid))
                            .execute()
                        )
                        if upd_res.data and len(upd_res.data) > 0:
                            st.cache_data.clear()
                            st.success(f"Updated, row #{sel_rid}!")
                            st.rerun()
                        else:
                            st.error("Update Failed — Exact Reason: Supabase returned empty data.")
                    except Exception as exc:
                        st.error(f"Update Failed — Exact Reason: {exc}")

        st.markdown("#### Clean Habit Database")
        clean_cols_map = {
            "id": "Row #",
            "log_date": "Date",
            "day_context": "Context",
            "overall_rating": "Overall",
            **HABIT_COLS,
            "env_tag": "Environment",
            "friction_cause": "Friction / Root Cause",
            "went_well": "Went Well",
            "adjustment": "Tomorrow Adjustment",
        }
        clean_df = pd.DataFrame()
        for src_col, display_name in clean_cols_map.items():
            if src_col in df.columns:
                formatted_series = df[src_col].apply(
                    lambda v: fmt_val(v, 0)
                    if src_col in (["id", "overall_rating"] + list(HABIT_COLS.keys()))
                    else fmt_val(v)
                )
                if not (formatted_series == "-").all():
                    clean_df[display_name] = formatted_series

        st.dataframe(clean_df, use_container_width=True, hide_index=True)

        csv_bytes = clean_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Export Clean CSV",
            data=csv_bytes,
            file_name=f"habitiq_export_{date.today().strftime('%Y%m%d')}.csv",
            mime="text/csv",
        )

    # --------------------------------------------------------------------------
    # GOOGLE FORMS & EXCEL BULK IMPORTER (SUPPORTS ALL SHEETS & MULTI-SELECT)
    # --------------------------------------------------------------------------
    st.markdown("---")
    with st.expander("📤 Import Google Form / Excel Sheets (Auto-Parses Comma-Separated Habits)", expanded=True):
        uploaded_files = st.file_uploader(
            "Upload one or both CSV / Excel habit sheets",
            type=["csv", "xlsx"],
            accept_multiple_files=True,
        )
        if uploaded_files:
            frames: List[pd.DataFrame] = []
            for uf in uploaded_files:
                if uf.name.endswith(".xlsx"):
                    xls = pd.ExcelFile(uf)
                    for sheet in xls.sheet_names:
                        s_df = pd.read_excel(uf, sheet_name=sheet)
                        s_df.columns = [str(c).strip() for c in s_df.columns]
                        frames.append(s_df)
                else:
                    c_df = pd.read_csv(uf)
                    c_df.columns = [str(c).strip() for c in c_df.columns]
                    frames.append(c_df)

            raw_df = pd.concat(frames, ignore_index=True)
            st.write(f"Loaded **{len(raw_df)}** total rows across {len(uploaded_files)} file(s).")
            st.dataframe(raw_df.head(10), use_container_width=True, hide_index=True)

            cols_available = list(raw_df.columns)
            default_date_idx = next(
                (i for i, c in enumerate(cols_available) if "date" in c.lower()), 0
            )
            default_habits_idx = next(
                (i for i, c in enumerate(cols_available) if "habit" in c.lower()),
                len(cols_available) - 1,
            )

            ic1, ic2, ic3 = st.columns(3)
            with ic1:
                date_col = st.selectbox("Date Column", options=cols_available, index=default_date_idx)
            with ic2:
                habits_list_col = st.selectbox(
                    "Comma-Separated Habits Column",
                    options=["(None — Use Numeric Columns)"] + cols_available,
                    index=default_habits_idx + 1,
                )
            with ic3:
                completed_score = st.slider(
                    "Score Assigned to Checked Habits", min_value=6, max_value=10, value=10
                )

            merge_same_date = st.checkbox(
                "Merge duplicate dates (e.g., combining two logs on 2026-10-18 into one complete day)",
                value=True,
            )

            if st.button("🚀 Import & Sync to Supabase", type="primary"):
                client, client_err = get_supabase_client()
                if client_err or client is None:
                    st.error(f"Import Failed — Exact Reason: {client_err}")
                else:
                    existing_dates = set(df["log_date"].dropna().tolist()) if not df.empty else set()
                    grouped_records: Dict[str, Dict[str, Any]] = {}

                    for _, r in raw_df.iterrows():
                        dt_parsed = pd.to_datetime(r.get(date_col), errors="coerce")
                        if pd.isna(dt_parsed):
                            continue
                        dt_str = dt_parsed.strftime("%Y-%m-%d")
                        if dt_str in existing_dates:
                            continue

                        if dt_str not in grouped_records or not merge_same_date:
                            key_id = dt_str if merge_same_date else f"{dt_str}_{len(grouped_records)}"
                            grouped_records[key_id] = {
                                "log_date": dt_str,
                                "day_context": "Normal Workday",
                                "habits": {k: None for k in HABIT_COLS.keys()},
                                "extra_tags": [],
                            }

                        target = grouped_records[dt_str if merge_same_date else key_id]

                        if habits_list_col != "(None — Use Numeric Columns)" and pd.notna(
                            r.get(habits_list_col)
                        ):
                            items = [
                                item.strip()
                                for item in str(r[habits_list_col]).split(",")
                                if item.strip()
                            ]
                            for item in items:
                                h_key = LABEL_TO_KEY.get(item.lower())
                                if h_key:
                                    target["habits"][h_key] = int(completed_score)
                                elif item not in target["extra_tags"]:
                                    target["extra_tags"].append(item)

                    rows_to_insert: List[Dict[str, Any]] = []
                    for rec in grouped_records.values():
                        completed_count = sum(
                            1 for v in rec["habits"].values() if v is not None and v > 0
                        )
                        auto_rating = min(10, max(5, completed_count + 4))
                        meta_dict: Dict[str, Any] = {
                            "source": "Google Form Import",
                        }
                        if rec["extra_tags"]:
                            meta_dict["unmapped_habits"] = ", ".join(rec["extra_tags"])
                        for k, v in rec["habits"].items():
                            if v is not None:
                                meta_dict[k] = v

                        row_payload: Dict[str, Any] = {
                            "log_date": rec["log_date"],
                            "day_context": rec["day_context"],
                            "overall_rating": auto_rating,
                            "notes": serialize_notes_with_meta("", "", meta_dict),
                        }
                        row_payload.update(rec["habits"])
                        rows_to_insert.append(row_payload)

                    if not rows_to_insert:
                        st.warning("No new dates to import (all dates in file already exist in Supabase).")
                    else:
                        try:
                            ins_res = client.table("habit_logs").insert(rows_to_insert).execute()
                            if ins_res.data and len(ins_res.data) > 0:
                                st.cache_data.clear()
                                st.success(f"Imported {len(ins_res.data)} merged daily rows into Supabase!")
                                st.rerun()
                            else:
                                st.error("Import Failed — Exact Reason: Empty response from Supabase.")
                        except Exception as exc:
                            st.error(f"Import Failed — Exact Reason: {exc}")

# ------------------------------------------------------------------------------
# TAB 5: HABIT-TO-OUTCOME CORRELATION & WEEKLY REVIEW
# ------------------------------------------------------------------------------
with tab_corr:
    st.subheader("Keystone Habit Correlations & Automated Weekly Review")

    if df.empty or len(df) < 3:
        st.info("Log or import at least 3 days of habits to generate correlation matrices and keystone insights.")
    else:
        max_dt = df["log_date_dt"].max()
        week_df = df[df["log_date_dt"] >= (max_dt - pd.Timedelta(days=6))]
        week_means = week_df[list(HABIT_COLS.keys())].mean(axis=0, skipna=True).dropna()

        with st.container(border=True):
            st.markdown("#### 📋 Automated Weekly Executive Review (Last 7 Days)")
            if week_means.empty:
                st.write("No individual habits scored in the last 7 days.")
            else:
                top_key = week_means.idxmax()
                bot_key = week_means.idxmin()
                top_score = week_means[top_key]
                bot_score = week_means[bot_key]

                recent_frictions = week_df[
                    (week_df["friction_cause"].str.strip() != "")
                    & (week_df["friction_cause"] != "None — Smooth Execution")
                ]["friction_cause"]
                top_friction = (
                    recent_frictions.mode().iloc[0] if not recent_frictions.empty else "None logged"
                )

                w1, w2, w3 = st.columns(3)
                w1.metric("🏆 Top-Performing Habit", HABIT_COLS[top_key], f"{top_score:.1f} / 10")
                w2.metric("⚠️ #1 Bottleneck Habit", HABIT_COLS[bot_key], f"{bot_score:.1f} / 10")
                w3.metric("🧱 Primary Friction", top_friction)

        st.markdown("#### Habit Co-Occurrence & Outcome Correlation Matrix")
        corr_cols = list(HABIT_COLS.keys()) + ["overall_rating"]
        corr_labels = {**HABIT_COLS, "overall_rating": "Overall Day Rating"}
        corr_df = df[corr_cols].rename(columns=corr_labels).corr(method="pearson", min_periods=2)

        fig_corr = px.imshow(
            corr_df,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="auto",
        )
        fig_corr.update_layout(margin=dict(l=10, r=10, t=20, b=10), height=440)
        st.plotly_chart(fig_corr, use_container_width=True)
