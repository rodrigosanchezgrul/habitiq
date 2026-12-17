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
# 1. PAGE CONFIG & MOBILE-FIRST STYLING
# ==============================================================================
st.set_page_config(
    page_title="HabitIQ — Life OS Analytics",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.1rem;
        padding-bottom: 2.5rem;
        padding-left: 1rem;
        padding-right: 1rem;
        max-width: 1280px;
    }
    div.stButton > button {
        min-height: 44px;
        border-radius: 10px;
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
# 2. ALL 31 LIFE OS HABITS, ROUTINE BUCKETS & WEEKLY TARGETS
# ==============================================================================
SQL_HABIT_COLS = {
    "make_up_bed",
    "teeth_morning",
    "teeth_evening",
    "tennis_skills",
    "english_30_min",
    "mass",
    "punctual_1st_class",
    "coronilla",
    "read",
    "sleep_11pm",
}

HABIT_COLS: Dict[str, str] = {
    "make_up_bed": "Make up the bed",
    "teeth_evening": "Teeth Evening",
    "english_30_min": "English - 30 min",
    "teeth_morning": "Teeth Morning",
    "punctual_1st_class": "Punctual 1st class",
    "cold_shower": "Cold Shower",
    "gym": "Gym",
    "tennis_skills": "Tennis skills",
    "mass": "Mass",
    "bring_sally_up": "Bring Sally Up",
    "face_morning": "Face Morning",
    "wake_7am": "7:00 wake up",
    "sit_3x45": "3 sets, 45 sec sit",
    "stretch_legs": "Stretch legs",
    "read": "Read",
    "coronilla": "Coronilla",
    "drive": "Drive",
    "tenis_serve": "Tenis Serve",
    "soccer_5min": "Soccer 5 minutes",
    "teeth_afternoon": "Teeth Afternoon",
    "diary_agenda": "Diary or Agenda",
    "padel": "Padel",
    "face_evening": "Face Evening",
    "bicycle_10min": "10 min bycicle",
    "rubber_band": "Rubber band",
    "sleep_11pm": "11:00 sleep",
    "wake_630am": "6:30 wake up",
    "bicycle_5min": "5 min Bycicle",
    "tenis_serve_skills": "Tenis Serve and tennis skills",
    "plancha_830": "Plancha 8:30 min",
    "run": "Run",
}

CORE_HABIT_KEYS = [
    "make_up_bed",
    "teeth_evening",
    "english_30_min",
    "teeth_morning",
    "punctual_1st_class",
    "cold_shower",
    "tennis_skills",
    "mass",
    "bring_sally_up",
    "face_morning",
    "sit_3x45",
    "stretch_legs",
    "read",
    "coronilla",
    "drive",
    "teeth_afternoon",
    "face_evening",
    "bicycle_10min",
    "sleep_11pm",
    "wake_630am",
]

# Feature 2: Time-of-Day Routine Buckets for your 20 Core Habits
ROUTINE_BUCKETS: Dict[str, List[str]] = {
    "🌅 Morning Routine": [
        "wake_630am",
        "make_up_bed",
        "teeth_morning",
        "cold_shower",
        "face_morning",
        "punctual_1st_class",
    ],
    "☀️ Daytime & Training": [
        "english_30_min",
        "tennis_skills",
        "mass",
        "drive",
        "teeth_afternoon",
        "bring_sally_up",
        "sit_3x45",
        "stretch_legs",
        "bicycle_10min",
    ],
    "🌙 Evening Wind-Down": [
        "teeth_evening",
        "face_evening",
        "read",
        "coronilla",
        "sleep_11pm",
    ],
}

# Feature 3: Flexible Weekly Targets (days/week)
WEEKLY_TARGETS: Dict[str, int] = {
    "make_up_bed": 7,
    "teeth_morning": 7,
    "teeth_evening": 7,
    "face_morning": 7,
    "face_evening": 7,
    "sleep_11pm": 6,
    "english_30_min": 5,
    "punctual_1st_class": 5,
    "cold_shower": 5,
    "wake_630am": 5,
    "read": 5,
    "coronilla": 5,
    "teeth_afternoon": 5,
    "tennis_skills": 4,
    "stretch_legs": 4,
    "bring_sally_up": 3,
    "sit_3x45": 3,
    "bicycle_10min": 3,
    "drive": 3,
    "mass": 1,
}

# Feature 5: One-Tap Mood / Energy Options
MOOD_OPTIONS = {
    0: "— Skip",
    1: "😫 Low",
    2: "😐 Okay",
    3: "🙂 Good",
    4: "🔥 Peak",
}

ALIAS_TO_KEY: Dict[str, str] = {
    **{v.lower().strip(): k for k, v in HABIT_COLS.items()},
    "5 min bycicle": "bicycle_5min",
}

DAY_CONTEXT_OPTIONS = [
    "Normal Day",
    "Class / Study",
    "Weekend",
    "Training / Match",
    "Travel / Off-Routine",
]

META_PATTERN = re.compile(r"\[META:(\{.*?\})\]\s*$", re.DOTALL)


def serialize_notes_with_meta(note_text: str, meta: Dict[str, Any]) -> str:
    parts: List[str] = []
    if note_text and note_text.strip():
        parts.append(note_text.strip())
    clean_meta = {k: v for k, v in meta.items() if v is not None and str(v).strip() != ""}
    meta_json = json.dumps(clean_meta, separators=(",", ":"), ensure_ascii=False)
    parts.append(f"[META:{meta_json}]")
    return "\n".join(parts)


def parse_notes_and_meta(raw_notes: Optional[str]) -> Tuple[str, Dict[str, Any]]:
    if not raw_notes or str(raw_notes).strip().lower() in ("none", "nan", ""):
        return "", {}
    text = str(raw_notes)
    meta: Dict[str, Any] = {}
    match = META_PATTERN.search(text)
    if match:
        try:
            meta = json.loads(match.group(1))
        except json.JSONDecodeError:
            meta = {}
        text = text[: match.start()].strip()
    return text, meta


def fmt_val(val: Any, decimals: int = 1) -> str:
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
        return None, "Missing SUPABASE_URL or SUPABASE_KEY in Streamlit Secrets."
    try:
        return create_client(url, key), None
    except Exception as exc:
        return None, f"Supabase Client Error: {exc}"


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
            .limit(2500)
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
        df["clean_note"] = parsed.apply(lambda x: x[0])
        meta_dicts = parsed.apply(lambda x: x[1])

        df["mood_score"] = pd.to_numeric(
            meta_dicts.apply(lambda m: m.get("mood", np.nan)), errors="coerce"
        )
        df.loc[df["mood_score"] <= 0, "mood_score"] = np.nan

        for col, label in HABIT_COLS.items():
            meta_series = meta_dicts.apply(lambda m: m.get(col, np.nan))
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(
                    pd.to_numeric(meta_series, errors="coerce")
                )
            else:
                df[col] = pd.to_numeric(meta_series, errors="coerce")

            def check_legacy_extra(m: Dict[str, Any], target_label: str = label) -> float:
                raw_extra = str(m.get("extra_habits", ""))
                if not raw_extra:
                    return np.nan
                items = [x.strip().lower() for x in raw_extra.split(",")]
                if target_label.lower() in items or (
                    target_label == "5 min Bycicle" and "5 min bycicle" in items
                ):
                    return 10.0
                return np.nan

            legacy_hits = meta_dicts.apply(check_legacy_extra)
            df[col] = df[col].fillna(legacy_hits)
            df.loc[df[col] <= 0, col] = np.nan

        df["overall_rating"] = pd.to_numeric(df.get("overall_rating"), errors="coerce")
        df.loc[df["overall_rating"] <= 0, "overall_rating"] = np.nan

        df["habits_done_count"] = df[list(HABIT_COLS.keys())].notna().sum(axis=1)
        df["day_of_week"] = df["log_date_dt"].dt.day_name()
        df["month_period"] = df["log_date_dt"].dt.to_period("M").astype(str)

        return df, None
    except Exception as exc:
        return pd.DataFrame(), f"Database Read Failed: {exc}"


def build_db_payload(
    log_date_str: str,
    day_context: str,
    completed_keys: List[str],
    note_text: str,
    mood_score: int = 0,
) -> Dict[str, Any]:
    meta_payload: Dict[str, Any] = {}
    for k in completed_keys:
        meta_payload[k] = 10
    if mood_score and int(mood_score) > 0:
        meta_payload["mood"] = int(mood_score)

    auto_rating = min(10, max(4, len(completed_keys) + 3)) if completed_keys else 4
    payload: Dict[str, Any] = {
        "log_date": log_date_str,
        "day_context": day_context,
        "overall_rating": auto_rating,
        "notes": serialize_notes_with_meta(note_text, meta_payload),
    }
    for sql_col in SQL_HABIT_COLS:
        payload[sql_col] = 10 if sql_col in completed_keys else None
    return payload


# ==============================================================================
# 4. ANALYTICS ENGINE (STRENGTH SCORE + BOUNCE-BACK RATE + STREAKS)
# ==============================================================================
def compute_full_leaderboard(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    daily = (
        df.sort_values("log_date_dt")
        .groupby("log_date_dt", as_index=False)[list(HABIT_COLS.keys())]
        .max()
    )
    total_logged = len(daily)
    all_dates = pd.date_range(daily["log_date_dt"].min(), daily["log_date_dt"].max(), freq="D")
    cal_df = pd.DataFrame({"log_date_dt": all_dates}).merge(daily, on="log_date_dt", how="left")

    rows = []
    for k, label in HABIT_COLS.items():
        done_mask = daily[k].notna() & (daily[k] > 0)
        done_count = int(done_mask.sum())
        pct_all = (done_count / total_logged * 100.0) if total_logged > 0 else 0.0

        # Feature 1: Exponential Habit Strength Score (0-100%, Loop-style momentum)
        strength = 0.0
        alpha = 0.07
        cal_vals = [1 if (pd.notna(v) and v > 0) else 0 for v in cal_df[k].tolist()]
        for v in cal_vals:
            strength = strength * (1.0 - alpha) + (100.0 * alpha if v == 1 else 0.0)

        # Feature 6: "Never Miss Twice" Bounce-Back Rate %
        misses = 0
        bounces = 0
        started = False
        for i in range(len(cal_vals) - 1):
            if cal_vals[i] == 1:
                started = True
            elif started and cal_vals[i] == 0:
                misses += 1
                if cal_vals[i + 1] == 1:
                    bounces += 1
        bounce_rate = round((bounces / misses * 100.0), 0) if misses > 0 else (100.0 if done_count > 0 else 0.0)

        longest = 0
        curr = 0
        for v in cal_vals:
            if v == 1:
                curr += 1
                longest = max(longest, curr)
            else:
                curr = 0

        current_streak = 0
        for v in reversed(cal_vals):
            if v == 1:
                current_streak += 1
            else:
                break

        rows.append(
            {
                "key": k,
                "Habit": label,
                "Days Done": done_count,
                "Consistency %": round(pct_all, 1),
                "Strength %": round(strength, 1),
                "Bounce-Back %": int(bounce_rate),
                "Longest Streak": longest,
                "Current Streak": current_streak,
            }
        )
    return pd.DataFrame(rows).sort_values(["Days Done", "Strength %"], ascending=[False, False])


# ==============================================================================
# 5. HEADER, TIMEFRAME FILTER & KPI RIBBON
# ==============================================================================
if "save_banner" not in st.session_state:
    st.session_state.save_banner = None
if "last_save_error" not in st.session_state:
    st.session_state.last_save_error = None
if "retry_trigger" not in st.session_state:
    st.session_state.retry_trigger = False

st.title("⚡ HabitIQ — Life OS Analyzer")
st.caption("31-Habit Performance Telemetry • Strength Scores, Weekly Targets & 5-Second Check-In")

df, load_error = load_habit_logs()
if load_error:
    st.error(f"**Database Connection Issue:** {load_error}")

df_full = df.copy()

if not df_full.empty:
    f_col1, f_col2 = st.columns([1.1, 1.4])
    with f_col1:
        view_mode = st.radio(
            "Filter Period",
            options=["By Year", "By Month", "By Week", "All Time"],
            horizontal=True,
            key="global_period_mode",
        )
    with f_col2:
        if view_mode == "By Year":
            years = sorted(df_full["log_date_dt"].dt.year.dropna().astype(int).unique().tolist(), reverse=True)
            sel_year = st.selectbox("Select Year", options=years, index=0, key="sel_filter_year")
            df = df_full[df_full["log_date_dt"].dt.year == sel_year].copy()
        elif view_mode == "By Month":
            months = sorted(df_full["month_period"].dropna().unique().tolist(), reverse=True)
            sel_month = st.selectbox("Select Month", options=months, index=0, key="sel_filter_month")
            df = df_full[df_full["month_period"] == sel_month].copy()
        elif view_mode == "By Week":
            df_full["week_period"] = df_full["log_date_dt"].dt.to_period("W").astype(str)
            weeks = sorted(df_full["week_period"].dropna().unique().tolist(), reverse=True)
            sel_week = st.selectbox("Select Week (Mon–Sun)", options=weeks, index=0, key="sel_filter_week")
            df = df_full[df_full["week_period"] == sel_week].copy()

if not df.empty:
    leaderboard_df = compute_full_leaderboard(df)
    top_habit = leaderboard_df.iloc[0]
    avg_habits_per_day = df["habits_done_count"].mean()
    avg_strength = leaderboard_df[leaderboard_df["key"].isin(CORE_HABIT_KEYS)]["Strength %"].mean()
    avg_bounce = leaderboard_df[leaderboard_df["key"].isin(CORE_HABIT_KEYS)]["Bounce-Back %"].mean()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Logged Days", f"{df['log_date'].nunique()}")
    k2.metric("Avg Habits / Day", f"{avg_habits_per_day:.1f}")
    k3.metric("Core Habit Strength", f"{avg_strength:.0f}%", f"#1: {top_habit['Habit']}")
    k4.metric("Never-Miss-Twice Rate", f"{avg_bounce:.0f}%", "Next-day bounce-back")
else:
    leaderboard_df = pd.DataFrame()

# ==============================================================================
# 6. MAIN 5 TABS
# ==============================================================================
tab_radar, tab_trends, tab_log, tab_inspect, tab_corr = st.tabs(
    [
        "🏆 Habits, Targets & Calendar",
        "📈 Trends & Day-of-Week",
        "⚡ 5-Second Check-In",
        "🔍 Inspect, Edit & DB",
        "🔗 Synergies & Mood",
    ]
)

# ------------------------------------------------------------------------------
# TAB 1: LEADERBOARD, RADAR, WEEKLY TARGETS & GITHUB CALENDAR HEATMAP
# ------------------------------------------------------------------------------
with tab_radar:
    if df.empty:
        st.info("No habit logs found for this period. Import data in Tab 4 or log today in Tab 3.")
    else:
        # Feature 3: Flexible Weekly Targets Progress Board (Latest 7 Days in Selection)
        st.subheader("🎯 Weekly Target Progress (Latest 7 Days)")
        max_dt = df["log_date_dt"].max()
        week_slice = df[df["log_date_dt"] >= (max_dt - pd.Timedelta(days=6))]
        t_cols = st.columns(4)
        for idx, h_key in enumerate(CORE_HABIT_KEYS):
            target = WEEKLY_TARGETS.get(h_key, 5)
            done_w = int(week_slice[h_key].notna().sum())
            pct_t = min(1.0, done_w / max(1, target))
            with t_cols[idx % 4]:
                st.markdown(f"**{HABIT_COLS[h_key]}** — `{done_w}/{target}x`")
                st.progress(pct_t)

        st.markdown("---")
        col_left, col_right = st.columns([1.2, 1.0])

        with col_left:
            st.subheader("Complete Ranking — All Active Habits")
            plot_lb = leaderboard_df[leaderboard_df["Days Done"] > 0].sort_values("Days Done", ascending=True)
            fig_bar = go.Figure(
                go.Bar(
                    x=plot_lb["Days Done"],
                    y=plot_lb["Habit"],
                    orientation="h",
                    marker=dict(
                        color=plot_lb["Strength %"],
                        colorscale="Viridis",
                        showscale=True,
                        colorbar=dict(title="Strength %"),
                    ),
                    text=[f"{d}d ({p}%)" for d, p in zip(plot_lb["Days Done"], plot_lb["Consistency %"])],
                    textposition="outside",
                )
            )
            fig_bar.update_layout(
                xaxis=dict(title="Days Completed", range=[0, max(plot_lb["Days Done"].max() * 1.2, 5)]),
                yaxis=dict(title=""),
                margin=dict(l=10, r=25, t=15, b=20),
                height=680,
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        with col_right:
            st.subheader("True Consistency Radar (0–10 Scale)")
            radar_scope = st.radio(
                "Habits on Radar",
                options=["My 20 Core Habits", "All Active Habits"],
                horizontal=True,
            )
            radar_keys = (
                CORE_HABIT_KEYS
                if radar_scope == "My 20 Core Habits"
                else leaderboard_df[leaderboard_df["Days Done"] > 0]["key"].tolist()
            )

            df_30d = df[df["log_date_dt"] >= (max_dt - pd.Timedelta(days=29))]
            days_all = max(1, df["log_date"].nunique())
            days_30 = max(1, df_30d["log_date"].nunique())

            rate_all = (df[radar_keys].notna().sum() / days_all) * 10.0
            rate_30 = (df_30d[radar_keys].notna().sum() / days_30) * 10.0

            r_labels = [HABIT_COLS[k] for k in radar_keys]
            fig_radar = go.Figure()
            for name, series, color, fill_mode in [
                ("Selected Period", rate_all, "#6366F1", "toself"),
                ("Latest 30 Days", rate_30, "#F59E0B", "toself"),
            ]:
                vals = [round(float(series[k]), 2) for k in radar_keys]
                fig_radar.add_trace(
                    go.Scatterpolar(
                        r=vals + [vals[0]],
                        theta=r_labels + [r_labels[0]],
                        name=name,
                        mode="lines+markers",
                        fill=fill_mode,
                        opacity=0.75,
                        line=dict(color=color, width=2.2),
                    )
                )

            fig_radar.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 10], tickvals=[2, 4, 6, 8, 10])),
                legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="center", x=0.5),
                margin=dict(l=35, r=35, t=45, b=25),
                height=420,
            )
            st.plotly_chart(fig_radar, use_container_width=True)

            st.markdown("#### Strength & Bounce-Back Ledger")
            st.dataframe(
                leaderboard_df[
                    ["Habit", "Days Done", "Strength %", "Bounce-Back %", "Longest Streak", "Current Streak"]
                ],
                use_container_width=True,
                hide_index=True,
                height=240,
            )

        # Feature 4: GitHub-Style Full-Year Calendar Heatmap (Per Habit)
        st.markdown("---")
        st.subheader("🟩 GitHub-Style Full-Year Habit Calendar")
        gh_c1, gh_c2 = st.columns([1.5, 1.0])
        with gh_c1:
            gh_habit = st.selectbox(
                "Select Habit to Inspect",
                options=list(HABIT_COLS.keys()),
                index=0,
                format_func=lambda k: HABIT_COLS[k],
                key="gh_habit_sel",
            )
        with gh_c2:
            gh_years = sorted(df_full["log_date_dt"].dt.year.dropna().astype(int).unique().tolist(), reverse=True)
            gh_year = st.selectbox("Calendar Year", options=gh_years, index=0, key="gh_year_sel")

        yr_dates = pd.date_range(f"{gh_year}-01-01", f"{gh_year}-12-31", freq="D")
        yr_done = set(
            df_full[(df_full["log_date_dt"].dt.year == gh_year) & (df_full[gh_habit].notna())]["log_date_dt"]
            .dt.strftime("%Y-%m-%d")
            .tolist()
        )
        cal_grid = np.zeros((7, 53), dtype=int)
        hover_text = [["" for _ in range(53)] for _ in range(7)]
        start_offset = yr_dates[0].weekday()
        for d in yr_dates:
            day_idx = (d - yr_dates[0]).days + start_offset
            wk = min(52, day_idx // 7)
            dow = d.weekday()
            d_str = d.strftime("%Y-%m-%d")
            done_flag = 1 if d_str in yr_done else 0
            cal_grid[dow, wk] = done_flag
            hover_text[dow][wk] = f"{d_str}: {'✅ Done' if done_flag else '—'}"

        fig_gh = go.Figure(
            data=go.Heatmap(
                z=cal_grid,
                y=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
                x=[f"W{w+1}" for w in range(53)],
                text=hover_text,
                hoverinfo="text",
                colorscale=[[0, "#1E293B"], [1, "#10B981"]],
                showscale=False,
                xgap=3,
                ygap=3,
            )
        )
        fig_gh.update_layout(
            yaxis=dict(autorange="reversed"),
            margin=dict(l=10, r=10, t=15, b=10),
            height=220,
        )
        st.plotly_chart(fig_gh, use_container_width=True)

# ------------------------------------------------------------------------------
# TAB 2: TRENDS, DAY-OF-WEEK & MONTHLY HABIT EVOLUTION
# ------------------------------------------------------------------------------
with tab_trends:
    st.subheader("Long-Term Momentum & Weekly Rhythm")
    if df.empty:
        st.info("Log or import data to view trends.")
    else:
        daily_vol = (
            df.sort_values("log_date_dt")
            .groupby("log_date_dt", as_index=False)
            .agg(Habits_Done=("habits_done_count", "max"))
        )
        daily_vol["Rolling_7D"] = daily_vol["Habits_Done"].rolling(7, min_periods=1).mean()
        daily_vol["Rolling_30D"] = daily_vol["Habits_Done"].rolling(30, min_periods=1).mean()

        fig_vol = go.Figure()
        fig_vol.add_trace(
            go.Scatter(
                x=daily_vol["log_date_dt"],
                y=daily_vol["Habits_Done"],
                mode="markers",
                name="Daily Habits Completed",
                marker=dict(size=5, color="rgba(148, 163, 184, 0.55)"),
            )
        )
        fig_vol.add_trace(
            go.Scatter(
                x=daily_vol["log_date_dt"],
                y=daily_vol["Rolling_7D"],
                mode="lines",
                name="7-Day Moving Avg",
                line=dict(color="#3B82F6", width=2),
            )
        )
        fig_vol.add_trace(
            go.Scatter(
                x=daily_vol["log_date_dt"],
                y=daily_vol["Rolling_30D"],
                mode="lines",
                name="30-Day Moving Avg",
                line=dict(color="#10B981", width=3.5),
            )
        )
        fig_vol.update_layout(
            title="Daily Habits Completed Over Time (7D vs 30D Momentum)",
            yaxis=dict(title="Habits Completed / Day"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            margin=dict(l=15, r=15, t=55, b=20),
            height=360,
        )
        st.plotly_chart(fig_vol, use_container_width=True)

        c_t1, c_t2 = st.columns(2)
        with c_t1:
            st.markdown("#### Best & Worst Days of the Week")
            dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            dow_df = (
                df.groupby("day_of_week", as_index=False)["habits_done_count"]
                .mean()
                .set_index("day_of_week")
                .reindex(dow_order)
                .reset_index()
            )
            fig_dow = px.bar(
                dow_df,
                x="day_of_week",
                y="habits_done_count",
                text=dow_df["habits_done_count"].apply(lambda v: fmt_val(v, 1)),
                color="habits_done_count",
                color_continuous_scale="Tealgrn",
                labels={"day_of_week": "Day", "habits_done_count": "Avg Habits / Day"},
            )
            fig_dow.update_traces(textposition="outside")
            fig_dow.update_layout(
                yaxis=dict(range=[0, max(dow_df["habits_done_count"].max() * 1.2, 8)]),
                showlegend=False,
                coloraxis_showscale=False,
                margin=dict(l=10, r=10, t=20, b=10),
                height=320,
            )
            st.plotly_chart(fig_dow, use_container_width=True)

        with c_t2:
            st.markdown("#### Monthly Consistency Trend (Top 6 Habits)")
            top6_keys = leaderboard_df.head(6)["key"].tolist()
            monthly = df.groupby("month_period")[top6_keys].apply(lambda g: g.notna().mean() * 100).reset_index()
            monthly_melt = monthly.melt(id_vars="month_period", var_name="HabitKey", value_name="Completion %")
            monthly_melt["Habit"] = monthly_melt["HabitKey"].map(HABIT_COLS)
            fig_month = px.line(
                monthly_melt,
                x="month_period",
                y="Completion %",
                color="Habit",
                markers=True,
            )
            fig_month.update_layout(
                xaxis=dict(title="Month"),
                yaxis=dict(range=[0, 105]),
                margin=dict(l=10, r=10, t=20, b=10),
                height=320,
            )
            st.plotly_chart(fig_month, use_container_width=True)

# ------------------------------------------------------------------------------
# TAB 3: 5-SECOND FAST CHECK-IN (ROUTINE BUCKETS + 1-TAP MOOD)
# ------------------------------------------------------------------------------
with tab_log:
    st.subheader("⚡ 5-Second Daily Check-In")
    st.caption("Tap a routine button or individual checkboxes, pick your energy, and hit Save.")

    if st.session_state.save_banner:
        st.success(st.session_state.save_banner)
        st.session_state.save_banner = None

    if st.session_state.last_save_error:
        st.error(f"Save Failed — Exact Reason: {st.session_state.last_save_error}")
        if st.button("🔄 Try Again", key="btn_retry_save"):
            st.session_state.retry_trigger = True

    # 1-Click Routine Preset Buttons
    qb1, qb2, qb3, qb4 = st.columns(4)
    if qb1.button("🌅 Check All Morning", use_container_width=True):
        for k in ROUTINE_BUCKETS["🌅 Morning Routine"]:
            st.session_state[f"chk_{k}"] = True
        st.rerun()
    if qb2.button("☀️ Check All Daytime", use_container_width=True):
        for k in ROUTINE_BUCKETS["☀️ Daytime & Training"]:
            st.session_state[f"chk_{k}"] = True
        st.rerun()
    if qb3.button("🌙 Check All Evening", use_container_width=True):
        for k in ROUTINE_BUCKETS["🌙 Evening Wind-Down"]:
            st.session_state[f"chk_{k}"] = True
        st.rerun()
    if qb4.button("🧹 Clear All", use_container_width=True):
        for k in HABIT_COLS.keys():
            st.session_state[f"chk_{k}"] = False
        st.rerun()

    with st.form("fast_checkin_form", clear_on_submit=False):
        top1, top2, top3 = st.columns([1.0, 1.1, 1.9])
        with top1:
            log_date_input = st.date_input("Date", value=date.today(), key="fast_date")
        with top2:
            day_ctx_input = st.selectbox("Day Type", options=DAY_CONTEXT_OPTIONS, index=0, key="fast_ctx")
        with top3:
            quick_note_input = st.text_input(
                "Optional 1-Line Note",
                placeholder="e.g., Great tennis session, slept before 11...",
                key="fast_note",
            )

        # Feature 5: One-Tap Mood / Energy Selector
        mood_input = st.radio(
            "Energy / Mood Today",
            options=list(MOOD_OPTIONS.keys()),
            format_func=lambda m: MOOD_OPTIONS[m],
            index=3,
            horizontal=True,
            key="fast_mood",
        )

        checked_habits: Dict[str, bool] = {}
        for bucket_name, bucket_keys in ROUTINE_BUCKETS.items():
            st.markdown(f"**{bucket_name}**")
            b_cols = st.columns(3)
            for idx, h_key in enumerate(bucket_keys):
                with b_cols[idx % 3]:
                    checked_habits[h_key] = st.checkbox(
                        HABIT_COLS[h_key],
                        value=st.session_state.get(f"chk_{h_key}", False),
                        key=f"chk_{h_key}",
                    )

        other_keys = [k for k in HABIT_COLS.keys() if k not in CORE_HABIT_KEYS]
        with st.expander("➕ More Habits (Extras)", expanded=False):
            extra_cols = st.columns(4)
            for idx, h_key in enumerate(other_keys):
                with extra_cols[idx % 4]:
                    checked_habits[h_key] = st.checkbox(
                        HABIT_COLS[h_key],
                        value=st.session_state.get(f"chk_{h_key}", False),
                        key=f"chk_{h_key}",
                    )

        submitted = st.form_submit_button("✅ Save Today's Habits", type="primary", use_container_width=True)

    if submitted or st.session_state.retry_trigger:
        st.session_state.retry_trigger = False
        client, client_err = get_supabase_client()
        if client_err or client is None:
            st.session_state.last_save_error = client_err or "Supabase client unavailable."
            st.rerun()
        else:
            done_keys = [k for k, is_checked in checked_habits.items() if is_checked]
            db_payload = build_db_payload(
                log_date_str=log_date_input.strftime("%Y-%m-%d"),
                day_context=day_ctx_input,
                completed_keys=done_keys,
                note_text=quick_note_input,
                mood_score=int(mood_input),
            )
            try:
                res = client.table("habit_logs").insert(db_payload).execute()
                if res.data and len(res.data) > 0:
                    new_id = res.data[0].get("id")
                    st.cache_data.clear()
                    st.session_state.last_save_error = None
                    st.session_state.save_banner = (
                        f"Saved, row #{new_id}! ({len(done_keys)} habits logged for {db_payload['log_date']})"
                    )
                    st.rerun()
                else:
                    st.session_state.last_save_error = "Supabase returned empty response."
                    st.rerun()
            except Exception as exc:
                st.session_state.last_save_error = str(exc)
                st.rerun()

# ------------------------------------------------------------------------------
# TAB 4: INSPECT, EDIT, DELETE & CLEAN DATABASE VIEW
# ------------------------------------------------------------------------------
with tab_inspect:
    st.subheader("Inspect, Edit, Delete & Clean Database")

    if df.empty:
        st.info("No records in `habit_logs` for this period.")
    else:
        row_options = df["id"].dropna().astype(int).tolist()

        def format_row_option(rid: int) -> str:
            r = df[df["id"] == rid].iloc[0]
            cnt = int(r["habits_done_count"])
            m_tag = MOOD_OPTIONS.get(int(r["mood_score"]), "") if pd.notna(r["mood_score"]) else ""
            return f"Row #{rid} — {r['log_date']} | {r['day_context']} ({cnt} habits) {m_tag}"

        sel_rid = st.selectbox(
            "Select Log Entry",
            options=row_options,
            format_func=format_row_option,
            key="inspect_row_selector",
        )
        sel_row = df[df["id"] == sel_rid].iloc[0]

        with st.container(border=True):
            c_h1, c_h2 = st.columns([3, 1])
            with c_h1:
                completed_labels = [
                    HABIT_COLS[k] for k in HABIT_COLS.keys() if pd.notna(sel_row[k]) and sel_row[k] > 0
                ]
                m_disp = MOOD_OPTIONS.get(int(sel_row["mood_score"]), "-") if pd.notna(sel_row["mood_score"]) else "-"
                st.markdown(f"### Row #{sel_rid} • {sel_row['log_date']} ({sel_row['day_context']}) • Mood: {m_disp}")
                st.markdown(
                    f"**Completed ({len(completed_labels)}):** "
                    + (", ".join(completed_labels) if completed_labels else "-")
                )
                if fmt_val(sel_row["clean_note"]) != "-":
                    st.caption(f"**Note:** {sel_row['clean_note']}")
            with c_h2:
                if st.button(f"🗑️ Delete Row #{sel_rid}", type="secondary", use_container_width=True):
                    client, client_err = get_supabase_client()
                    if client_err or client is None:
                        st.error(f"Delete Failed — Exact Reason: {client_err}")
                    else:
                        try:
                            client.table("habit_logs").delete().eq("id", int(sel_rid)).execute()
                            st.cache_data.clear()
                            st.success(f"Deleted Row #{sel_rid}!")
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Delete Failed — Exact Reason: {exc}")

        with st.expander(f"✏️ Edit Row #{sel_rid}", expanded=False):
            with st.form(f"edit_form_{sel_rid}", clear_on_submit=False):
                ec1, ec2, ec3 = st.columns([1.0, 1.1, 1.9])
                edit_date = ec1.date_input("Date", value=pd.to_datetime(sel_row["log_date"]).date())
                ctx_idx = (
                    DAY_CONTEXT_OPTIONS.index(sel_row["day_context"])
                    if sel_row["day_context"] in DAY_CONTEXT_OPTIONS
                    else 0
                )
                edit_ctx = ec2.selectbox("Day Type", DAY_CONTEXT_OPTIONS, index=ctx_idx)
                edit_note = ec3.text_input("Note", value=str(sel_row["clean_note"] or ""))
                cur_mood = int(sel_row["mood_score"]) if pd.notna(sel_row["mood_score"]) else 0
                edit_mood = st.radio(
                    "Energy / Mood",
                    options=list(MOOD_OPTIONS.keys()),
                    format_func=lambda m: MOOD_OPTIONS[m],
                    index=cur_mood,
                    horizontal=True,
                )

                edit_checks: Dict[str, bool] = {}
                e_cols = st.columns(4)
                for idx, (h_key, h_label) in enumerate(HABIT_COLS.items()):
                    with e_cols[idx % 4]:
                        is_done = bool(pd.notna(sel_row[h_key]) and sel_row[h_key] > 0)
                        edit_checks[h_key] = st.checkbox(
                            h_label, value=is_done, key=f"ed_{sel_rid}_{h_key}"
                        )

                if st.form_submit_button(f"💾 Update Row #{sel_rid}", type="primary", use_container_width=True):
                    client, client_err = get_supabase_client()
                    if client_err or client is None:
                        st.error(f"Update Failed — Exact Reason: {client_err}")
                    else:
                        upd_keys = [k for k, v in edit_checks.items() if v]
                        upd_payload = build_db_payload(
                            log_date_str=edit_date.strftime("%Y-%m-%d"),
                            day_context=edit_ctx,
                            completed_keys=upd_keys,
                            note_text=edit_note,
                            mood_score=int(edit_mood),
                        )
                        try:
                            upd_res = (
                                client.table("habit_logs")
                                .update(upd_payload)
                                .eq("id", int(sel_rid))
                                .execute()
                            )
                            if upd_res.data:
                                st.cache_data.clear()
                                st.success(f"Updated, row #{sel_rid}!")
                                st.rerun()
                            else:
                                st.error("Update Failed — Exact Reason: Empty response from Supabase.")
                        except Exception as exc:
                            st.error(f"Update Failed — Exact Reason: {exc}")

        st.markdown("#### Clean Habit Database")
        table_rows = []
        for _, r in df.iterrows():
            done_list = [HABIT_COLS[k] for k in HABIT_COLS.keys() if pd.notna(r[k]) and r[k] > 0]
            m_lbl = MOOD_OPTIONS.get(int(r["mood_score"]), "-") if pd.notna(r["mood_score"]) else "-"
            table_rows.append(
                {
                    "Row #": int(r["id"]) if pd.notna(r["id"]) else "-",
                    "Date": fmt_val(r["log_date"]),
                    "Day Type": fmt_val(r["day_context"]),
                    "Mood": m_lbl,
                    "Count": len(done_list),
                    "Completed Habits": ", ".join(done_list) if done_list else "-",
                    "Note": fmt_val(r["clean_note"]),
                }
            )
        clean_table_df = pd.DataFrame(table_rows)
        st.dataframe(clean_table_df, use_container_width=True, hide_index=True)

        st.download_button(
            label="⬇️ Export Clean CSV",
            data=clean_table_df.to_csv(index=False).encode("utf-8"),
            file_name=f"habitiq_export_{date.today().strftime('%Y%m%d')}.csv",
            mime="text/csv",
        )

    st.markdown("---")
    with st.expander("📤 Import `Life OS - Habits.xlsx` or CSV", expanded=False):
        uploaded_files = st.file_uploader(
            "Upload `.xlsx` or `.csv` habit files", type=["xlsx", "csv"], accept_multiple_files=True
        )
        if uploaded_files and st.button("🚀 Import & Merge New Dates", type="primary"):
            client, client_err = get_supabase_client()
            if client_err or client is None:
                st.error(f"Import Failed — Exact Reason: {client_err}")
            else:
                existing_dates = set(df_full["log_date"].dropna().tolist()) if not df_full.empty else set()
                grouped: Dict[str, List[str]] = {}

                for uf in uploaded_files:
                    sheets = (
                        [pd.read_excel(uf, sheet_name=s) for s in pd.ExcelFile(uf).sheet_names]
                        if uf.name.endswith(".xlsx")
                        else [pd.read_csv(uf)]
                    )
                    for s_df in sheets:
                        s_df.columns = [str(c).strip() for c in s_df.columns]
                        date_col = next((c for c in s_df.columns if "date" in c.lower()), None)
                        if not date_col:
                            continue
                        habit_text_col = next((c for c in s_df.columns if c.lower() == "habits"), None)
                        matrix_cols = [
                            c for c in s_df.columns if c.lower() not in ("date", "timestamp", "habits")
                        ]
                        for _, r in s_df.iterrows():
                            dt_p = pd.to_datetime(r.get(date_col), errors="coerce")
                            if pd.isna(dt_p):
                                continue
                            d_str = dt_p.strftime("%Y-%m-%d")
                            if d_str in existing_dates:
                                continue
                            grouped.setdefault(d_str, [])
                            if habit_text_col and pd.notna(r.get(habit_text_col)):
                                for item in str(r[habit_text_col]).split(","):
                                    hk = ALIAS_TO_KEY.get(item.strip().lower())
                                    if hk and hk not in grouped[d_str]:
                                        grouped[d_str].append(hk)
                            for mc in matrix_cols:
                                val = pd.to_numeric(r.get(mc), errors="coerce")
                                if pd.notna(val) and val > 0:
                                    hk = ALIAS_TO_KEY.get(mc.strip().lower())
                                    if hk and hk not in grouped[d_str]:
                                        grouped[d_str].append(hk)

                rows_to_insert = [
                    build_db_payload(d_str, "Normal Day", keys, "")
                    for d_str, keys in sorted(grouped.items())
                ]
                if not rows_to_insert:
                    st.warning("No new dates to import.")
                else:
                    try:
                        total_ins = 0
                        for i in range(0, len(rows_to_insert), 100):
                            res = client.table("habit_logs").insert(rows_to_insert[i : i + 100]).execute()
                            if res.data:
                                total_ins += len(res.data)
                        st.cache_data.clear()
                        st.success(f"Imported {total_ins} new daily records!")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Import Failed — Exact Reason: {exc}")

# ------------------------------------------------------------------------------
# TAB 5: HABIT SYNERGIES, MOOD DRIVERS & AUTOMATED WEEKLY REVIEW
# ------------------------------------------------------------------------------
with tab_corr:
    st.subheader("Habit Synergies, Mood Drivers & Weekly Review")
    if df.empty or len(df) < 5:
        st.info("Log at least 5 days in this period to unlock habit synergies.")
    else:
        max_dt = df["log_date_dt"].max()
        week_df = df[df["log_date_dt"] >= (max_dt - pd.Timedelta(days=6))]
        w_days = max(1, week_df["log_date"].nunique())
        week_rates = (week_df[CORE_HABIT_KEYS].notna().sum() / w_days * 100).sort_values(ascending=False)

        with st.container(border=True):
            st.markdown("#### 📋 Latest 7-Day Performance Snapshot")
            w1, w2, w3 = st.columns(3)
            best_k = week_rates.index[0]
            weak_k = week_rates.index[-1]
            w1.metric("🏆 Most Consistent (7D)", HABIT_COLS[best_k], f"{week_rates.iloc[0]:.0f}%")
            w2.metric("⚠️ Lowest Consistency (7D)", HABIT_COLS[weak_k], f"{week_rates.iloc[-1]:.0f}%")
            w3.metric("⚡ Daily Output (7D)", f"{week_df['habits_done_count'].mean():.1f} habits/day")

        # Feature 5 Analytics: Which habits correlate with 🔥 Peak Mood days
        mood_df = df[df["mood_score"].notna()].copy()
        if len(mood_df) >= 3:
            st.markdown("#### 🔥 Habits That Drive Your Best Mood / Energy Days")
            mood_impact = []
            for k in CORE_HABIT_KEYS:
                done_m = mood_df[mood_df[k].notna()]["mood_score"].mean()
                miss_m = mood_df[mood_df[k].isna()]["mood_score"].mean()
                if pd.notna(done_m) and pd.notna(miss_m):
                    mood_impact.append(
                        {"Habit": HABIT_COLS[k], "Mood Lift": round(done_m - miss_m, 2), "Avg Mood When Done": round(done_m, 2)}
                    )
            if mood_impact:
                mi_df = pd.DataFrame(mood_impact).sort_values("Mood Lift", ascending=True)
                fig_mood = px.bar(
                    mi_df,
                    x="Mood Lift",
                    y="Habit",
                    orientation="h",
                    color="Mood Lift",
                    color_continuous_scale="RdYlGn",
                    labels={"Mood Lift": "Energy Lift vs Skipped Days"},
                )
                fig_mood.update_layout(margin=dict(l=10, r=10, t=15, b=10), height=320)
                st.plotly_chart(fig_mood, use_container_width=True)
        else:
            st.info("Log your 1-tap Mood / Energy for at least 3 days in Tab 3 to unlock the **Mood Drivers** chart.")

        st.markdown("#### Habit Co-Occurrence Correlation Matrix (My 20 Core Habits)")
        bin_matrix = df[CORE_HABIT_KEYS].notna().astype(int).rename(columns=HABIT_COLS)
        corr_mat = bin_matrix.corr(method="pearson")
        fig_corr = px.imshow(
            corr_mat,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="auto",
        )
        fig_corr.update_layout(margin=dict(l=10, r=10, t=15, b=10), height=520)
        st.plotly_chart(fig_corr, use_container_width=True)
