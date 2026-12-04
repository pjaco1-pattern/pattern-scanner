import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from supabase import create_client
import yaml

from scanner_core import (
    CCXTProvider,
    add_atr,
    build_weekly_bars,
    detect_confirmed_pivots,
    run_quality_checks,
)

st.set_page_config(page_title="Pattern Scanner & Idea Log", layout="wide")


# --- Simple Password Gate ---
def check_password() -> bool:
    if st.session_state.get("authenticated"):
        return True
    pwd = st.text_input("Access Password", type="password")
    if pwd:
        if pwd == st.secrets["APP_PASSWORD"]:
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error("Incorrect password")
    return False


if not check_password():
    st.stop()


# --- Supabase Client ---
@st.cache_resource
def get_supabase():
    return create_client(st.secrets["SUPABASE_URL"], st.secrets["SUPABASE_KEY"])


sb = get_supabase()


# --- Load Universe ---
@st.cache_data
def load_universe():
    with open("universe.yaml", "r") as f:
        data = yaml.safe_load(f)
    return [i for i in data["instruments"] if i.get("active", True)]


universe = load_universe()

st.title("Pattern Scanner & Idea Log")
tab_chart, tab_ideas = st.tabs(["Chart & Pivots (Phase 1)", "Idea Log"])

# ==========================================
# TAB 1: PHASE 1 CHART + CONFIRMED PIVOTS
# ==========================================
with tab_chart:
    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        selected_id = st.selectbox(
            "Instrument",
            options=[u["instrument_id"] for u in universe],
        )
    with col2:
        tf = st.selectbox("Timeframe", ["1d", "1w"])
    with col3:
        pivot_lr = st.number_input("Pivot Bars (L/R)", min_value=2, max_value=10, value=3)

    inst = next(u for u in universe if u["instrument_id"] == selected_id)

    @st.cache_data(ttl=900)
    def fetch_data(source_symbol: str, exchange: str, timeframe: str):
        provider = CCXTProvider(exchange_id=exchange)
        daily = provider.get_ohlcv(source_symbol, timeframe="1d", limit=350)
        issues = run_quality_checks(daily)
        df = build_weekly_bars(daily) if timeframe == "1w" else daily
        df = add_atr(df, period=14)
        return df, issues

    with st.spinner(f"Fetching {selected_id}..."):
        df, issues = fetch_data(inst["source_symbol"], inst["exchange"], tf)

    if issues:
        st.warning(f"Data quality flags: {', '.join(issues)}")

    pivots = detect_confirmed_pivots(df, left=pivot_lr, right=pivot_lr)

    # Metrics bar
    latest = df.iloc[-1]
    m1, m2, m3 = st.columns(3)
    m1.metric("Last Closed Bar (UTC)", str(latest["ts"].date()))
    m2.metric("Close", f"{latest['close']:,.2f}")
    m3.metric("ATR(14)", f"{latest['atr']:,.2f}")

    # Interactive Candlestick + Pivots Chart
    plot_df = df.tail(120).copy()
    min_ts = plot_df["ts"].min()
    visible_pivots = [p for p in pivots if p.ts >= min_ts]

    fig = go.Figure(
        data=[
            go.Candlestick(
                x=plot_df["ts"],
                open=plot_df["open"],
                high=plot_df["high"],
                low=plot_df["low"],
                close=plot_df["close"],
                name=selected_id,
            )
        ]
    )

    highs = [p for p in visible_pivots if p.kind == "high"]
    lows = [p for p in visible_pivots if p.kind == "low"]

    fig.add_trace(
        go.Scatter(
            x=[p.ts for p in highs],
            y=[p.price for p in highs],
            mode="markers",
            name="Pivot High",
            marker=dict(symbol="triangle-down", size=11, color="#ef4444"),
            text=[f"Confirmed: {p.confirmed_at.date()}" for p in highs],
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[p.ts for p in lows],
            y=[p.price for p in lows],
            mode="markers",
            name="Pivot Low",
            marker=dict(symbol="triangle-up", size=11, color="#22c55e"),
            text=[f"Confirmed: {p.confirmed_at.date()}" for p in lows],
        )
    )

    fig.update_layout(
        height=520,
        xaxis_rangeslider_visible=False,
        margin=dict(l=10, r=10, t=20, b=10),
    )
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Recent Confirmed Pivots (No-Lookahead Verification)"):
        piv_df = pd.DataFrame(
            [
                {
                    "Type": p.kind,
                    "Pivot Bar (UTC)": p.ts.date(),
                    "Price": round(p.price, 4),
                    "Confirmed At (UTC)": p.confirmed_at.date(),
                }
                for p in reversed(pivots[-15:])
            ]
        )
        st.dataframe(piv_df, use_container_width=True, hide_index=True)

# ==========================================
# TAB 2: IDEA LOG (CLOUD SYNCED)
# ==========================================
with tab_ideas:
    st.subheader("Quick Capture Idea")
    with st.form("new_idea_form", clear_on_submit=True):
        c1, c2 = st.columns([2, 1])
        title = c1.text_input("Title", placeholder="e.g., SOL failed breakdown at weekly support")
        idea_tf = c2.selectbox("Timeframe", ["1d", "1w", "both"])
        instruments_str = st.text_input("Instrument(s) (comma-separated)", value=selected_id)
        observation = st.text_area("Observation", placeholder="What did you notice on the chart?")
        hypothesis = st.text_area("Hypothesis (optional)", placeholder="When X happens after Y, price tends to...")
        submitted = st.form_submit_button("Save Idea")

        if submitted:
            if not title.strip() or not observation.strip():
                st.error("Title and Observation are required.")
            else:
                inst_list = [x.strip().upper() for x in instruments_str.split(",") if x.strip()]
                sb.table("ideas").insert(
                    {
                        "title": title.strip(),
                        "instruments": inst_list,
                        "timeframe": idea_tf,
                        "observation": observation.strip(),
                        "hypothesis": hypothesis.strip() or None,
                    }
                ).execute()
                st.success("Idea saved to Supabase!")

    st.divider()
    st.subheader("Saved Ideas")
    res = sb.table("ideas").select("*").order("created_at", desc=True).limit(30).execute()
    if res.data:
        for row in res.data:
            with st.container(border=True):
                st.markdown(f"**{row['title']}** · `{', '.join(row.get('instruments') or [])}` · `{row.get('timeframe', '')}` · Status: `{row.get('status', 'raw')}`")
                st.write(row["observation"])
                if row.get("hypothesis"):
                    st.caption(f"Hypothesis: {row['hypothesis']}")
    else:
        st.info("No ideas logged yet. Add your first one above!")
