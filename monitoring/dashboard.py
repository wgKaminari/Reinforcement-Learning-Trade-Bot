"""
monitoring/dashboard.py
-----------------------
Real-time Streamlit dashboard для моніторингу бота.

Запуск:
    streamlit run monitoring/dashboard.py

Показує:
    - Equity curve (bot vs Buy & Hold)
    - Поточну позицію та P&L
    - Метрики: Sharpe, Drawdown, Win Rate
    - Останні угоди
    - GPU / System health
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import sys
sys.path.append(str(Path(__file__).parent.parent))

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="RL Trade Bot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("🤖 RL Trade Bot")
    st.caption("Real-time Monitor")
    st.divider()

    mode = st.selectbox("Mode", ["📄 Paper Trading", "🔴 Live Trading"])
    symbol = st.selectbox("Symbol", ["BTC/USDT", "ETH/USDT"])
    refresh_sec = st.slider("Auto-refresh (sec)", 10, 300, 60)

    st.divider()
    st.caption(f"Last update: {datetime.now().strftime('%H:%M:%S')}")

    if st.button("🔄 Refresh Now"):
        st.rerun()


# ── Mock data loader (замінити на реальні дані у production) ──────────────────

@st.cache_data(ttl=60)
def load_equity_curve() -> pd.DataFrame:
    """
    Завантажує equity curve з логів.
    У production: читати з PostgreSQL або Redis.
    """
    try:
        csv_path = Path("logs/equity_curve.csv")
        if csv_path.exists():
            df = pd.read_csv(csv_path, parse_dates=["timestamp"])
            df = df.set_index("timestamp")
            return df
    except Exception:
        pass

    # Mock data для демонстрації
    n     = 720
    dates = pd.date_range(end=datetime.now(), periods=n, freq="1h")
    np.random.seed(42)
    returns      = np.random.randn(n) * 0.008 + 0.0003
    equity       = 1000 * np.cumprod(1 + returns)
    bh_returns   = np.random.randn(n) * 0.015 + 0.0001
    bh_equity    = 1000 * np.cumprod(1 + bh_returns)
    positions    = np.clip(np.random.randn(n) * 0.3 + 0.5, 0, 1)

    return pd.DataFrame({
        "portfolio_value": equity,
        "bh_value":        bh_equity,
        "position":        positions,
        "returns":         returns,
    }, index=dates)


@st.cache_data(ttl=30)
def load_recent_trades() -> pd.DataFrame:
    """Завантажує останні угоди."""
    try:
        path = Path("logs/trades.csv")
        if path.exists():
            return pd.read_csv(path, parse_dates=["timestamp"])
    except Exception:
        pass

    # Mock trades
    n = 20
    dates = pd.date_range(end=datetime.now(), periods=n, freq="3h")
    return pd.DataFrame({
        "timestamp": dates,
        "action":    np.random.choice(["BUY", "SELL"], n),
        "price":     np.random.uniform(60000, 70000, n).round(2),
        "amount":    np.random.uniform(0.001, 0.05, n).round(4),
        "pnl":       np.random.randn(n) * 10,
    })


def get_system_info() -> dict:
    """GPU та системна інформація."""
    info = {"gpu_available": False}
    try:
        import torch
        if torch.cuda.is_available():
            info["gpu_available"] = True
            info["gpu_name"]      = torch.cuda.get_device_name(0)
            info["vram_used"]     = torch.cuda.memory_allocated() / 1024**2
            info["vram_total"]    = torch.cuda.get_device_properties(0).total_memory / 1024**2
    except ImportError:
        pass
    return info


# ── Load data ─────────────────────────────────────────────────────────────────

df   = load_equity_curve()
trades = load_recent_trades()

# ── Key metrics ───────────────────────────────────────────────────────────────

current_value    = df["portfolio_value"].iloc[-1]
initial_value    = df["portfolio_value"].iloc[0]
total_return     = (current_value / initial_value - 1) * 100
bh_return        = (df["bh_value"].iloc[-1] / df["bh_value"].iloc[0] - 1) * 100
peak             = df["portfolio_value"].cummax().iloc[-1]
current_drawdown = (peak - current_value) / peak * 100

rets   = df["returns"].dropna()
sharpe = float(rets.mean() / rets.std() * np.sqrt(8760)) if rets.std() > 0 else 0
sortino_rets = rets[rets < 0]
sortino = float(rets.mean() / sortino_rets.std() * np.sqrt(8760)) if len(sortino_rets) > 0 else 0

current_position = df["position"].iloc[-1]

# ── Header row: Key metrics ───────────────────────────────────────────────────

st.markdown("## 📊 RL Trade Bot Dashboard")
st.caption(f"{symbol} | {mode} | {datetime.now().strftime('%Y-%m-%d %H:%M')}")
st.divider()

col1, col2, col3, col4, col5, col6 = st.columns(6)

with col1:
    delta_color = "normal" if total_return >= 0 else "inverse"
    st.metric("💰 Portfolio", f"${current_value:,.2f}",
              f"{total_return:+.2f}%", delta_color=delta_color)

with col2:
    vs_bh = total_return - bh_return
    st.metric("📈 vs Buy & Hold", f"{bh_return:+.2f}%",
              f"{vs_bh:+.2f}%", delta_color="normal" if vs_bh >= 0 else "inverse")

with col3:
    sharpe_color = "normal" if sharpe > 1.0 else "inverse"
    st.metric("⚡ Sharpe", f"{sharpe:.2f}",
              "Good" if sharpe > 1.0 else "Low", delta_color=sharpe_color)

with col4:
    st.metric("📉 Max Drawdown",
              f"{current_drawdown:.1f}%",
              delta_color="inverse" if current_drawdown > 10 else "normal")

with col5:
    pos_pct = current_position * 100
    st.metric("₿ Position", f"{pos_pct:.1f}%",
              "Long" if pos_pct > 5 else "Cash")

with col6:
    win_trades  = (trades["pnl"] > 0).sum()
    total_trades = len(trades)
    win_rate = win_trades / total_trades * 100 if total_trades > 0 else 0
    st.metric("🎯 Win Rate", f"{win_rate:.1f}%", f"{total_trades} trades")


st.divider()

# ── Charts ────────────────────────────────────────────────────────────────────

tab1, tab2, tab3 = st.tabs(["📈 Equity Curve", "₿ Position", "🔁 Trades"])

with tab1:
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df.index, y=df["portfolio_value"],
        name="Bot", line=dict(color="#2196F3", width=2),
        hovertemplate="$%{y:,.2f}<extra>Bot</extra>",
    ))
    fig.add_trace(go.Scatter(
        x=df.index, y=df["bh_value"],
        name="Buy & Hold", line=dict(color="#9E9E9E", width=1.5, dash="dash"),
        hovertemplate="$%{y:,.2f}<extra>B&H</extra>",
    ))

    fig.update_layout(
        title="Equity Curve",
        xaxis_title="Date",
        yaxis_title="Portfolio Value (USDT)",
        hovermode="x unified",
        height=400,
        margin=dict(l=0, r=0, t=40, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    fig2 = go.Figure()

    fig2.add_trace(go.Scatter(
        x=df.index, y=df["position"] * 100,
        fill="tozeroy",
        name="BTC Position %",
        line=dict(color="#4CAF50", width=1.5),
        fillcolor="rgba(76, 175, 80, 0.2)",
    ))

    fig2.update_layout(
        title="Position Size Over Time",
        yaxis=dict(title="Position (%)", range=[0, 105]),
        height=300,
        margin=dict(l=0, r=0, t=40, b=0),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig2, use_container_width=True)

with tab3:
    display_trades = trades.sort_values("timestamp", ascending=False).head(20).copy()

    def color_pnl(val):
        color = "#4CAF50" if val > 0 else "#F44336"
        return f"color: {color}"

    display_trades["pnl_fmt"] = display_trades["pnl"].apply(lambda x: f"${x:+.2f}")

    st.dataframe(
        display_trades[["timestamp", "action", "price", "amount", "pnl_fmt"]].rename(
            columns={"pnl_fmt": "PnL"}
        ),
        use_container_width=True,
        hide_index=True,
    )

# ── System Health ─────────────────────────────────────────────────────────────

st.divider()
st.subheader("🖥️ System Health")

sys_col1, sys_col2, sys_col3 = st.columns(3)
sysinfo = get_system_info()

with sys_col1:
    if sysinfo["gpu_available"]:
        vram_pct = sysinfo["vram_used"] / sysinfo["vram_total"] * 100
        st.metric("GPU", sysinfo.get("gpu_name", "N/A"),
                  f"VRAM: {sysinfo['vram_used']:.0f}/{sysinfo['vram_total']:.0f} MB")
        st.progress(vram_pct / 100)
    else:
        st.metric("GPU", "Not available", "Running on CPU")

with sys_col2:
    try:
        import psutil
        cpu_pct = psutil.cpu_percent(interval=0.1)
        ram     = psutil.virtual_memory()
        st.metric("CPU", f"{cpu_pct:.0f}%", "Usage")
        st.metric("RAM", f"{ram.used/1e9:.1f}/{ram.total/1e9:.1f} GB",
                  f"{ram.percent:.0f}%")
    except ImportError:
        st.metric("CPU/RAM", "psutil not installed")

with sys_col3:
    st.metric("Bot Status", "🟢 Running" if True else "🔴 Stopped")
    st.metric("Last Update", datetime.now().strftime("%H:%M:%S"))

# ── Auto-refresh ──────────────────────────────────────────────────────────────

st.caption(f"Auto-refresh кожні {refresh_sec} секунд")
time.sleep(refresh_sec)
st.rerun()