import streamlit as st
import yfinance as yf
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="S&P 500 Dashboard",
    page_icon="📈",
    layout="wide"
)

# --- CONSTANTS ---
RISK_FREE_RATE = 0.043
DEFAULT_TICKERS = ["SPY", "QQQ", "AAPL", "MSFT", "GOOGL"]

# --- FUNCTIONS ---

@st.cache_data(ttl=3600)  # cache data for 1 hour so it doesn't re-download every refresh
def get_data(tickers, period="6mo"):
    data = yf.download(tickers, period=period, interval="1d", progress=False)
    return data

def get_metrics(closes, ticker):
    daily_returns = closes[ticker].pct_change().dropna()
    ma20 = closes[ticker].rolling(window=20).mean()
    latest = float(closes[ticker].iloc[-1])
    oldest = float(closes[ticker].iloc[0])
    change = ((latest - oldest) / oldest) * 100
    volatility = float(daily_returns.std() * np.sqrt(252) * 100)
    daily_rf = RISK_FREE_RATE / 252
    sharpe = float((daily_returns.mean() - daily_rf) / daily_returns.std() * np.sqrt(252))
    trend = "Bullish 🟢" if latest > float(ma20.iloc[-1]) else "Bearish 🔴"
    return {
        "latest": latest,
        "change": change,
        "volatility": volatility,
        "sharpe": sharpe,
        "trend": trend,
        "ma20": float(ma20.iloc[-1]),
        "daily_returns": daily_returns
    }

# --- SIDEBAR ---
st.sidebar.title("⚙️ Settings")
selected_tickers = st.sidebar.multiselect(
    "Select stocks to analyze:",
    ["SPY", "QQQ", "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "TSLA"],
    default=DEFAULT_TICKERS
)
period = st.sidebar.selectbox(
    "Time period:",
    ["1mo", "3mo", "6mo", "1y"],
    index=2
)

if not selected_tickers:
    st.warning("Please select at least one stock.")
    st.stop()

# --- LOAD DATA ---
with st.spinner("Fetching market data..."):
    data = get_data(selected_tickers, period)
    closes = data["Close"]

# --- HEADER ---
st.title("📈 S&P 500 Analysis Dashboard")
st.caption("Real-time market data powered by Yahoo Finance")
st.divider()

# --- METRIC CARDS ---
st.subheader("Market Overview")
cols = st.columns(len(selected_tickers))

for i, ticker in enumerate(selected_tickers):
    metrics = get_metrics(closes, ticker)
    with cols[i]:
        st.metric(
            label=ticker,
            value=f"${metrics['latest']:.2f}",
            delta=f"{metrics['change']:+.2f}%"
        )
        st.caption(metrics["trend"])

st.divider()

# --- PRICE CHART ---
st.subheader("Price History")
selected_chart = st.selectbox("Select stock for price chart:", selected_tickers)

fig, ax = plt.subplots(figsize=(12, 5))
ticker_closes = closes[selected_chart]
ma20 = ticker_closes.rolling(window=20).mean()
dates = closes.index

ax.plot(dates, ticker_closes, label=f"{selected_chart} Price", color="royalblue", linewidth=2)
ax.plot(dates, ma20, label="20-Day MA", color="orange", linewidth=1.5, linestyle="--")
ax.fill_between(dates, ticker_closes, ma20,
                where=(ticker_closes > ma20), alpha=0.15, color="green")
ax.fill_between(dates, ticker_closes, ma20,
                where=(ticker_closes < ma20), alpha=0.15, color="red")
ax.set_title(f"{selected_chart} Price History", fontsize=14, fontweight="bold")
ax.set_ylabel("Price (USD)")
ax.legend()
ax.grid(True, alpha=0.3)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
plt.xticks(rotation=45)
plt.tight_layout()
st.pyplot(fig)

st.divider()

# --- RISK METRICS ---
st.subheader("Risk Analysis")
col1, col2 = st.columns(2)

volatilities = []
sharpes = []
for ticker in selected_tickers:
    m = get_metrics(closes, ticker)
    volatilities.append(m["volatility"])
    sharpes.append(m["sharpe"])

with col1:
    fig2, ax2 = plt.subplots(figsize=(7, 4))
    colors = ["green" if v < 20 else "orange" if v < 30 else "red" for v in volatilities]
    bars = ax2.bar(selected_tickers, volatilities, color=colors, edgecolor="black", linewidth=0.5)
    ax2.set_title("Annualized Volatility", fontweight="bold")
    ax2.set_ylabel("Volatility %")
    ax2.grid(True, alpha=0.3, axis="y")
    for bar, val in zip(bars, volatilities):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f"{val:.1f}%", ha="center", fontweight="bold", fontsize=9)
    plt.tight_layout()
    st.pyplot(fig2)

with col2:
    fig3, ax3 = plt.subplots(figsize=(7, 4))
    colors2 = ["green" if s > 1 else "orange" if s > 0 else "red" for s in sharpes]
    bars2 = ax3.bar(selected_tickers, sharpes, color=colors2, edgecolor="black", linewidth=0.5)
    ax3.set_title("Sharpe Ratio", fontweight="bold")
    ax3.set_ylabel("Sharpe Ratio")
    ax3.axhline(y=1, color="green", linestyle="--", alpha=0.5)
    ax3.axhline(y=0, color="red", linestyle="--", alpha=0.5)
    ax3.grid(True, alpha=0.3, axis="y")
    for bar, val in zip(bars2, sharpes):
        offset = 0.05 if val >= 0 else -0.15
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + offset,
                f"{val:.2f}", ha="center", fontweight="bold", fontsize=9)
    plt.tight_layout()
    st.pyplot(fig3)

st.divider()

# --- CORRELATION HEATMAP ---
st.subheader("Correlation Matrix")

if len(selected_tickers) > 1:
    returns = closes.pct_change().dropna()
    correlation = returns.corr()

    fig4, ax4 = plt.subplots(figsize=(8, 6))
    im = ax4.imshow(correlation, cmap="RdYlGn", vmin=-1, vmax=1)
    plt.colorbar(im, ax=ax4)
    ax4.set_xticks(range(len(selected_tickers)))
    ax4.set_yticks(range(len(selected_tickers)))
    ax4.set_xticklabels(selected_tickers)
    ax4.set_yticklabels(selected_tickers)
    for i in range(len(selected_tickers)):
        for j in range(len(selected_tickers)):
            val = correlation.iloc[i, j]
            ax4.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontweight="bold", fontsize=10,
                    color="white" if abs(val) > 0.7 else "black")
    ax4.set_title("Stock Return Correlations", fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig4)
else:
    st.info("Select more than one stock to see correlations.")

st.divider()
st.caption("Built with Python, yfinance, matplotlib & Streamlit")