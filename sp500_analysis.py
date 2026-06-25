import yfinance as yf
import numpy as np
import matplotlib.pyplot as plt

tickers = ["SPY", "QQQ", "AAPL", "MSFT", "GOOGL"]

print("Fetching data...")

# Download all tickers at once — more efficient than one at a time
data = yf.download(tickers, period="6mo", interval="1d", progress=False)

# Get closing prices for all tickers
closes = data["Close"]

# Calculate daily returns for all tickers at once
returns = closes.pct_change().dropna()

# Calculate correlation matrix
# This gives us a 5x5 grid showing correlation between every pair
correlation = returns.corr()

# --- BUILD THE HEATMAP ---
fig, ax = plt.subplots(figsize=(9, 7))

# Draw the colored squares
im = ax.imshow(correlation, cmap="RdYlGn", vmin=-1, vmax=1)

# Add colorbar legend on the side
plt.colorbar(im, ax=ax, label="Correlation")

# Label the axes with ticker names
ax.set_xticks(range(len(tickers)))
ax.set_yticks(range(len(tickers)))
ax.set_xticklabels(tickers, fontsize=12)
ax.set_yticklabels(tickers, fontsize=12)

# Add the correlation number inside each square
for i in range(len(tickers)):
    for j in range(len(tickers)):
        value = correlation.iloc[i, j]
        # Use dark text on light squares, light text on dark squares
        text_color = "black" if abs(value) < 0.7 else "white"
        ax.text(j, i, f"{value:.2f}",
                ha="center", va="center",
                fontsize=11, fontweight="bold", color=text_color)

ax.set_title("S&P 500 Stock Correlation Matrix\n(6 Month Daily Returns)",
             fontsize=14, fontweight="bold", pad=20)

plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=150)
plt.show()
print("Saved as correlation_heatmap.png")