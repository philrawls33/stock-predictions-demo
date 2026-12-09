"""
Stock price dashboard: simple linear regression (previous close -> next close)
with ticker and period filters, powered by yfinance and Streamlit.

Run with:  streamlit run stock_dashboard.py
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Stock Regression Dashboard", page_icon="📈", layout="wide")

PERIODS = {
    "6 months": "6mo",
    "1 year": "1y",
    "2 years": "2y",
    "5 years": "5y",
    "10 years": "10y",
    "Max": "max",
}
POPULAR = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "NVDA", "META", "SPY"]


# ---------------------------------------------------------------- data
@st.cache_data(ttl=3600, show_spinner=False)
def load_prices(ticker: str, period: str) -> pd.Series:
    """Download adjusted daily closes from yfinance."""
    prices = yf.Ticker(ticker).history(period=period, auto_adjust=True)["Close"].dropna()
    if not prices.empty:
        prices.index = prices.index.tz_localize(None)  # plotly-friendly
    return prices


def fit_and_predict(prices: pd.Series, train_frac: float):
    """Fit previous close -> next close, with a time-ordered train/test split."""
    X = prices.values[:-1].reshape(-1, 1)
    y = prices.values[1:]
    dates = prices.index[1:]

    split = int(len(X) * train_frac)
    model = LinearRegression().fit(X[:split], y[:split])
    preds = model.predict(X[split:])

    return {
        "model": model,
        "dates": dates,
        "split": split,
        "y": y,
        "X_test": X[split:],
        "y_test": y[split:],
        "preds": preds,
        "test_dates": dates[split:],
    }


# ------------------------------------------------------------- sidebar
st.sidebar.header("Filters")

choice = st.sidebar.selectbox("Ticker", POPULAR + ["Other…"])
if choice == "Other…":
    ticker = st.sidebar.text_input("Enter ticker symbol", value="AAPL").strip().upper()
else:
    ticker = choice

period_label = st.sidebar.selectbox("Period", list(PERIODS), index=3)
period = PERIODS[period_label]

train_pct = st.sidebar.slider("Training data (%)", 50, 90, 80, step=5)

st.sidebar.caption(
    "The model is trained on the earliest part of the history and "
    "evaluated on the most recent part."
)

# ---------------------------------------------------------------- main
st.title("📈 Stock Price Prediction Dashboard")
st.caption("Simple linear regression: next-day close predicted from the previous close.")

if not ticker:
    st.info("Enter a ticker symbol in the sidebar.")
    st.stop()

with st.spinner(f"Downloading {ticker} data…"):
    try:
        prices = load_prices(ticker, period)
    except Exception as e:  # network errors, bad ticker, rate limits
        st.error(f"Could not download data for {ticker}: {e}")
        st.stop()

if len(prices) < 50:
    st.warning(
        f"Not enough data for “{ticker}” over {period_label.lower()} "
        f"({len(prices)} rows). Check the ticker or pick a longer period."
    )
    st.stop()

res = fit_and_predict(prices, train_pct / 100)
model = res["model"]

rmse = float(np.sqrt(mean_squared_error(res["y_test"], res["preds"])))
mae = float(mean_absolute_error(res["y_test"], res["preds"]))
r2 = float(r2_score(res["y_test"], res["preds"]))
baseline_rmse = float(np.sqrt(mean_squared_error(res["y_test"], res["X_test"].ravel())))
latest = float(prices.iloc[-1])
next_pred = float(model.predict([[latest]])[0])

# Metrics
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Latest close", f"${latest:,.2f}")
c2.metric("Predicted next close", f"${next_pred:,.2f}", f"{next_pred - latest:+.2f}")
c3.metric("RMSE", f"{rmse:.2f}")
c4.metric("MAE", f"{mae:.2f}")
c5.metric("R²", f"{r2:.3f}")

better = rmse < baseline_rmse
st.caption(
    f"Naive baseline RMSE (tomorrow = today): **{baseline_rmse:.2f}** — "
    + ("the model beats the baseline." if better else "the model does not beat the baseline.")
)

# Chart
fig = go.Figure()
fig.add_trace(go.Scatter(
    x=res["dates"], y=res["y"], name="Actual",
    mode="lines", line=dict(width=1.8),
))
fig.add_trace(go.Scatter(
    x=res["test_dates"], y=res["preds"], name="Predicted (test period)",
    mode="lines", line=dict(width=1.8, dash="dot"),
))
fig.add_vrect(
    x0=res["test_dates"][0], x1=res["test_dates"][-1],
    fillcolor="gray", opacity=0.12, line_width=0,
    annotation_text="Test period", annotation_position="top left",
)
fig.update_layout(
    title=f"{ticker}: actual vs predicted close ({period_label})",
    xaxis_title="Date",
    yaxis_title="Close price ($)",
    hovermode="x unified",
    height=520,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    margin=dict(l=10, r=10, t=70, b=10),
)
st.plotly_chart(fig, use_container_width=True)

# Details
with st.expander("Model details"):
    st.write(
        f"**Equation:** next_close = {model.coef_[0]:.4f} × close + {model.intercept_:.4f}  \n"
        f"**Training rows:** {res['split']:,}  |  **Test rows:** {len(res['y_test']):,}"
    )

with st.expander("Test-period data"):
    table = pd.DataFrame({
        "Actual": res["y_test"],
        "Predicted": res["preds"],
        "Error": res["preds"] - res["y_test"],
    }, index=res["test_dates"].date)
    st.dataframe(table.round(2), use_container_width=True)

st.caption("For educational purposes only.")
