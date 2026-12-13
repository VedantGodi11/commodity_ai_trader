"""Streamlit UI for Commodity AI Trader (Basic Edition)."""

from typing import Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from predictor import (
    INDIA_TICKERS,
    TICKERS,
    US_TICKERS,
    fetch_market_data,
    fetch_usd_inr_rate,
    get_native_currency,
    predict_prices,
)

st.set_page_config(page_title="Commodity AI Trader", layout="wide")


@st.cache_data(ttl=3600)
def get_usd_inr_rate() -> float:
    return fetch_usd_inr_rate()


@st.cache_data(ttl=300)
def get_market_data(ticker: str, period: str) -> pd.DataFrame:
    return fetch_market_data(ticker, period=period)


def resolve_price_display(
    ticker: str, display_currency: str, usd_inr_rate: Optional[float]
) -> tuple[str, float, str]:
    """Return (currency_code, multiplier, symbol) to convert ticker's native price."""
    native = get_native_currency(ticker)
    if native == display_currency:
        return native, 1.0, "₹" if native == "INR" else "$"
    if usd_inr_rate is not None:
        if native == "USD" and display_currency == "INR":
            return "INR", usd_inr_rate, "₹"
        if native == "INR" and display_currency == "USD":
            return "USD", 1.0 / usd_inr_rate, "$"
    return native, 1.0, "₹" if native == "INR" else "$"


def format_price(
    amount: float, currency: str, multiplier: float, symbol: str, signed: bool = False
) -> str:
    value = amount * multiplier
    prefix = "+" if signed and value >= 0 else ""
    if currency == "INR":
        return f"{prefix}{symbol}{value:,.2f}"
    return f"{prefix}{symbol}{value:.2f}"


def _render_watchlist_row(
    title: str, tickers_map: dict[str, str], display_currency: str, usd_inr_rate: Optional[float]
) -> None:
    st.subheader(title)
    cols = st.columns(len(tickers_map))

    for col, (ticker, name) in zip(cols, tickers_map.items()):
        currency, multiplier, symbol = resolve_price_display(ticker, display_currency, usd_inr_rate)
        with col:
            try:
                data = get_market_data(ticker, "5d")
                latest = float(data["Close"].iloc[-1])
                change = float(data["Close"].iloc[-1] - data["Close"].iloc[0])
                st.metric(
                    label=f"{name} ({ticker})",
                    value=format_price(latest, currency, multiplier, symbol),
                    delta=format_price(change, currency, multiplier, symbol, signed=True),
                )
            except Exception as err:
                st.metric(label=f"{name} ({ticker})", value="N/A")
                st.caption(f"Error: {err}")


def render_watchlist(display_currency: str, usd_inr_rate: Optional[float]) -> None:
    _render_watchlist_row("India Watchlist (NSE — 5-Day Change)", INDIA_TICKERS, display_currency, usd_inr_rate)
    _render_watchlist_row("US Watchlist (ETFs — 5-Day Change)", US_TICKERS, display_currency, usd_inr_rate)


def render_chart_tab(ticker: str, currency: str, multiplier: float, symbol: str) -> None:
    col1, col2 = st.columns([2, 3])
    with col1:
        timeframe = st.selectbox("Timeframe", ["1mo", "3mo", "6mo", "1y", "2y"], index=3)
    with col2:
        show_sma = st.checkbox("Show 20-Day & 50-Day Moving Averages", value=True)

    try:
        data = get_market_data(ticker, timeframe).copy()
    except Exception as err:
        st.error(f"Failed to load data for {ticker}: {err}")
        return

    for col in ("Open", "High", "Low", "Close"):
        data[col] = data[col] * multiplier

    fig = go.Figure(
        data=[
            go.Candlestick(
                x=data.index,
                open=data["Open"],
                high=data["High"],
                low=data["Low"],
                close=data["Close"],
                name=ticker,
            )
        ]
    )

    if show_sma and len(data) >= 20:
        fig.add_trace(
            go.Scatter(
                x=data.index,
                y=data["Close"].rolling(20).mean(),
                name="SMA 20",
                line=dict(color="orange", width=1.5),
            )
        )
    if show_sma and len(data) >= 50:
        fig.add_trace(
            go.Scatter(
                x=data.index,
                y=data["Close"].rolling(50).mean(),
                name="SMA 50",
                line=dict(color="royalblue", width=1.5),
            )
        )

    fig.update_layout(
        title=f"{TICKERS[ticker]} ({ticker}) — Historical Prices",
        yaxis_title=f"Price ({currency})",
        xaxis_rangeslider_visible=False,
        height=500,
    )
    st.plotly_chart(fig, use_container_width=True)


def render_prediction_tab(ticker: str, currency: str, multiplier: float, symbol: str) -> None:
    st.write(
        "Uses a **Linear Regression** model trained on a 14-day sliding window of past closing prices."
    )
    days = st.slider("Forecast horizon (trading days)", min_value=1, max_value=14, value=7)

    if not st.button("Run Forecast", type="primary"):
        return

    with st.spinner("Fetching data and training Linear Regression model..."):
        try:
            result = predict_prices(ticker, days_ahead=days)
        except Exception as err:
            st.error(f"Prediction failed: {err}")
            return

    current = result["current_price"]
    predicted = result["predicted_price"]
    pct_change = (predicted - current) / current * 100
    metrics = result["metrics"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Current Price", format_price(current, currency, multiplier, symbol))
    c2.metric(
        f"Day {days} Forecast",
        format_price(predicted, currency, multiplier, symbol),
        f"{pct_change:+.2f}%",
    )
    c3.metric("Test MAE", format_price(metrics["mae"], currency, multiplier, symbol))
    c4.metric("Test RMSE", format_price(metrics["rmse"], currency, multiplier, symbol))

    hist_prices = [p * multiplier for p in result["historical_prices"]]
    forecast_prices = [p * multiplier for p in result["forecast_prices"]]
    ci_lower = [p * multiplier for p in result["ci_lower"]]
    ci_upper = [p * multiplier for p in result["ci_upper"]]

    forecast_x = [result["historical_dates"][-1]] + result["forecast_dates"]
    forecast_y = [hist_prices[-1]] + forecast_prices

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=result["historical_dates"],
            y=hist_prices,
            name="Historical Close",
            line=dict(color="#1f77b4", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=result["forecast_dates"] + result["forecast_dates"][::-1],
            y=ci_upper + ci_lower[::-1],
            fill="toself",
            fillcolor="rgba(255, 99, 71, 0.18)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            name="95% Confidence Band",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast_x,
            y=forecast_y,
            name="Predicted Price",
            line=dict(color="tomato", width=2.5, dash="dash"),
        )
    )

    fig.update_layout(
        title=f"{TICKERS[ticker]} ({ticker}) — {days}-Day Price Forecast",
        xaxis_title="Date",
        yaxis_title=f"Price ({currency})",
        height=460,
    )
    st.plotly_chart(fig, use_container_width=True)

    table_rows = [
        {
            "Date": date,
            f"Predicted ({currency})": format_price(price, currency, multiplier, symbol),
            "95% Interval": (
                f"{format_price(lo, currency, multiplier, symbol)} – "
                f"{format_price(hi, currency, multiplier, symbol)}"
            ),
        }
        for date, price, lo, hi in zip(
            result["forecast_dates"],
            result["forecast_prices"],
            result["ci_lower"],
            result["ci_upper"],
        )
    ]
    st.dataframe(pd.DataFrame(table_rows), hide_index=True, use_container_width=True)
    st.caption(f"Holdout split R² score: {metrics['r2']:.4f}")


def main() -> None:
    st.title("Commodity AI Trader (India & US)")
    st.caption(
        "Track Indian NSE & US Commodity ETFs and forecast short-term prices with Linear Regression."
    )

    with st.sidebar:
        st.header("Settings")
        display_currency = st.radio(
            "Display Currency", options=["INR", "USD"], horizontal=True, key="currency"
        )
        try:
            usd_inr_rate = get_usd_inr_rate()
            st.caption(f"Live Rate: 1 USD = ₹{usd_inr_rate:,.2f}")
        except Exception as err:
            usd_inr_rate = None
            st.warning(f"Could not load USD/INR rate ({err}). Showing native currencies.")

        ticker_options = {
            **{f"[India] {name} ({t})": t for t, name in INDIA_TICKERS.items()},
            **{f"[US] {name} ({t})": t for t, name in US_TICKERS.items()},
        }
        selected_label = st.selectbox(
            "Select Instrument",
            options=list(ticker_options.keys()),
        )
        ticker = ticker_options[selected_label]

        st.divider()
        st.caption("Educational project only — not for live trading.")

    render_watchlist(display_currency, usd_inr_rate)
    currency, multiplier, symbol = resolve_price_display(ticker, display_currency, usd_inr_rate)

    tab_chart, tab_predict = st.tabs(["Price Chart", "AI Prediction"])
    with tab_chart:
        render_chart_tab(ticker, currency, multiplier, symbol)
    with tab_predict:
        render_prediction_tab(ticker, currency, multiplier, symbol)


if __name__ == "__main__":
    main()
