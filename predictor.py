"""Market data fetching and Linear Regression price forecasting."""

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

INDIA_TICKERS = {
    "GOLDBEES.NS": "Gold ETF (Nippon)",
    "SILVERBEES.NS": "Silver ETF (Nippon)",
    "ONGC.NS": "ONGC (Oil & Gas)",
    "GAIL.NS": "GAIL (Natural Gas)",
}

US_TICKERS = {
    "GLD": "Gold ETF (US)",
    "SLV": "Silver ETF (US)",
    "USO": "Oil ETF (US)",
    "UNG": "Natural Gas ETF (US)",
}

TICKERS = {**INDIA_TICKERS, **US_TICKERS}

REQUIRED_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def get_native_currency(ticker: str) -> str:
    """Return 'INR' for NSE (.NS) tickers and 'USD' for US tickers."""
    return "INR" if ticker.strip().upper().endswith(".NS") else "USD"


def fetch_market_data(ticker: str, period: str = "1y") -> pd.DataFrame:
    """Download historical OHLCV data for a ticker from Yahoo Finance."""
    symbol = ticker.strip().upper()
    data = yf.Ticker(symbol).history(period=period, auto_adjust=True)
    if data is None or data.empty:
        raise ValueError(f"No market data found for {symbol}.")

    data = data.rename(columns={str(col): str(col).title() for col in data.columns})
    missing = [col for col in REQUIRED_COLUMNS if col not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns {missing} for {symbol}.")

    return data[REQUIRED_COLUMNS].dropna()


def fetch_usd_inr_rate() -> float:
    """Return the latest INR per 1 USD exchange rate."""
    data = yf.Ticker("INR=X").history(period="5d", auto_adjust=True)
    if data is None or data.empty:
        raise ValueError("Unable to fetch USD/INR exchange rate.")
    return float(data["Close"].iloc[-1])


def _build_lag_dataset(prices: np.ndarray, lookback: int) -> tuple[np.ndarray, np.ndarray]:
    """Create sliding-window lag features X and next-day target y."""
    features, targets = [], []
    for i in range(lookback, len(prices)):
        features.append(prices[i - lookback : i])
        targets.append(prices[i])
    return np.array(features), np.array(targets)


def predict_prices(ticker: str, days_ahead: int = 7, lookback: int = 14) -> dict:
    """Train a Linear Regression lag model and forecast future closing prices."""
    if days_ahead < 1:
        raise ValueError("days_ahead must be at least 1.")

    data = fetch_market_data(ticker, period="2y")
    close_prices = data["Close"].to_numpy(dtype=float)

    if len(close_prices) < lookback + 30:
        raise ValueError(f"Not enough historical data to forecast {ticker}.")

    X, y = _build_lag_dataset(close_prices, lookback)

    # Chronological 80/20 split (no shuffling for time-series data)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    eval_model = LinearRegression()
    eval_model.fit(X_train, y_train)
    y_test_pred = eval_model.predict(X_test)

    mae = float(mean_absolute_error(y_test, y_test_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_test_pred)))
    r2 = float(r2_score(y_test, y_test_pred))
    residual_std = float(np.std(y_test - y_test_pred))

    # Refit on all available data before generating future forecasts
    model = LinearRegression()
    model.fit(X, y)

    window = close_prices[-lookback:].tolist()
    forecast_prices, ci_lower, ci_upper = [], [], []

    for step in range(1, days_ahead + 1):
        next_price = float(model.predict(np.array([window]))[0])
        margin = 1.96 * residual_std * np.sqrt(step)
        forecast_prices.append(next_price)
        ci_lower.append(next_price - margin)
        ci_upper.append(next_price + margin)
        window = window[1:] + [next_price]

    last_date = pd.Timestamp(data.index[-1]).tz_localize(None)
    future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=days_ahead)
    hist_slice = data.tail(126)

    symbol = ticker.strip().upper()
    return {
        "ticker": symbol,
        "native_currency": get_native_currency(symbol),
        "current_price": float(close_prices[-1]),
        "predicted_price": forecast_prices[-1],
        "forecast_dates": [d.strftime("%Y-%m-%d") for d in future_dates],
        "forecast_prices": forecast_prices,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "historical_dates": [
            pd.Timestamp(d).strftime("%Y-%m-%d") for d in hist_slice.index
        ],
        "historical_prices": hist_slice["Close"].tolist(),
        "metrics": {"mae": mae, "rmse": rmse, "r2": r2},
    }
