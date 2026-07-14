import numpy as np
import pandas as pd


def create_features(data):

    # Calculate returns
    data["log_returns"] = np.log(data["Close"] / data["Close"].shift(1))

    # Rolling volatility features
    data["vol_5"] = data["log_returns"].rolling(5).std()
    data["vol_20"] = data["log_returns"].rolling(20).std()
    data["vol_60"] = data["log_returns"].rolling(60).std()

    # Momentum features
    data["momentum_5"] = data["Close"].pct_change(5)

    # Volatility change features
    data["vol_chg_5"] = data["vol_5"].pct_change()
    data["vol_chg_20"] = data["vol_20"].pct_change()

    # Lag feature
    data["ret_lag1"] = data["log_returns"].shift(1)

    # Moving averages
    data["ma_5"] = data["Close"].rolling(5).mean()
    data["ma_20"] = data["Close"].rolling(20).mean()

    # Moving average ratio
    data["ma_ratio"] = data["ma_5"] / data["ma_20"]

    # Daily trading range
    data["range"] = (data["High"] - data["Low"]) / data["Close"]

    # Rolling average returns
    data["ret_mean_5"] = data["log_returns"].rolling(5).mean()
    data["ret_mean_20"] = data["log_returns"].rolling(20).mean()

    # Rolling return standard deviation
    data["ret_std_5"] = data["log_returns"].rolling(5).std()
    data["ret_std_20"] = data["log_returns"].rolling(20).std()

    # Volume trend
    data["vol_avg_20"] = data["Volume"].rolling(20).mean()
    data["volume_ratio"] = data["Volume"] / data["vol_avg_20"]

    #Delta
    delta = data["Close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()

    rs = avg_gain / avg_loss

    #RSI
    data["rsi_14"] = 100 - (100 / (1 + rs))

    # Lagged volatility 
    data["vol_5_lag1"] = data["vol_5"].shift(1)
    data["vol_20_lag1"] = data["vol_20"].shift(1)

    # Longer-term momentum
    data["momentum_20"] = data["Close"].pct_change(20)

    # Remove rows created by rolling calculations
    data = data.dropna()

    return data