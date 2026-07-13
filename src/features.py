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

    # Remove rows created by rolling calculations
    data = data.dropna()

    return data