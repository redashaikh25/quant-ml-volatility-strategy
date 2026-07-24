import numpy as np

# Features used by the machine learning models
feature_columns = [
    "vol_5",
    "vol_20",
    "vol_60",
    "momentum_5",
    "ma_ratio",
    "range",
    "ret_mean_5",
    "ret_mean_20",
    "ret_std_5",
    "ret_std_20",
    "volume_ratio",
    "rsi_14",
    "vol_5_lag1",
    "vol_20_lag1",
    "momentum_20",
]


def create_features(data):
    """
    Create technical and statistical features used to predict
    20-day realized volatility.
    """
    # Returns
    data["log_returns"] = np.log(data["Close"] / data["Close"].shift(1))

    # Rolling volatility
    data["vol_5"] = data["log_returns"].rolling(5).std()
    data["vol_20"] = data["log_returns"].rolling(20).std()
    data["vol_60"] = data["log_returns"].rolling(60).std()

    # Momentum
    data["momentum_5"] = data["Close"].pct_change(5)
    data["momentum_20"] = data["Close"].pct_change(20)

    # Moving averages
    data["ma_5"] = data["Close"].rolling(5).mean()
    data["ma_20"] = data["Close"].rolling(20).mean()
    data["ma_ratio"] = data["ma_5"] / data["ma_20"]

    # Price range
    data["range"] = (data["High"] - data["Low"]) / data["Close"]

    # Return statistics
    data["ret_mean_5"] = data["log_returns"].rolling(5).mean()
    data["ret_mean_20"] = data["log_returns"].rolling(20).mean()

    data["ret_std_5"] = data["log_returns"].rolling(5).std()
    data["ret_std_20"] = data["log_returns"].rolling(20).std()

    # Volume
    data["vol_avg_20"] = data["Volume"].rolling(20).mean()
    data["volume_ratio"] = data["Volume"] / data["vol_avg_20"]

    # RSI
    delta = data["Close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()

    rs = avg_gain / avg_loss

    data["rsi_14"] = 100 - (100 / (1 + rs))

    # Lagged volatility
    data["vol_5_lag1"] = data["vol_5"].shift(1)
    data["vol_20_lag1"] = data["vol_20"].shift(1)

    return data.dropna()