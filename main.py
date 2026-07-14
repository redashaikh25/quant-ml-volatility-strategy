import yfinance as yf
from src.features import create_features
from src.walkFw import walk_forward_validation
from src.model import train_random_forest, train_xgboost
import matplotlib.pyplot as plt
import pandas as pd


# Download data
data = yf.download("SPY", start="2020-01-01")

if data.columns.nlevels > 1:
    data.columns = data.columns.get_level_values(0)


# Create features
data = create_features(data)


# Create prediction target
data["future_vol"] = data["vol_20"].shift(-20)

data = data.dropna()


features = [
    #"log_returns",
    "vol_5",
    "vol_20",
    "vol_60",
    "momentum_5",
    #"vol_chg_5",
    #"vol_chg_20",
    #"ret_lag1",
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

target = "future_vol"


actuals, predictions, avg_importance = walk_forward_validation (
    data,
    features,
    target
)

#below is for Random Forest without walk-forward validation

X = data[features]
y = data[target]


split = int(len(data) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

#below plots feature importance
importance_df = (
    pd.DataFrame({
        "Feature": features,
        "Importance": avg_importance
    })
    .sort_values("Importance", ascending=False)
)

importance_df.plot(
    x="Feature",
    y="Importance",
    kind="bar",
    legend=False,
    figsize=(10, 5)
)

plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
print(importance_df)


#below plots the results
'''
plt.figure(figsize=(12, 5))

plt.plot(actuals, label="Actual")
plt.plot(predictions, label="Predicted")

plt.title("Random Forest Walk-Forward Future Volatility Prediction")
plt.xlabel("Time")
plt.ylabel("20-Day Volatility")

plt.legend()
plt.show()
'''

rf_model, rf_predictions, rf_rmse = train_random_forest(
    X_train, y_train, X_test, y_test
)

xgb_model, xgb_predictions, xgb_rmse = train_xgboost(
    X_train, y_train, X_test, y_test
)

print("Random Forest RMSE:", rf_rmse)
print("XGBoost RMSE:", xgb_rmse)