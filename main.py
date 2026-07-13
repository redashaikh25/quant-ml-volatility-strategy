import yfinance as yf
from src.features import create_features
from src.walkFw import walk_forward_validation
from src.model import train_model
import matplotlib.pyplot as plt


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
    "log_returns",
    "vol_5",
    "vol_20",
    "vol_60",
    "momentum_5",
    "vol_chg_5",
    "vol_chg_20",
    "ret_lag1"
]

target = "future_vol"


actuals, predictions = walk_forward_validation(
    data, features, target)

#X = data[features]
#y = data["future_vol"]


#split = int(len(data) * 0.8)

#X_train = X.iloc[:split]
#X_test = X.iloc[split:]

#y_train = y.iloc[:split]
#y_test = y.iloc[split:]


#model, predictions, rmse = train_model(
    #X_train, y_train, X_test, y_test)

#print("RMSE:", rmse)

plt.figure(figsize=(12, 5))

#plt.plot(y_test.values, label="Actual")
plt.plot(actuals, label="Actual")
plt.plot(predictions, label="Predicted")

#plt.title("Random Forest 80/20 Future Volatility Prediction")
plt.title("Random Forest Walk-Forward Future Volatility Prediction")
plt.xlabel("Time")
plt.ylabel("20-Day Volatility")

plt.legend()
plt.show()
