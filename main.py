from src.data import loadData
from src.features import create_features, feature_columns
from src.walkFw import walk_forward_validation
from src.model import train_random_forest, train_xgboost
from src.save_results import save_model_results

from src.plots import (
    plot_predictions,
    plot_feature_importance,
    plot_model_comparison,
    plot_residuals,
    plot_vix_comparison,
    plot_equity_curve
)

from src.metrics import rmse, mae, r_squared


# ==========================================
# Load historical market data
# ==========================================

data = loadData("2020-01-01")


# ==========================================
# Feature engineering
# ==========================================

data = create_features(data)

# Predict next 20-day realized volatility
data["future_vol"] = data["vol_20"].shift(-20)

data = data.dropna()

features = feature_columns
target = "future_vol"


# ==========================================
# Walk-forward validation
# ==========================================

actuals, predictions, avg_importance = walk_forward_validation(
    data,
    features,
    target
)


# ==========================================
# Benchmark model comparison
# ==========================================

X = data[features]
y = data[target]

split = int(len(data) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]


rf_model, rf_predictions, rf_rmse = train_random_forest(
    X_train,
    y_train,
    X_test,
    y_test
)


xgb_model, xgb_predictions, xgb_rmse = train_xgboost(
    X_train,
    y_train,
    X_test,
    y_test
)


# ==========================================
# Model performance summary
# ==========================================

walk_rmse = rmse(
    actuals,
    predictions
)

save_model_results(
    walk_rmse,
    mae(actuals, predictions),
    r_squared(actuals, predictions),
    rf_rmse,
    xgb_rmse
)

print("\nModel Performance")
print("-----------------")

print(f"Walk-forward RMSE : {walk_rmse:.6f}")
print(f"Random Forest RMSE: {rf_rmse:.6f}")
print(f"XGBoost RMSE      : {xgb_rmse:.6f}")


print("\nForecast Performance")
print("--------------------")

print(f"RMSE: {walk_rmse:.6f}")
print(f"MAE : {mae(actuals, predictions):.6f}")
print(f"R²  : {r_squared(actuals, predictions):.6f}")


# ==========================================
# Generate research plots
# ==========================================

plot_predictions(
    actuals,
    predictions
)


plot_feature_importance(
    features,
    avg_importance
)


plot_model_comparison(
    rf_rmse,
    xgb_rmse,
    walk_rmse
)


plot_residuals(
    actuals,
    predictions
)


plot_vix_comparison(
    predictions,
    data["VIX"].iloc[-len(predictions):]
)