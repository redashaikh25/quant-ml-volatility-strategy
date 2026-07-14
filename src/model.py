from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import numpy as np
from xgboost import XGBRegressor

def train_random_forest(X_train, y_train, X_test, y_test):

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)


    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)

    return model, predictions, rmse

def train_xgboost(X_train, y_train, X_test, y_test):

    model = XGBRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    return model, predictions, rmse