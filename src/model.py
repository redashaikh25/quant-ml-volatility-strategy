from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import numpy as np

def train_model(X_train, y_train, X_test, y_test):

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)


    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)

    return model, predictions, rmse
