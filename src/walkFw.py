import numpy as np
from sklearn.metrics import mean_squared_error
from sklearn.ensemble import RandomForestRegressor


def walk_forward_validation(data, features, target):
    
    predictions = []
    actuals = []
    feature_importances = []

    train_size = int(len(data) * 0.6)
    test_window = 20

    for i in range(train_size, len(data) - test_window, test_window):

        train = data.iloc[:i]
        test = data.iloc[i:i + test_window]

        X_train = train[features]
        y_train = train[target]

        X_test = test[features]
        y_test = test[target]

        model = RandomForestRegressor(
            n_estimators=100,
            random_state=42
        )

        model.fit(X_train, y_train)

        # Store feature importance for this training window
        feature_importances.append(model.feature_importances_)

        pred = model.predict(X_test)

        predictions.extend(pred)
        actuals.extend(y_test)

    avg_importance = np.mean(feature_importances, axis=0)

    ''''
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10,5))

    plt.bar(features, avg_importance)

    plt.xticks(rotation=45)
    plt.title("Random Forest Feature Importance")
    plt.ylabel("Importance")

    plt.tight_layout()
    plt.show()
    ''''

    rmse = np.sqrt(mean_squared_error(actuals, predictions))

    print("Walk-forward RMSE:", rmse)

    return actuals, predictions