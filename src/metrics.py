import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def rmse(actuals, predictions):
    """
    Root Mean Squared Error for volatility forecasts.
    """

    return np.sqrt(
        mean_squared_error(actuals, predictions)
    )


def mae(actuals, predictions):
    """
    Mean Absolute Error for volatility forecasts.
    """

    return mean_absolute_error(
        actuals,
        predictions
    )


def r_squared(actuals, predictions):
    """
    R² score measuring explained variance.
    """

    return r2_score(
        actuals,
        predictions
    )