import os


def save_model_results(
    walk_rmse,
    mae,
    r2,
    rf_rmse,
    xgb_rmse
):

    os.makedirs(
        "results",
        exist_ok=True
    )

    with open(
        "results/model_results.txt",
        "w"
    ) as file:

        file.write(
            "Machine Learning Volatility Forecasting Results\n"
        )

        file.write(
            "==============================================\n\n"
        )

        file.write(
            "Forecast Performance\n"
        )

        file.write(
            "--------------------\n"
        )

        file.write(
            f"Walk-forward RMSE: {walk_rmse:.6f}\n"
        )

        file.write(
            f"MAE: {mae:.6f}\n"
        )

        file.write(
            f"R²: {r2:.6f}\n\n"
        )


        file.write(
            "Model Comparison\n"
        )

        file.write(
            "----------------\n"
        )

        file.write(
            f"Random Forest RMSE: {rf_rmse:.6f}\n"
        )

        file.write(
            f"XGBoost RMSE: {xgb_rmse:.6f}\n"
        )