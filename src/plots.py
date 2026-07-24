import matplotlib.pyplot as plt
import pandas as pd
import os


# Automatically create image output folder
RESULTS_DIR = "results/images"

os.makedirs(
    RESULTS_DIR,
    exist_ok=True
)


def plot_predictions(actuals, predictions):
    """
    Plot actual vs predicted realized volatility.
    """

    plt.figure(figsize=(12, 5))

    plt.plot(
        actuals,
        label="Actual"
    )

    plt.plot(
        predictions,
        label="Predicted"
    )

    plt.title(
        "Walk-Forward Volatility Forecast"
    )

    plt.xlabel(
        "Trading Days"
    )

    plt.ylabel(
        "20-Day Realized Volatility"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        f"{RESULTS_DIR}/prediction_forecast.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()



def plot_feature_importance(features, importance):
    """
    Plot Random Forest feature importance.
    """

    importance_df = (
        pd.DataFrame({
            "Feature": features,
            "Importance": importance
        })
        .sort_values(
            "Importance",
            ascending=False
        )
    )

    plt.figure(figsize=(10, 5))

    plt.bar(
        importance_df["Feature"],
        importance_df["Importance"]
    )

    plt.xticks(
        rotation=45,
        ha="right"
    )

    plt.title(
        "Random Forest Feature Importance"
    )

    plt.ylabel(
        "Importance"
    )

    plt.tight_layout()

    plt.savefig(
        f"{RESULTS_DIR}/feature_importance.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()



def plot_model_comparison(rf_rmse, xgb_rmse, walk_rmse):
    """
    Compare model RMSE values.
    """

    models = [
        "Walk Forward",
        "Random Forest",
        "XGBoost"
    ]

    rmse = [
        walk_rmse,
        rf_rmse,
        xgb_rmse
    ]

    plt.figure(figsize=(6, 4))

    plt.bar(
        models,
        rmse
    )

    plt.title(
        "Model RMSE Comparison"
    )

    plt.ylabel(
        "RMSE"
    )

    plt.tight_layout()

    plt.savefig(
        f"{RESULTS_DIR}/model_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()



def plot_residuals(actuals, predictions):
    """
    Plot prediction errors.
    """

    residuals = [
        actual - prediction
        for actual, prediction in zip(actuals, predictions)
    ]

    plt.figure(figsize=(10, 5))

    plt.plot(
        residuals
    )

    plt.axhline(
        0,
        linestyle="--"
    )

    plt.title(
        "Prediction Residuals"
    )

    plt.xlabel(
        "Trading Days"
    )

    plt.ylabel(
        "Actual - Predicted"
    )

    plt.tight_layout()

    plt.savefig(
        f"{RESULTS_DIR}/residuals.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()



def plot_vix_comparison(predictions, vix):
    """
    Compare predicted realized volatility
    against implied volatility (VIX).
    """

    predicted_annual_vol = (
        pd.Series(predictions)
        * (252 ** 0.5)
        * 100
    )

    plt.figure(figsize=(12, 5))

    plt.plot(
        vix.index,
        vix.values,
        label="VIX"
    )

    plt.plot(
        vix.index,
        predicted_annual_vol,
        label="Predicted Realized Volatility"
    )

    plt.title(
        "Predicted Volatility vs VIX"
    )

    plt.xlabel(
        "Date"
    )

    plt.ylabel(
        "Volatility (%)"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        f"{RESULTS_DIR}/vix_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()



def plot_equity_curve(results):
    """
    Plot strategy cumulative returns.
    """

    plt.figure(figsize=(12, 5))

    plt.plot(
        results.index,
        results["cumulative_returns"],
        label="Volatility Strategy"
    )

    if "cumulative_market" in results.columns:
        plt.plot(
            results.index,
            results["cumulative_market"],
            label="SPY Buy & Hold"
        )

    plt.title(
        "Strategy Equity Curve"
    )

    plt.xlabel(
        "Date"
    )

    plt.ylabel(
        "Cumulative Returns"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        f"{RESULTS_DIR}/equity_curve.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()